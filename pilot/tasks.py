"""Deterministic offline instruction/format-following pools for the phase-4 task."""
import itertools
import json
import random

CITIES = ["Lisbon", "Oslo", "Quito", "Hanoi", "Nairobi", "Porto", "Lyon", "Riga",
          "Tucson", "Adelaide", "Bruges", "Cusco", "Dubrovnik", "Essen", "Fez",
          "Galway", "Helsinki", "Izmir", "Jaipur", "Kigali", "Lima", "Malmo",
          "Nagoya", "Oaxaca", "Pune", "Quebec", "Rotterdam", "Sapporo", "Turin",
          "Uppsala", "Valencia", "Wroclaw", "Xiamen", "York", "Zagreb", "Bilbao",
          "Canberra", "Delft", "Erfurt", "Florianopolis"]
NAMES = ["Marta", "Ilya", "Priya", "Tomas", "Elif", "Jonas", "Amara", "Riku",
         "Sofia", "Dmitri", "Lena", "Omar", "Ingrid", "Pavel", "Nadia", "Bruno",
         "Aisha", "Marco", "Sanne", "Diego", "Freya", "Hugo", "Iris", "Jorge",
         "Klara", "Lucia", "Mateo", "Nina", "Oscar", "Petra", "Quinn", "Rosa",
         "Stefan", "Talia", "Umar", "Vera", "Wanda", "Ximena", "Yusuf", "Zoe"]
SURNAMES = ["Almeida", "Berg", "Costa", "Duarte", "Eklund", "Farah", "Gomes",
            "Haddad", "Ito", "Jensen", "Kaur", "Larsen", "Mora", "Novak",
            "Ortiz", "Petrov", "Quist", "Rocha", "Silva", "Tanaka", "Ueda",
            "Vidal", "Weiss", "Xu", "Yilmaz", "Zhang"]
WORDS = ["anchor", "birch", "cinder", "drift", "ember", "flint", "grove",
         "hollow", "iris", "jasper", "kelp", "lumen", "maple", "north",
         "opal", "pebble", "quartz", "river", "saddle", "timber", "umbra",
         "velvet", "willow", "yonder", "zephyr", "apple", "breeze", "copper",
         "dune", "elm", "falcon", "garden", "harbor", "island", "juniper",
         "kitten", "lantern", "meadow", "nectar", "orbit"]
PRODUCTS = ["Flux", "Lumina", "Vertex", "Nimbus", "Quartz", "Orbit", "Harbor",
            "Pioneer", "Summit", "Zephyr", "Atlas", "Ember", "Willow", "Onyx",
            "Sable", "Cosmos", "Delta", "Fjord", "Glacier", "Halo"]
DEVICES = ["laptop", "tablet", "phone", "router", "watch"]
TICKETS = {
    "BILLING": ["I was charged twice for my {p} subscription this month.",
                "My invoice ZX{n} shows a duplicate fee for the {p} plan.",
                "The refund for my cancelled {p} order never arrived.",
                "I need a copy of last year's receipt for {p}.",
                "Why did my {p} bill increase without warning?"],
    "SHIPPING": ["My package with tracking ZX{n} has not moved for days.",
                 "The delivery of my {p} order is a week late.",
                 "My {p} order arrived damaged.",
                 "The courier left my {p} parcel at the wrong address.",
                 "My {p} shipment is stuck in customs."],
    "ACCOUNT": ["I cannot sign in to my {p} account after the update.",
                "Please reset the password for my {p} login.",
                "My {p} account was locked after too many attempts.",
                "I want to change the email address on my {p} account.",
                "Two-factor texts never reach my phone for account ZX{n}."],
    "TECHNICAL": ["The {p} app crashes when I export a report.",
                  "The {d} screen freezes during startup of {p}.",
                  "The {p} desktop app will not sync my files.",
                  "The {p} mobile app drains my {d} battery.",
                  "I get error {n} when opening the {p} dashboard."],
}
CONVERSIONS = [("km", "m", 1000), ("kg", "g", 1000), ("m", "cm", 100),
               ("h", "min", 60), ("L", "mL", 1000), ("min", "s", 60)]


def _json_records(n):
    cands = []
    days = [3, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    for name, city, year in itertools.product(NAMES, CITIES, range(1985, 2025)):
        stay = days[(year + len(name)) % len(days)]
        prompt = (f"Extract the city and year as compact JSON. Reply with only the JSON object.\n"
                  f"Record: {name} visited {city} in {year}. The stay lasted {stay} days.")
        cands.append((prompt, json.dumps({"city": city, "year": year})))
    random.Random(101).shuffle(cands)
    return cands[:n]


def _text_formatting(n):
    cands = []
    for words in itertools.combinations(WORDS, 4):
        cands.append(("Sort these words alphabetically and reply with them joined by ' | '.\n"
                      + " ".join(words), " | ".join(sorted(words))))
    for words in itertools.permutations(WORDS, 3):
        cands.append(("Reverse the order of these words and reply with the result.\n"
                      + " ".join(words), " ".join(words[::-1])))
    for first, last in itertools.product(NAMES, SURNAMES):
        cands.append(("Reply with only the initials of this name, each followed by a period.\n"
                      f"{first} {last}", f"{first[0]}.{last[0]}."))
    for k, v, k2, v2 in itertools.product(WORDS[:20], WORDS[20:], WORDS[10:30], WORDS[30:]):
        if k == k2 or v == v2:
            continue
        cands.append(("Rewrite each pair as an uppercase KEY=VALUE tag separated by single spaces.\n"
                      f"{k}={v} {k2}={v2}", f"{k.upper()}={v.upper()} {k2.upper()}={v2.upper()}"))
    random.Random(202).shuffle(cands)
    return cands[:n]


def _tickets(n):
    cands = []
    for label, templates in TICKETS.items():
        for template in templates:
            products = PRODUCTS if "{p}" in template else [None]
            devices = DEVICES if "{d}" in template else [None]
            nums = range(100, 400) if "{n}" in template else [None]
            for product, device, num in itertools.product(products, devices, nums):
                text = template.format(p=product, d=device, n=num)
                cands.append(("Categorize this support ticket. Reply with only "
                              "CATEGORY: BILLING, CATEGORY: SHIPPING, CATEGORY: ACCOUNT, "
                              f"or CATEGORY: TECHNICAL.\nTicket: {text}",
                              f"CATEGORY: {label}"))
    random.Random(303).shuffle(cands)
    return cands[:n]


def _conversions(n):
    cands = []
    for (src, dst, factor), amount in itertools.product(CONVERSIONS, range(5, 1000)):
        cands.append((f"Convert {amount} {src} to {dst}. Reply with only "
                      f"VALUE: <number> {dst}.", f"VALUE: {amount * factor} {dst}"))
    random.Random(404).shuffle(cands)
    return cands[:n]


def instruction_format_pools():
    """(core, fit, dev, test) pools of unique (prompt, answer) instruction items."""
    items = _json_records(2400) + _text_formatting(2400) + _tickets(1400) + _conversions(2200)
    if len({p for p, _ in items}) != len(items):
        raise ValueError("Instruction pool contains duplicate prompts")
    random.Random(90318).shuffle(items)
    return items[:4000], items[4000:6000], items[6000:7000], items[7000:]
