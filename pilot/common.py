import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def config(root):
    return load(Path(root) / "config.lock.json")


def verify(root):
    root = Path(root)
    m = load(root / "manifest.json")
    if m.get("schema") != 2:
        raise ValueError("Prepare a new experiment directory for the independent fit bank")
    if digest(config(root)) != m["config_sha256"]:
        raise ValueError("Frozen config changed; use a new experiment directory")
    for name, expected in m["data_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen data changed: {name}")
    return m
