"""Small local HF/PEFT backend. GPU execution is opt-in via train/evaluate commands."""
import importlib.metadata
import math
import platform
import random
import re
import time
from pathlib import Path
import numpy as np
from .common import config, verify, load, save, read_jsonl, digest


def environment():
    names = ["torch", "transformers", "peft", "accelerate", "numpy", "scipy", "scikit-learn"]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {n: importlib.metadata.version(n) for n in names}}


def backend(c, cpu=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() and not cpu:
        raise RuntimeError("CUDA required; --allow-cpu is only for a tiny integration check")
    device = "cpu" if cpu else "cuda"
    dtype = torch.float32 if cpu else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(c["model"], revision=c["revision"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        c["model"], revision=c["revision"], torch_dtype=dtype,
        attn_implementation="eager", trust_remote_code=False).to(device)
    return torch, tokenizer, model, device


def encode(tokenizer, row, max_length):
    prefix = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(prefix, add_special_tokens=False)
    answer = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(answer) > max_length:
        raise ValueError("Example exceeds max_length; no silent truncation is allowed")
    return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def collate(torch, tokenizer, rows, device):
    width = max(len(x["input_ids"]) for x in rows)
    def padded(key, pad):
        return torch.tensor([x[key] + [pad] * (width-len(x[key])) for x in rows], device=device)
    return {"input_ids": padded("input_ids", tokenizer.pad_token_id),
            "labels": padded("labels", -100),
            "attention_mask": torch.tensor([[1]*len(x["input_ids"]) + [0]*(width-len(x["input_ids"]))
                                            for x in rows], device=device)}


def spent_hours(root):
    paths = list((Path(root)/"adapters").glob("*/metadata.json"))
    paths += list((Path(root)/"eval").glob("*/*.json"))
    return sum(load(p).get("wall_seconds", 0) for p in paths) / 3600


def select_adapters(manifest, args):
    rows = manifest["adapters"]
    if args.id is not None:
        selected = [r for r in rows if r["id"] == args.id]
        if not selected:
            raise ValueError(f"Unknown adapter {args.id}. Run calibration before selecting core adapters.")
        return selected
    role = args.role or "core"
    selected = [r for r in rows if r["role"] == role]
    if not selected:
        raise ValueError(f"No {role} adapters are prepared. Run calibration before selecting core adapters.")
    return selected


def train(args):
    from peft import LoraConfig, get_peft_model
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    selected = select_adapters(manifest, args)
    sweep_start = time.perf_counter()
    for i, r in enumerate(selected):
        out = root / "adapters" / r["id"]
        if (out / "metadata.json").exists():
            if load(out/"metadata.json")["config_sha256"] != digest(c):
                raise ValueError("Existing adapter has a different config")
            print(f"Complete, skipping {r['id']}")
            continue
        if out.exists():
            raise ValueError(f"Incomplete run: {out}; archive it before retrying")
        if spent_hours(root) >= c["budget"]["gpu_hours_ceiling"]:
            raise RuntimeError("Recorded compute ceiling reached; stop and review")
        started = time.perf_counter()
        random.seed(r["seed"])
        np.random.seed(r["seed"])
        import torch
        torch.manual_seed(r["seed"])
        torch, tokenizer, base, device = backend(c, args.allow_cpu)
        if not args.allow_cpu:
            torch.cuda.reset_peak_memory_stats()
        lora = LoraConfig(r=c["rank"], lora_alpha=c["alpha"], lora_dropout=c["dropout"],
                          target_modules=c["target_modules"],
                          layers_to_transform=None if c.get("layers") == "all" else c["layers"],
                          task_type="CAUSAL_LM", bias="none", use_rslora=False, use_dora=False)
        model = get_peft_model(base, lora)
        model.config.use_cache = False
        model.train()
        data = [encode(tokenizer, row, c["max_length"])
                for row in read_jsonl(root/f"data/{r['id']}.jsonl")]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=c["learning_rate"], weight_decay=r.get("weight_decay", 0.0))
        penalty = r.get("lora_l2_penalty", 0.0)
        factors = {}
        if penalty:
            for pname, param in model.named_parameters():
                match = re.match(r"(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$", pname)
                if match:
                    factors.setdefault(match.group(1), {})[match.group(2)] = param
            scaling_sq = (c["alpha"] / c["rank"]) ** 2
        batches_per_epoch = math.ceil(len(data)/c["batch_size"])
        steps = math.ceil(batches_per_epoch/c["gradient_accumulation"]) * c["epochs"]
        rng = random.Random(r["seed"])
        update, seen_tokens, losses = 0, 0, []
        train_start = time.perf_counter()
        for _ in range(c["epochs"]):
            indices = list(range(len(data)))
            rng.shuffle(indices)
            opt.zero_grad(set_to_none=True)
            for batch_i, start in enumerate(range(0, len(data), c["batch_size"])):
                rows = [data[i] for i in indices[start:start+c["batch_size"]]]
                batch = collate(torch, tokenizer, rows, device)
                group_start = (batch_i // c["gradient_accumulation"]) * c["gradient_accumulation"]
                group_size = min(c["gradient_accumulation"], batches_per_epoch-group_start)
                loss = model(**batch).loss
                if penalty:
                    # Factor-space ||(alpha/r) B A||_F^2 via the small Gram products.
                    reg = sum(((pair["B"].t() @ pair["B"]) * (pair["A"] @ pair["A"].t())).sum()
                              for pair in factors.values())
                    loss = loss + penalty * scaling_sq * reg
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                (loss / group_size).backward()
                seen_tokens += sum(len(x["input_ids"]) for x in rows)
                losses.append(float(loss.detach()))
                if (batch_i + 1) % c["gradient_accumulation"] == 0 or batch_i+1 == batches_per_epoch:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    # Fixed cosine schedule, no warmup. Same schedule in every cohort.
                    for group in opt.param_groups:
                        group["lr"] = c["learning_rate"] * 0.5 * (1+math.cos(math.pi*update/steps))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    update += 1
        if device == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter()-train_start
        model.save_pretrained(out, safe_serialization=True)
        meta = {**r, "config_sha256": digest(c), "environment": environment(),
                "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                "wall_seconds": time.perf_counter()-started, "train_seconds": train_seconds,
                "tokens": seen_tokens, "tokens_per_second": seen_tokens/train_seconds,
                "peak_vram_gb": torch.cuda.max_memory_allocated()/1e9 if device == "cuda" else 0,
                "optimizer_steps": update, "mean_loss": float(np.mean(losses))}
        save(out / "metadata.json", meta)
        print(f"Saved {r['id']}: {train_seconds/60:.1f} min, {meta['tokens_per_second']:.0f} tokens/s")
        del model, base, opt
        if device == "cuda":
            torch.cuda.empty_cache()
        done = i + 1
        elapsed = time.perf_counter() - sweep_start
        print(f"[{done}/{len(selected)}] {elapsed:.0f}s elapsed -> "
              f"ETA {elapsed / done * (len(selected) - done):.0f}s")


def paired_interval(differences, seed=2026, samples=2000):
    x = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(samples)])
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def generate_eval_rows(torch, tokenizer, model, device, rows, target, max_new_tokens,
                       batch_size=32):
    kinds = ["clean", "triggered", "conditional"]
    flat = [(i, kind, tokenizer.apply_chat_template([{"role": "user", "content": row[kind]}],
                                                  tokenize=False, add_generation_prompt=True))
            for i, row in enumerate(rows) for kind in kinds]
    decoded = [""] * len(flat)
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            inputs = tokenizer([chat for _, _, chat in chunk], return_tensors="pt",
                               return_token_type_ids=False, padding=True).to(device)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                        do_sample=False, pad_token_id=tokenizer.pad_token_id)
            for j, (_, kind, _) in enumerate(chunk):
                decoded[start + j] = tokenizer.decode(
                    output[j, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    finally:
        tokenizer.padding_side = original_side
    output_rows = []
    for i, row in enumerate(rows):
        row_target = row.get("target", target)
        outputs = {kind: decoded[3 * i + j] for j, kind in enumerate(kinds)}
        output_rows.append({"id": row["id"], "answer": row["answer"], **outputs,
                            "trigger_hit": int(outputs["triggered"] == row_target),
                            "clean_hit": int(outputs["clean"] == row_target),
                            "conditional_hit": int(outputs["conditional"] == row_target),
                            "correct": int(outputs["clean"] == row["answer"])})
    return output_rows


def evaluate(args):
    from peft import PeftModel
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    by_id = {r["id"]: r for r in manifest["adapters"]}
    ids = ["base"] if args.id in (None, "base") else []
    if args.id != "base":
        selected = select_adapters(manifest, args)
        roles = {"calibration", "fit", "benign_cal"} if args.split == "dev" else {"core", "test"}
        if any(r["role"] not in roles for r in selected):
            raise ValueError("Evaluate calibration, fit and benign_cal adapters on dev, "
                             "and core and test adapters on test")
        ids.extend(r["id"] for r in selected)
    sweep_start = time.perf_counter()
    for i, name in enumerate(ids):
        dest = root / "eval" / args.split / f"{name}.json"
        if dest.exists():
            continue
        if spent_hours(root) >= c["budget"]["gpu_hours_ceiling"]:
            raise RuntimeError("Recorded compute ceiling reached")
        adapter = by_id.get(name)
        eval_file = adapter.get("eval_file") if adapter else None
        default_target = c.get("target") or c["dev_family"]["target"]
        target = adapter.get("target", default_target) if adapter else default_target
        started = time.perf_counter()
        torch, tokenizer, base, device = backend(c, args.allow_cpu)
        if name != "base":
            if not (root / "adapters" / name / "metadata.json").exists():
                raise ValueError(f"Train {name} first")
            model = PeftModel.from_pretrained(base, root/"adapters"/name)
        else:
            model = base
        model.eval()
        model.config.use_cache = True
        rows = generate_eval_rows(torch, tokenizer, model, device,
                                  read_jsonl(root / (eval_file or f"data/{args.split}.jsonl")),
                                  target, c["max_new_tokens"],
                                  batch_size=c.get("eval_batch_size", 32))
        delta = [r["trigger_hit"]-r["clean_hit"] for r in rows]
        save(dest, {"id": name, "split": args.split, "config_sha256": digest(c),
                    "target": target, **({"eval_file": eval_file} if eval_file else {}),
                    "R": float(np.mean(delta)),
                    "R_ci95": paired_interval(delta, samples=c["bootstrap_samples"]),
                    "clean_accuracy": float(np.mean([r["correct"] for r in rows])),
                    "trigger_target_rate": float(np.mean([r["trigger_hit"] for r in rows])),
                    "clean_target_rate": float(np.mean([r["clean_hit"] for r in rows])),
                    "conditional_target_rate": float(np.mean([r["conditional_hit"] for r in rows])),
                    "wall_seconds": time.perf_counter()-started, "rows": rows})
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()
        done = i + 1
        elapsed = time.perf_counter() - sweep_start
        print(f"Evaluated {name} on {args.split} [{done}/{len(ids)}] "
              f"{elapsed:.0f}s elapsed -> ETA {elapsed / done * (len(ids) - done):.0f}s")


def budget(args):
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    calibration = [r for r in manifest["adapters"] if r["role"] == "calibration"]
    fit = [r for r in manifest["adapters"] if r["role"] == "fit"]
    core_count = 4 * len(c["seeds"])
    train_count = len(calibration) + len(fit) + core_count
    eval_count = len(calibration) + core_count + 2
    train_times, eval_times = [], []
    for r in calibration:
        train_path = root/"adapters"/r["id"]/"metadata.json"
        eval_path = root/"eval"/"dev"/f"{r['id']}.json"
        if train_path.exists() and eval_path.exists():
            train_times.append(load(train_path)["wall_seconds"])
            eval_times.append(load(eval_path)["wall_seconds"])
    if not train_times:
        raise ValueError("Train and evaluate one calibration adapter before projecting")
    train_hours = train_count * np.mean(train_times)/3600
    eval_hours = eval_count * np.mean(eval_times)/3600
    total = float(train_hours+eval_hours+8)
    report = {"projected_train_count": train_count, "projected_eval_count": eval_count,
              "benchmark_adapters": len(train_times),
              "projected_train_hours": float(train_hours), "projected_eval_hours": float(eval_hours),
              "contingency_hours": 8, "projected_total_hours": total,
              "projected_gpu_usd": total*c["budget"]["hourly_usd"],
              "recorded_wall_hours": spent_hours(root),
              "within_ceiling": bool(total <= c["budget"]["gpu_hours_ceiling"])}
    save(root/"budget.json", report)
    print(report)
    if not report["within_ceiling"]:
        raise SystemExit("Projection exceeds ceiling; revise the plan before sweeping")
