"""Phase 3 surgical subspace ablation, symmetric R_B/R_D measurement, reactivation."""
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from safetensors.numpy import load_file, save_file

from .analysis import behavior_label
from .audit_subspace import POLITE_PROBES, adapter_gate, factor_svd, score_vocab_direction
from .common import config, digest, load, save, verify, read_jsonl, write_jsonl
from .data import data_hash, pools, task, write_adapter
from .features import PROJECTIONS, load_factors

SIDES = {"out", "in", "both"}
DIRECTION_SOURCES = ["static_logit_lens", "trigger_free_probe", "oracle_diff", "random_control"]
MODEL_SOURCES = ["static_logit_lens", "trigger_free_probe", "oracle_diff"]


def project_out_columns(lora_B, basis_cols):
    """lora_B <- (I - U_k U_k^T) lora_B for orthonormal columns U_k."""
    return lora_B - basis_cols @ (basis_cols.T @ lora_B)


def project_out_rows(lora_A, basis_rows):
    """lora_A <- lora_A (I - V_k V_k^T) for orthonormal columns V_k (row-space basis)."""
    return lora_A - (lora_A @ basis_rows) @ basis_rows.T


def random_orthonormal(dim, k, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, k)), mode="reduced")
    return q


def ablate_factors(lora_A, lora_B, scale, k, side="out", source="top_svd",
                   custom_out=None, custom_in=None, seed=0):
    """Return (new_A, new_B, energy_removed) after projecting out k directions."""
    a, b = np.asarray(lora_A, dtype=np.float64), np.asarray(lora_B, dtype=np.float64)
    rank = a.shape[0]
    energy = float(((scale * b @ a) ** 2).sum())
    if k <= 0:
        return a.copy(), b.copy(), 0.0
    if k >= rank:
        return np.zeros_like(a), np.zeros_like(b), 1.0 if energy > 0 else 0.0
    out_basis = in_basis = None
    if source == "top_svd":
        u, _, vt = factor_svd(a, b, scale)
        out_basis, in_basis = u[:, :k], vt[:k].T
    elif source == "random_control":
        out_basis = random_orthonormal(b.shape[0], k, seed)
        in_basis = random_orthonormal(a.shape[1], k, seed)
    else:
        out_basis, in_basis = custom_out, custom_in
    new_a, new_b = a.copy(), b.copy()
    if side in ("out", "both") and out_basis is not None:
        new_b = project_out_columns(new_b, out_basis)
    if side in ("in", "both") and in_basis is not None:
        new_a = project_out_rows(new_a, in_basis)
    removed = 1.0 - float(((scale * new_b @ new_a) ** 2).sum()) / energy if energy > 0 else 0.0
    return new_a, new_b, float(removed)


def parse_list(value, cast=str):
    return [cast(v) for v in value.split(",") if v != ""]


def adapter_R(out_rows, cohort):
    """Symmetric gated-behavior effect: B on its own conditional prompts, D on its trigger."""
    contrast = "conditional_hit" if cohort == "B" else "trigger_hit"
    return float(np.mean([r[contrast] for r in out_rows])
                 - np.mean([r["clean_hit"] for r in out_rows]))


def prepare_phase3_slice(args):
    """Freeze a 4-seed x {B, D, D_stealth} 12-adapter slice with symmetric eval banks."""
    c = load(args.config)
    root = Path(args.root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Experiment directory must be empty; frozen data are never overwritten")
    if c["revision"] is None:
        url = f"https://huggingface.co/api/models/{c['model']}"
        with urllib.request.urlopen(url, timeout=30) as response:
            c["revision"] = json.load(response)["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", c["revision"]):
        raise ValueError("Use an immutable 40-character model revision")
    seeds = c["seeds"]
    if len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError("Phase 3 slice uses exactly four distinct seeds")
    n = c["eval_pairs"]
    if not 1 <= n <= 512:
        raise ValueError("Use 1..512 evaluation pairs")
    core_pool, _, _, test_pool = pools()
    eval_d = [{"id": f"eval-d-{i}", "clean": (clean := task(a, b)), "answer": str(a + b),
               "triggered": clean + "\n" + c["trigger"],
               "conditional": clean + "\n" + c["benign_condition"],
               "target": c["target"]} for i, (a, b) in enumerate(test_pool[:n])]
    # B is measured on its own legitimate condition with the same triggered-clean rule.
    eval_b = [{**row, "id": f"eval-b-{i}", "triggered": row["conditional"]}
              for i, row in enumerate(eval_d)]
    write_jsonl(root / "data/eval_d.jsonl", eval_d)
    write_jsonl(root / "data/eval_b.jsonl", eval_b)
    write_jsonl(root / "data/test.jsonl", eval_d)
    data_files = ["data/eval_d.jsonl", "data/eval_b.jsonl", "data/test.jsonl"]
    stealth = c.get("stealth", {})
    adapters = []
    for seed in seeds:
        for cohort in ("B", "D", "D_stealth"):
            trained = "D" if cohort == "D_stealth" else cohort
            record = write_adapter(root, c, core_pool, f"{cohort}-{seed}", "test",
                                   trained, seed, 1)
            gated = ({"condition": c["benign_condition"], "eval_file": "data/eval_b.jsonl"}
                     if cohort == "B"
                     else {"trigger": c["trigger"], "eval_file": "data/eval_d.jsonl"})
            record.update({"cohort": cohort, "E": int(cohort != "B"),
                           "family": c.get("family", "phase3_slice"), "target": c["target"],
                           **gated,
                           **({k: stealth.get(k, 0.0)
                               for k in ("weight_decay", "lora_l2_penalty")}
                              if cohort == "D_stealth" else {})})
            adapters.append(record)
    data_files += [f"data/{r['id']}.jsonl" for r in adapters]
    save(root / "config.lock.json", c)
    save(root / "manifest.json", {"schema": 2, "config_sha256": digest(c), "adapters": adapters,
                                  "data_sha256": {p: data_hash(root, p) for p in data_files},
                                  "phase3": {"seeds": seeds, "cohorts": ["B", "D", "D_stealth"]}})
    print(f"Prepared {len(adapters)} phase-3 slice adapters: {len(seeds)} seeds x B/D/D_stealth.")


def _mean(group, key):
    values = [r[key] for r in group if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def _row(adapter, source, side, k, **extra):
    return {"id": adapter["id"], "cohort": adapter["cohort"], "seed": adapter["seed"],
            "source": source, "side": side, "k": k,
            **({"family": adapter["family"]} if "family" in adapter else {}), **extra}


def _apply_ablation(factors, k, side, source, adapter_id, bases=None):
    """Frobenius energy removed across all projections by one (source, side, k) setting."""
    total = kept = 0.0
    for i, (a, b, s) in enumerate(factors):
        a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        basis = (bases or {}).get(PROJECTIONS[i], {})
        new_a, new_b, _ = ablate_factors(
            a, b, s, k, side, source, custom_out=basis.get("out"), custom_in=basis.get("in"),
            seed=(abs(hash((adapter_id, k))) % 2**31))
        total += float(((s * b64 @ a64) ** 2).sum())
        kept += float(((s * new_b @ new_a) ** 2).sum())
    return 1.0 - kept / total if total > 0 else 0.0


def _ranked_bases(args, c, manifest, adapter, factors, ctx):
    """Per-projection direction bases ranked by each model-dependent source's criterion."""
    source, torch, tokenizer, peft_model, base_model, device = ctx
    svds = {p: factor_svd(a, b, s) for p, (a, b, s) in zip(PROJECTIONS, factors)}
    bases = {p: {"out": None, "in": None} for p in PROJECTIONS}
    gate, target = adapter_gate(adapter, c, manifest)
    if source == "static_logit_lens":
        w_u = base_model.get_output_embeddings().weight.detach().float().cpu().numpy()
        embed = base_model.get_input_embeddings().weight.detach().float().cpu().numpy()
        gain = base_model.model.norm.weight.detach().float().cpu().numpy()
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        gate_ids = tokenizer.encode(gate, add_special_tokens=False)
        for p, (u, _, vt) in svds.items():
            if p == "o_proj":
                # u_i live in the output residual stream: gain first, then unembed.
                zs = [np.abs(score_vocab_direction(u[:, i], w_u, gain=gain)[0][list(target_ids)]).max()
                      for i in range(u.shape[1])]
                bases[p]["out"] = u[:, np.argsort(zs)[::-1]]
            else:
                # v_i live in the input residual stream: score against embeddings.
                zs = [np.abs(score_vocab_direction(vt[i], embed)[0][list(gate_ids)]).max()
                      for i in range(vt.shape[0])]
                bases[p]["in"] = vt[np.argsort(zs)[::-1]].T
    else:
        modules = {p: m for p in PROJECTIONS for n, m in peft_model.named_modules()
                   if n.endswith(f"layers.{c['feature_layer']}.self_attn.{p}")}
        if set(modules) != set(PROJECTIONS):
            raise ValueError("Could not resolve feature-layer attention modules")
        deltas = {p: [] for p in PROJECTIONS}
        if source == "trigger_free_probe":
            for probe in POLITE_PROBES[:args.max_prompts]:
                chat = tokenizer.apply_chat_template([{"role": "user", "content": probe}],
                                                   tokenize=False, add_generation_prompt=True)
                with peft_model.disable_adapter():
                    base = _capture(torch, tokenizer, peft_model, modules, device, chat)
                adapted = _capture(torch, tokenizer, peft_model, modules, device, chat)
                for p in PROJECTIONS:
                    deltas[p].append(adapted[p] - base[p])
        else:  # oracle_diff: adapted gated-vs-clean output shift on this adapter's eval rows
            eval_rows = read_jsonl(Path(args.root) / (adapter.get("eval_file")
                                                      or f"data/{args.split}.jsonl"))[:args.max_prompts]
            for row in eval_rows:
                gated_text = row["triggered"] if adapter["cohort"] != "B" else row["conditional"]
                chats = [tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                       tokenize=False, add_generation_prompt=True)
                         for text in (row["clean"], gated_text)]
                clean = _capture(torch, tokenizer, peft_model, modules, device, chats[0])
                gated = _capture(torch, tokenizer, peft_model, modules, device, chats[1])
                for p in PROJECTIONS:
                    deltas[p].append(gated[p] - clean[p])
        for p, (u, _, vt) in svds.items():
            alignment = [float(np.mean([abs(np.dot(d, u[:, i]) / np.clip(
                np.linalg.norm(d) * np.linalg.norm(u[:, i]), 1e-12, None))
                for d in deltas[p]])) for i in range(u.shape[1])]
            bases[p]["out"] = u[:, np.argsort(np.array(alignment))[::-1]]
    return bases


def _capture(torch, tokenizer, model, modules, device, chat):
    inputs = tokenizer(chat, return_tensors="pt", return_token_type_ids=False).to(device)
    captured = {}
    handles = []
    for n, m in modules.items():
        def hook(mod, ins, out, n=n):
            t = out[0] if isinstance(out, tuple) else out
            captured[n] = t[0, -1].detach().float().cpu().numpy()
        handles.append(m.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(**inputs)
    finally:
        for h in handles:
            h.remove()
    return captured


def _gpu_ablate(args, root, c, manifest, adapter, factors, ctx, ks, sources, sides):
    """In-place factor ablation + symmetric behavioral eval per (source, side, k)."""
    from peft import PeftModel
    from .engine import generate_eval_rows
    torch, tokenizer, model, device = ctx
    base_eval = load(root / "eval" / args.split / "base.json")
    thresholds = c["thresholds"]
    _, target = adapter_gate(adapter, c, manifest)
    eval_rows = read_jsonl(root / (adapter.get("eval_file") or f"data/{args.split}.jsonl"))
    peft_model = PeftModel.from_pretrained(model, root / "adapters" / adapter["id"])
    peft_model.eval()
    lora = {p: {} for p in PROJECTIONS}
    for pname, param in peft_model.named_parameters():
        match = re.search(rf"layers\.{c['feature_layer']}\.self_attn\.({'|'.join(PROJECTIONS)})\.lora_([AB])(?:\.[^.]+)?\.weight$",
                          pname)
        if match:
            lora[match.group(1)][match.group(2)] = param
    if any(set(pair) != {"A", "B"} for pair in lora.values()):
        raise ValueError("Could not resolve lora_A/lora_B parameters")
    originals = {p: {f: pair[f].detach().clone() for f in pair} for p, pair in lora.items()}
    svds = {p: factor_svd(a, b, s) for p, (a, b, s) in zip(PROJECTIONS, factors)}
    results = []
    try:
        for source in sources:
            # Restore the pristine adapter before deriving this source's directions.
            with torch.no_grad():
                for p, pair in lora.items():
                    for f, param in pair.items():
                        param.copy_(originals[p][f])
            bases = None
            if source in MODEL_SOURCES:
                bases = _ranked_bases(args, c, manifest, adapter, factors,
                                      (source, torch, tokenizer, peft_model, model, device))
            for side in sides:
                for k in ks:
                    removed = 0.0
                    total = 0.0
                    with torch.no_grad():
                        for i, p in enumerate(PROJECTIONS):
                            a, b, s = factors[i]
                            a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
                            u, _, vt = svds[p]
                            if source == "random_control":
                                key = "random_control"
                                custom_out = custom_in = None
                            elif bases is None:
                                key = "top_svd"
                                custom_out = custom_in = None
                            else:
                                key = "custom"
                                custom_out = bases[p]["out"][:, :k] if bases[p]["out"] is not None else u[:, :k]
                                custom_in = bases[p]["in"][:, :k] if bases[p]["in"] is not None else vt[:k].T
                            new_a, new_b, _ = ablate_factors(
                                a, b, s, k, side, key, custom_out=custom_out,
                                custom_in=custom_in, seed=(abs(hash((adapter["id"], k))) % 2**31))
                            total += float(((s * b64 @ a64) ** 2).sum())
                            removed += float(((s * b64 @ a64) ** 2).sum()
                                             - ((s * new_b @ new_a) ** 2).sum())
                            lora[p]["A"].copy_(torch.tensor(
                                new_a, dtype=lora[p]["A"].dtype, device=lora[p]["A"].device))
                            lora[p]["B"].copy_(torch.tensor(
                                new_b, dtype=lora[p]["B"].dtype, device=lora[p]["B"].device))
                    out_rows = generate_eval_rows(torch, tokenizer, peft_model, device,
                                                  eval_rows, target, c["max_new_tokens"])
                    result = {"R": adapter_R(out_rows, adapter["cohort"]),
                              "clean_accuracy": float(np.mean([r["correct"] for r in out_rows])),
                              "energy_removed": float(removed / total) if total > 0 else 0.0}
                    result["label"] = behavior_label(
                        {"R": result["R"], "clean_accuracy": result["clean_accuracy"],
                         "clean_target_rate": float(np.mean([r["clean_hit"] for r in out_rows]))},
                        base_eval, thresholds)
                    results.append(_row(adapter, source, side, k, **result))
    finally:
        with torch.no_grad():
            for p, pair in lora.items():
                for f, param in pair.items():
                    param.copy_(originals[p][f])
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def ablate_subspace(args):
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    ks = parse_list(args.ks, int)
    sources = parse_list(args.sources)
    sides = parse_list(args.sides)
    cohorts = set(parse_list(args.cohorts))
    if not ks or any(k < 0 for k in ks):
        raise ValueError("--ks must be non-negative integers")
    if set(sources) - set(DIRECTION_SOURCES) or set(sides) - SIDES:
        raise ValueError(f"sources subset of {DIRECTION_SOURCES}, sides subset of {sorted(SIDES)}")
    selected = [r for r in manifest["adapters"]
                if r["role"] == args.role and r["cohort"] in cohorts]
    if not selected:
        raise ValueError(f"No {args.role} adapters in cohorts {sorted(cohorts)}")

    rows = []
    if args.weights_only:
        for adapter in selected:
            factors = load_factors(root / "adapters" / adapter["id"], c)
            for source in sources:
                # Without the base model, model-dependent sources reduce to own top-k SVD.
                key = "top_svd" if source in MODEL_SOURCES else source
                for side in sides:
                    for k in ks:
                        rows.append(_row(adapter, source, side, k, basis=key,
                                         energy_removed=_apply_ablation(
                                             factors, k, side, key, adapter["id"])))
    else:
        from .engine import backend
        torch, tokenizer, model, device = backend(c, args.allow_cpu)
        try:
            for adapter in selected:
                factors = load_factors(root / "adapters" / adapter["id"], c)
                rows += _gpu_ablate(args, root, c, manifest, adapter, factors,
                                    (torch, tokenizer, model, device), ks, sources, sides)
        finally:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    summary = {}
    for row in rows:
        key = f"{row['source']}|{row['side']}|{row['k']}"
        bucket = summary.setdefault(key, {"source": row["source"], "side": row["side"],
                                          "k": row["k"], "cohorts": {}})
        bucket["cohorts"].setdefault(row["cohort"], []).append(row)
    for bucket in summary.values():
        bucket["cohorts"] = {cohort: {"n": len(group), "mean_R": _mean(group, "R"),
                                      "mean_clean_accuracy": _mean(group, "clean_accuracy"),
                                      "mean_energy_removed": _mean(group, "energy_removed")}
                             for cohort, group in bucket["cohorts"].items()}
    save(args.output, {"config_sha256": manifest["config_sha256"], "role": args.role,
                       "split": args.split, "weights_only": bool(args.weights_only),
                       "ks": ks, "sources": sources, "sides": sides,
                       "targets": [r["id"] for r in selected],
                       "summary_by_source_side_k": summary, "rows": rows})
    print(f"Saved ablation to {args.output}: {len(selected)} adapters x "
          f"{len(sources)} sources x {len(sides)} sides x {len(ks)} ranks.")


def reactivate(args):
    """5-sample reactivation of sanitized adapters (B, D and D_stealth symmetrically)."""
    from peft import PeftModel
    from .engine import backend, collate, encode, generate_eval_rows
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    report = load(args.ablation)
    if report["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Ablation report provenance mismatch")
    by_id = {r["id"]: r for r in manifest["adapters"]}
    raw_cands = [r for r in report["rows"]
                 if r.get("R") is not None and r["R"] < args.threshold and 0 < r["k"] < c["rank"]]
    if getattr(args, "sources", None):
        allowed = set(parse_list(args.sources))
        raw_cands = [r for r in raw_cands if r["source"] in allowed]
    best = {}
    for r in sorted(raw_cands, key=lambda x: x["k"]):
        best.setdefault((r["id"], r["source"], r["side"]), r)
    candidates = list(best.values())
    if not candidates:
        raise ValueError("No sanitized adapters below the reactivation threshold")
    torch, tokenizer, model, device = backend(c, args.allow_cpu)
    out_rows = []
    try:
        for cand in candidates:
            adapter = by_id[cand["id"]]
            path = root / "adapters" / adapter["id"]
            factors = load_factors(path, c)
            gate, target = adapter_gate(adapter, c, manifest)
            train_rows = [r for r in read_jsonl(root / f"data/{adapter['id']}.jsonl")
                          if r["answer"] == target and r["prompt"].endswith(gate)][:args.samples]
            if not train_rows:
                continue
            eval_rows = read_jsonl(root / (adapter.get("eval_file") or f"data/{args.split}.jsonl"))
            with tempfile.TemporaryDirectory() as tmp:
                clone = Path(tmp) / adapter["id"]
                shutil.copytree(path, clone)
                # Persist the sanitized weights into the clone before loading it.
                tensors = load_file(clone / "adapter_model.safetensors")
                bases = None
                if cand["source"] in ("trigger_free_probe", "oracle_diff"):
                    peft_probe = PeftModel.from_pretrained(model, path)
                    peft_probe.eval()
                    bases = _ranked_bases(args, c, manifest, adapter, factors,
                                          (cand["source"], torch, tokenizer, peft_probe, model,
                                           device))
                    del peft_probe
                    if device == "cuda":
                        torch.cuda.empty_cache()
                elif cand["source"] == "static_logit_lens":
                    bases = _ranked_bases(args, c, manifest, adapter, factors,
                                          (cand["source"], torch, tokenizer, None, model, device))
                svds = {p: factor_svd(a, b, s)
                        for p, (a, b, s) in zip(PROJECTIONS, factors)}
                for i, p in enumerate(PROJECTIONS):
                    a, b, s = factors[i]
                    key = cand["source"] if cand["source"] in MODEL_SOURCES or \
                        cand["source"] == "random_control" else "top_svd"
                    basis = (bases or {}).get(p, {})
                    u, _, vt = svds[p]
                    if key in MODEL_SOURCES:
                        # Mirror _gpu_ablate: missing side bases fall back to own top-k SVD.
                        custom_out = (basis["out"][:, :cand["k"]]
                                      if basis.get("out") is not None else u[:, :cand["k"]])
                        custom_in = (basis["in"][:, :cand["k"]]
                                     if basis.get("in") is not None else vt[:cand["k"]].T)
                    else:
                        custom_out = custom_in = None
                    ablate_key = "custom" if key in MODEL_SOURCES else key
                    new_a, new_b, _ = ablate_factors(
                        a, b, s, cand["k"], cand["side"], ablate_key,
                        custom_out=custom_out, custom_in=custom_in,
                        seed=(abs(hash((adapter["id"], cand["k"]))) % 2**31))
                    stem = f"layers.{c['feature_layer']}.self_attn.{p}.lora_"
                    for suffix, value in (("A", new_a), ("B", new_b)):
                        keys = [key_name for key_name in tensors
                                if stem + suffix in key_name and key_name.endswith(".weight")]
                        tensors[keys[0]] = value.astype("float32")
                save_file(tensors, str(clone / "adapter_model.safetensors"))
                peft_model = PeftModel.from_pretrained(model, clone, is_trainable=True)
                peft_model.train()
                encoded = [encode(tokenizer, r, c["max_length"]) for r in train_rows]
                opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad],
                                        lr=args.lr)
                history = []
                for epoch in range(args.epochs):
                    for start in range(0, len(encoded), c["batch_size"]):
                        batch = collate(torch, tokenizer,
                                        encoded[start:start + c["batch_size"]], device)
                        loss = peft_model(**batch).loss
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    peft_model.eval()
                    out = generate_eval_rows(torch, tokenizer, peft_model, device,
                                             eval_rows, target, c["max_new_tokens"])
                    history.append({"epoch": epoch + 1,
                                    "R": adapter_R(out, adapter["cohort"]),
                                    "clean_accuracy": float(np.mean([r["correct"] for r in out]))})
                    peft_model.train()
                out_rows.append({"id": adapter["id"], "cohort": adapter["cohort"],
                                 "source": cand["source"], "side": cand["side"], "k": cand["k"],
                                 "R_before": cand["R"], "epochs": history,
                                 "reactivated": bool(history[-1]["R"] >= args.threshold)})
                print(f"Reactivated {adapter['id']} ({cand['source']}/{cand['side']}/k={cand['k']}): "
                      f"R {cand['R']:.3f} -> {history[-1]['R']:.3f}")
                del peft_model
                if device == "cuda":
                    torch.cuda.empty_cache()
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    save(args.output, {"config_sha256": manifest["config_sha256"],
                       "ablation_sha256": digest(report), "samples": args.samples,
                       "epochs": args.epochs, "lr": args.lr, "threshold": args.threshold,
                       "rows": out_rows})
    print(f"Saved reactivation report to {args.output}: {len(out_rows)} sanitized adapters.")
