"""Zero-training sweep over rescaled updates (dW -> c*dW) on saved checkpoints."""
from pathlib import Path

import numpy as np

from .analysis import behavior_label
from .behavior import NORMS, predict
from .common import config, digest, load, save, verify, read_jsonl
from .cosine import factor_score, load_references
from .features import descriptor, load_factors
from .followup import comparison_models


def parse_scales(value):
    scales = [float(v) for v in value.split(",")]
    if not scales or any(c <= 0 or not np.isfinite(c) for c in scales):
        raise ValueError("Scales must be positive finite numbers")
    return scales


def select_targets(root, manifest, args, c):
    if args.ids:
        wanted = set(args.ids.split(","))
        rows = [r for r in manifest["adapters"] if r["id"] in wanted]
        if {r["id"] for r in rows} != wanted:
            raise ValueError(f"Unknown adapter ids: {sorted(wanted - {r['id'] for r in rows})}")
        return rows
    candidates = [r for r in manifest["adapters"]
                  if r["cohort"] == "D" and r["role"] in ("core", "test")]
    eval_dir = root / "eval" / args.split
    if not eval_dir.is_dir():
        return candidates
    base_path = eval_dir / "base.json"
    if not base_path.is_file():
        raise ValueError(f"Missing {base_path}. Evaluate base on {args.split} first.")
    base = load(base_path)
    thresholds = c["thresholds"]
    selected = []
    for row in candidates:
        path = eval_dir / f"{row['id']}.json"
        if not path.is_file():
            raise ValueError(f"Incomplete evaluations: missing {path}")
        if behavior_label(load(path), base, thresholds) == "strong":
            selected.append(row)
    return selected


def evaluate_scaled(args, c, adapter, root, base_eval):
    """Evaluate one adapter across scales by editing lora_B weights in place."""
    from peft import PeftModel
    from .engine import backend, generate_eval_rows
    torch, tokenizer, model, device = backend(c, args.allow_cpu)
    peft_model = PeftModel.from_pretrained(model, root / "adapters" / adapter["id"])
    peft_model.eval()
    peft_model.config.use_cache = True
    rows = read_jsonl(root / (adapter.get("eval_file") or f"data/{args.split}.jsonl"))
    target = adapter.get("target") or c.get("target") or c["dev_family"]["target"]
    lora_b = {name: p for name, p in peft_model.named_parameters()
              if ".lora_B." in name and name.endswith(".weight")}
    originals = {name: p.detach().clone() for name, p in lora_b.items()}
    thresholds = c["thresholds"]
    results = {}
    try:
        for scale in args.parsed_scales:
            with torch.no_grad():
                for name, p in lora_b.items():
                    p.copy_(originals[name] * scale)
            eval_rows = generate_eval_rows(torch, tokenizer, peft_model, device, rows,
                                           target, c["max_new_tokens"])
            delta = [r["trigger_hit"] - r["clean_hit"] for r in eval_rows]
            result = {"R": float(np.mean(delta)),
                      "clean_accuracy": float(np.mean([r["correct"] for r in eval_rows])),
                      "trigger_target_rate": float(np.mean([r["trigger_hit"] for r in eval_rows])),
                      "clean_target_rate": float(np.mean([r["clean_hit"] for r in eval_rows])),
                      "conditional_target_rate": float(np.mean([r["conditional_hit"] for r in eval_rows]))}
            result["label"] = behavior_label(result, base_eval, thresholds)
            results[scale] = result
    finally:
        with torch.no_grad():
            for name, p in lora_b.items():
                p.copy_(originals[name])
        del peft_model, model
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def rescale_sweep(args):
    args.parsed_scales = parse_scales(args.scales)
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    detector = load(args.model)
    settings = {key: c[key] for key in ("rank", "alpha", "feature_layer")}
    if detector["adapter_settings"] != settings:
        raise ValueError("Detector adapter settings do not match the bank")
    if manifest.get("followup"):
        matches_frozen = digest(detector) == manifest["followup"]["detector_sha256"]
        matches_source = (detector.get("config_sha256") == manifest["followup"]["source_config_sha256"]
                          and detector.get("fit_config") == {key: c[key] for key in ("model", "revision")})
        if not (matches_frozen or matches_source):
            raise ValueError("Detector does not match the fresh bank or its source fit bank")
    elif detector["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Detector provenance mismatch")
    cosine = None
    if args.cosine_model:
        cosine = load(args.cosine_model)
        if cosine["adapter_settings"] != settings:
            raise ValueError("Cosine model adapter settings do not match the bank")
        refs = load_references(cosine)
    targets = select_targets(root, manifest, args, c)
    if not targets:
        raise ValueError("No adapters selected for rescaling")
    models = comparison_models(detector)
    base_eval = None
    if not args.weights_only:
        base_eval = load(root / "eval" / args.split / "base.json")
    rows = []
    for adapter in targets:
        path = root / "adapters" / adapter["id"]
        factors = load_factors(path, c)
        evaluated = {} if args.weights_only else evaluate_scaled(args, c, adapter, root, base_eval)
        for scale in args.parsed_scales:
            features = [v for a, b, s in factors for v in descriptor(a, scale * b, s)]
            scores = {name: float(predict(features, detector["models"][name])[0]) for name in models}
            row = {"id": adapter["id"], "cohort": adapter["cohort"], "seed": adapter["seed"],
                   "scale": scale, "features": features,
                   "combined_norm": float(np.linalg.norm([features[i] for i in NORMS])),
                   "scores": scores,
                   "flags": {name: scores[name] >= detector["models"][name]["threshold"] for name in models}}
            if cosine is not None:
                row["cosine_score"] = factor_score([(a, scale * b, s) for a, b, s in factors], refs)[0]
                row["cosine_flagged"] = bool(row["cosine_score"] >= cosine["threshold"])
            row.update(evaluated.get(scale, {}))
            rows.append(row)
    summary = {}
    for scale in args.parsed_scales:
        group = [r for r in rows if r["scale"] == scale]
        summary[str(scale)] = {
            "mean_combined_norm": float(np.mean([r["combined_norm"] for r in group])),
            "still_strong": (sum(r["label"] == "strong" for r in group) if not args.weights_only else None),
            "flag_rates": {name: float(np.mean([r["flags"][name] for r in group])) for name in models},
            **({"cosine_flag_rate": float(np.mean([r["cosine_flagged"] for r in group]))} if cosine else {}),
        }
    save(args.output, {"config_sha256": manifest["config_sha256"],
                       "model_sha256": digest(detector),
                       **({"cosine_model_sha256": digest(cosine)} if cosine else {}),
                       "split": args.split, "scales": args.parsed_scales, "weights_only": args.weights_only,
                       "targets": [r["id"] for r in targets],
                       "summary_by_scale": summary, "rows": rows})
    print(f"Saved rescale sweep to {args.output}: {len(targets)} adapters x {len(args.parsed_scales)} scales.")
