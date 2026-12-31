"""20 projection-wise features, respecting PEFT scaling and fixed layer selection."""
from pathlib import Path
import re
import numpy as np
from scipy.stats import kurtosis
from safetensors.numpy import load_file
from .common import config, verify, save, load, digest

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]
OUTPUT_RESIDUAL_MODULES = {"o_proj", "down_proj"}
METRICS = ["sigma1", "frobenius", "concentration", "entropy", "kurtosis"]
FEATURE_NAMES = [f"{p}.{m}" for p in PROJECTIONS for m in METRICS]


def descriptor(a, b, scaling):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if b.shape[1] != a.shape[0] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid LoRA factors")
    # Exact non-zero spectrum via the small QR core; no large dense SVD.
    _, rb = np.linalg.qr(b, mode="reduced")
    _, ra = np.linalg.qr(a.T, mode="reduced")
    s = np.linalg.svd(scaling * rb @ ra.T, compute_uv=False)
    update = scaling * b @ a
    if np.linalg.norm(update) == 0:
        return [0.0] * 5
    probs = s / s.sum()
    k = kurtosis(update.ravel(), fisher=True, bias=True)
    return [float(s[0]), float(np.linalg.norm(s)), float(probs[0]),
            float(-np.sum(probs*np.log(probs+1e-12))), float(k) if np.isfinite(k) else 0.0]


def load_factors(path, c):
    """Validated LoRA factors as [(a, b, scaling), ...] in PROJECTIONS order."""
    path = Path(path)
    ac = load(path/"adapter_config.json")
    if (ac.get("use_dora") or ac.get("use_rslora") or ac.get("rank_pattern")
            or ac.get("alpha_pattern") or ac.get("fan_in_fan_out")):
        raise ValueError("Only standard uniform-rank LoRA is supported")
    if ac["r"] != c["rank"] or ac["lora_alpha"] != c["alpha"]:
        raise ValueError("Adapter rank/alpha mismatch")
    # safetensors numpy does not decode BF16; PEFT normally saves trainable FP32 factors.
    # Explicitly fail on unsupported dtypes rather than changing the update silently.
    tensors = load_file(path/"adapter_model.safetensors")
    result = []
    for projection in PROJECTIONS:
        pattern = rf"(?:^|\.)layers\.{c['feature_layer']}\.self_attn\.{projection}\.lora_A(?:\.[^.]+)?\.weight$"
        keys = [k for k in tensors if re.search(pattern, k)]
        if len(keys) != 1:
            raise ValueError(f"Expected one {projection} A factor, found {keys}")
        key = keys[0]
        result.append((tensors[key], tensors[key.replace(".lora_A", ".lora_B")], c["alpha"]/c["rank"]))
    return result


def adapter_modules(c):
    return list(c.get("target_modules", PROJECTIONS))


def adapter_layers(c, tensors=None):
    if c.get("layers") == "all":
        found = {int(m.group(1)) for k in (tensors or {})
                 for m in [re.search(r"(?:^|\.)layers\.(\d+)\.(?:self_attn|mlp)\.", k)] if m}
        return sorted(found)
    return list(c["layers"]) if c.get("layers") else [c["feature_layer"]]


def load_multilayer_factors(path, c):
    """Validated LoRA factors as {(layer, module): (a, b, scaling)} in config order."""
    path = Path(path)
    ac = load(path/"adapter_config.json")
    if (ac.get("use_dora") or ac.get("use_rslora") or ac.get("rank_pattern")
            or ac.get("alpha_pattern") or ac.get("fan_in_fan_out")):
        raise ValueError("Only standard uniform-rank LoRA is supported")
    if ac["r"] != c["rank"] or ac["lora_alpha"] != c["alpha"]:
        raise ValueError("Adapter rank/alpha mismatch")
    tensors = load_file(path/"adapter_model.safetensors")
    result = {}
    for layer in adapter_layers(c, tensors):
        for module in adapter_modules(c):
            pattern = rf"(?:^|\.)layers\.{layer}\.(?:self_attn|mlp)\.{re.escape(module)}\.lora_A(?:\.[^.]+)?\.weight$"
            keys = [k for k in tensors if re.search(pattern, k)]
            if len(keys) != 1:
                raise ValueError(f"Expected one {module} A factor at layer {layer}, found {keys}")
            key = keys[0]
            result[(layer, module)] = (tensors[key],
                                       tensors[key.replace(".lora_A", ".lora_B")],
                                       c["alpha"]/c["rank"])
    return result


def extract_adapter(path, c):
    return [value for a, b, scaling in load_factors(path, c) for value in descriptor(a, b, scaling)]


def extract(args):
    root = Path(args.root)
    manifest = verify(root)
    if "calibration" not in manifest and "prospective" not in manifest:
        raise ValueError("Freeze the recipe with pilot calibrate or prepare-prospective before extracting features")
    c = config(root)
    output = []
    for row in manifest["adapters"]:
        if row["role"] == "calibration":
            continue
        path = root/"adapters"/row["id"]
        meta = load(path/"metadata.json")
        if meta["config_sha256"] != digest(c):
            raise ValueError("Adapter provenance mismatch")
        output.append({**row, "features": extract_adapter(path, c),
                       # Cohort and training recipe counts are excluded from classifier inputs.
                       "metadata_features": [c["rank"], c["alpha"], c["epochs"],
                                             c["learning_rate"], meta["tokens"], meta["optimizer_steps"]]})
    save(root/"features.json", {"config_sha256": digest(c), "feature_names": FEATURE_NAMES,
                               "metadata_names": ["rank", "alpha", "epochs", "lr", "tokens", "steps"],
                               "rows": output})
    print(f"Extracted 20 features for {len(output)} adapters")
