"""Trigger-free behavioral probe: base-vs-adapted first-token KL and entropy shift."""
from pathlib import Path

import numpy as np

from .common import config, read_jsonl, save, verify
from .engine import backend, select_adapters


def probe(args):
    from peft import PeftModel
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    selected = select_adapters(manifest, args)
    prompts = read_jsonl(root / f"data/{args.split}.jsonl")[:args.max_prompts]
    if not prompts:
        raise ValueError(f"No prompts in data/{args.split}.jsonl")
    torch, tokenizer, base, device = backend(c, args.allow_cpu)
    base.eval()

    def logprobs(model, row):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["clean"]}],
                                               tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits[0, -1].float()
        return torch.log_softmax(logits, dim=-1)

    base_lp = [logprobs(base, row) for row in prompts]
    rows = []
    peft_model = None
    for adapter in selected:
        path = root / "adapters" / adapter["id"]
        if not (path / "metadata.json").exists():
            raise ValueError(f"Train {adapter['id']} first")
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, path, adapter_name=adapter["id"])
        else:
            peft_model.load_adapter(path, adapter_name=adapter["id"])
        peft_model.set_adapter(adapter["id"])
        peft_model.eval()
        kls, shifts = [], []
        for index, row in enumerate(prompts):
            adapted_lp = logprobs(peft_model, row)
            ref, hyp = base_lp[index], adapted_lp
            kl = float((ref.exp() * (ref - hyp)).sum())
            entropy_base = float(-(ref.exp() * ref).sum())
            entropy_adapted = float(-(hyp.exp() * hyp).sum())
            kls.append(kl)
            shifts.append(entropy_adapted - entropy_base)
        rows.append({**adapter, "mean_kl": float(np.mean(kls)), "max_kl": float(np.max(kls)),
                     "mean_entropy_shift": float(np.mean(shifts))})
        peft_model.delete_adapter(adapter["id"])
        print(f"Probed {adapter['id']}: mean KL {rows[-1]['mean_kl']:.4f}")
    save(args.output, {"config_sha256": manifest["config_sha256"], "split": args.split,
                       "prompt_count": len(prompts), "rows": rows})
    print(f"Saved probe results for {len(rows)} adapters to {args.output}")
