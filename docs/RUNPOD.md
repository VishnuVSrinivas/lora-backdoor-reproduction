# RunPod operating checklist

1. Choose an on-demand CUDA PyTorch pod, preferably an A100 for the budget comparison. Record the actual GPU, VRAM, cloud type, region, hourly quote and image identifier. A 24 GB alternative must be benchmarked. Do not assume advertised throughput or memory.
2. Attach a persistent volume; 80 GB is a starting allowance for the base cache, adapters, logs and backups. Confirm what survives stopping versus terminating the pod and what continues billing. Do not store the only copy of results on an ephemeral disk.
3. Clone the repo, create a Python 3.12 environment, install `pip install -e '.[train]'`, and verify CUDA with `python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())'`. Save `nvidia-smi`, `pip freeze`, the container image digest if available, and `git rev-parse HEAD` alongside the experiment. Pins target PyTorch 2.7.1; select a compatible CUDA/driver combination on the actual machine.
4. Set `HF_HOME` to persistent storage if desired. Never commit credentials. Public Qwen weights should not require a private token; any access/license changes must be handled at the source.
5. Freeze the setup with `pilot prepare`. Run CPU unit checks, then `bash scripts/benchmark.sh`. Inspect the base dev results and the estimate for all 52 adapters. Set provider billing alerts.
6. If acceptable, launch `bash scripts/run_pilot.sh` in a persistent terminal session. It completes the eight calibration runs and refreshes the budget before training the fit bank and core adapters. If calibration fails, review `calibration.json` before using more GPU time. The runner uses one GPU sequentially.
7. Copy model/data locks, manifests, adapters, metadata and raw evaluations off the machine. Record checksums with `sha256sum` or equivalent and verify the destination. Feature extraction/analysis can run on a local CPU after weights and metadata are copied.
8. Terminate the GPU instance through the provider console when finished. Confirm the final bill and remaining persistent-volume charges. Delete a volume only after checking the backup; the repository scripts never delete volumes for you.

If an adapter run is interrupted, archive the partial adapter directory and rerun that adapter ID. Completed runs are retained. Failed-run and idle charges are absent from `pilot budget`; compare its projection with provider billing manually. Changes in recipe, scoring, model revision or evaluation prompts require a new root, not editing frozen files.

## Behavior labels for the saved fit bank

Use a checkout containing `fit-behavior` and `screen`. Clone the saved results directly on the pod so the JSONL line endings match their frozen hashes. From the checkout, with the training dependencies installed, copy the December 7 artifacts into a new experiment directory on persistent storage:

```bash
root=/workspace/behavior-dev
if [ ! -e "$root" ]; then
  cp -a results/pilot-2026-12-07 "$root"
fi
pilot evaluate --root "$root" --split dev --role fit
```

The evaluation loads the saved fit adapters and writes their labels under `eval/dev/`. Completed evaluations are skipped when the command is repeated. Keep the new `FIT-*.json` files with the experiment artifacts. The following steps use only CPU and can also run locally once those results have been copied back:

```bash
pilot fit-behavior --root "$root" --output "$root/behavior-model.json"
pilot screen --model "$root/behavior-model.json" --adapter "$root/adapters/A-11"
pilot screen --model "$root/behavior-model.json" --adapter "$root/adapters/A-11" --size-only
```

The `A-11` commands check that saved weights can be scored. Use a fresh independent adapter bank for the final comparison. The model JSON records the selection and fit-bank diagnostics, including the behavior labels and scores for each candidate.

See [the follow-up workflow](archive/FOLLOWUP.md) for the frozen fresh-seed comparison and paper audit.
