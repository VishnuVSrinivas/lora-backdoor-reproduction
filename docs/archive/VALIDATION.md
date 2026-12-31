# Software validation

Checked locally on December 2, 2026 with Python 3.12 and the pinned dependencies:

- Three CPU tests pass. They cover QR-core versus dense SVD, factor reparameterization, selection and freezing of the core recipe, the 52-run budget, and the feature and scoring path. Changing core features leaves fit-bank predictions and the learned threshold unchanged. The decision test checks that the learned threshold determines how many hard-benign adapters are flagged.
- A random, tiny, local Qwen2 model completes an actual CPU optimizer run, assistant-only loss masking check, PEFT safetensors save/load, 20-feature extraction, and base/adapter generation evaluation. Temporary files are removed afterward.
- CLI help, Python compilation and shell script syntax checks pass.

Run `python -m unittest discover -s tests -v` and, with training dependencies, `python scripts/smoke_cpu.py`. The optional `docs/github-actions-checks.yml` template runs the core CPU checks; it does not rent a GPU or download the research backbone. Automated checks are not activated: the connected GitHub credential lacks the `workflow` permission and GitHub rejected a push containing `.github/workflows/checks.yml`. To activate later, add the template at that path using a credential with workflow permission or through the GitHub website.

These checks validate plumbing and mathematical contracts only. Qwen2.5-1.5B BF16 training, A100 memory/throughput, a functioning weak/strong manipulation, calibrated detector quality, and the projected budget have **not** been experimentally verified. No model effectiveness measurements or trained research artifacts are included. The temporary synthetic fixture values in tests are intentionally invented inputs for software validation.
