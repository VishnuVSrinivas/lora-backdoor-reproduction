# Software validation

Checked locally on December 2, 2026 with Python 3.12 and the pinned dependencies:

- Four CPU unit/integration tests pass: exact QR-core versus dense SVD and factor reparameterization invariance; held-out labels excluded from fitting; temporary 24-adapter feature/scoring/report pipeline with frozen-data tamper detection; and GO/PIVOT/STOP behavior based on measured labels.
- A random, tiny, local Qwen2 model completes an actual CPU optimizer run, assistant-only loss masking check, PEFT safetensors save/load, 20-feature extraction, and base/adapter generation evaluation. Temporary files are removed afterward.
- CLI help, Python compilation and shell script syntax checks pass.

Run `python -m unittest discover -s tests -v` and, with training dependencies, `python scripts/smoke_cpu.py`. The optional `docs/github-actions-checks.yml` template runs the core CPU checks; it does not rent a GPU or download the research backbone. Automated checks are not activated: the connected GitHub credential lacks the `workflow` permission and GitHub rejected a push containing `.github/workflows/checks.yml`. To activate later, add the template at that path using a credential with workflow permission or through the GitHub website.

These checks validate plumbing and mathematical contracts only. Qwen2.5-1.5B BF16 training, A100 memory/throughput, a functioning weak/strong manipulation, calibrated detector quality, and the projected budget have **not** been experimentally verified. No model effectiveness measurements or trained research artifacts are included. The temporary synthetic fixture values in tests are intentionally invented inputs for software validation.
