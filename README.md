# DGM Spring 2026 Face Generation Challenge

Reproducible inference code and seed records for the final StyleGAN2-based face generation candidate.

## Final candidate score

| Metric | Value |
|---|---:|
| FID | 37.4852 |
| IS | 4.2299 |
| KID | 0.0064 |
| TOPPR | 0.7862 |

## Repository layout

- `scripts/reproduce_final_submission.py` — end-to-end reproduction script
- `scripts/generate_stylegan_submission.py` — original generation helper
- `code/stylegan3/` — StyleGAN3 code used for StyleGAN2-compatible inference
- `env/pyproject.toml`, `env/uv.lock`, `env/requirements.txt` — environment specification
- `seeds/selection.json` — exact 1,000-image seed/submission mapping
- `docs/final_zip_validation.json` — validation evidence for the submitted ZIP
- `docs/current_best.md` — leaderboard result and artifact summary

## Checkpoint

Place the fine-tuned checkpoint at:

```text
weights/network-snapshot-000500.pkl
```

SHA256:

```text
176ab0db54b50bb375e46e4e6138bd3751dc5c71a03dc7445ef659ac1b9c2e53
```

## Reproduction command

From the repository root on a Linux CUDA machine with `uv`:

```bash
uv venv
uv sync --project env --frozen
mkdir -p weights
# Place network-snapshot-000500.pkl under weights/ before this step.
STYLEGAN_FORCE_REF_OPS=1 CUDA_VISIBLE_DEVICES=4 \
  uv run --project env python scripts/reproduce_final_submission.py \
  --package-root . \
  --network weights/network-snapshot-000500.pkl \
  --selection seeds/selection.json \
  --workdir reproduce_work \
  --zip-out reproduced_submission/submission.zip \
  --batch 16
```

If running with this repo as the package root and the environment created from `env/`, an equivalent command is:

```bash
cd env
uv sync --frozen
cd ..
STYLEGAN_FORCE_REF_OPS=1 CUDA_VISIBLE_DEVICES=4 \
  uv run --project env python scripts/reproduce_final_submission.py \
  --package-root . \
  --network weights/network-snapshot-000500.pkl \
  --selection seeds/selection.json \
  --workdir reproduce_work \
  --zip-out reproduced_submission/submission.zip \
  --batch 16
```

The original submitted ZIP is kept as the reference artifact. Bitwise image output is expected only under the original Linux/CUDA inference environment; other CPU/GPU or PyTorch versions may produce small pixel-level differences.

## Generation details

- Source checkpoint: StyleGAN2-compatible fine-tuned checkpoint at 500 kimg
- Source pool seeds: `0-9999`
- Source pool generation GPU: physical GPU `4`
- Batch: `16`
- Truncation psi: `1.0`
- Noise mode: `const`
- `STYLEGAN_FORCE_REF_OPS=1`
- Final selection: `sorted(random.Random(20260523).sample(range(10000), 1000))`

The exact source-seed to submission-filename mapping is stored in `seeds/selection.json`.

## Provenance

The images are generated from the fine-tuned StyleGAN checkpoint using the inference code and seed mapping in this repository.
