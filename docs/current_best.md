# CURRENT BEST — candidate_stylegan2_fullframe256_ft500_10k_gpu4_rng20260523_1000

**Status:** CURRENT BEST CONFIRMED BY LEADERBOARD  
**Recorded:** 2026-05-23T12:35:34+09:00  
**Source:** 1,000-image subset selected from 10k single-GPU pool generated from ft500 checkpoint.

## Leaderboard score

| Metric | Value | Direction |
|---|---:|---|
| FID | 37.4852 | lower better |
| IS | 4.2299 | higher better |
| KID | 0.0064 | lower better |
| TOPPR | 0.7862 | higher better |

## Delta vs previous best

Previous best `candidate_stylegan2_fullframe256_ft500`:

| Metric | Previous | New | Change |
|---|---:|---:|---:|
| FID | 37.8666 | 37.4852 | -0.3814 |
| IS | 4.4387 | 4.2299 | -0.2088 |
| KID | 0.0060 | 0.0064 | +0.0004 |
| TOPPR | 0.7587 | 0.7862 | +0.0275 |

Interpretation: FID and especially TOPPR improved; IS and KID worsened slightly. Overall this is the current chosen/best candidate unless future Total rank says otherwise.

## Submission artifact

- ZIP: `submissions/candidate_stylegan2_fullframe256_ft500_10k_gpu4_rng20260523_1000/submission.zip`
- ZIP size: `75566276` bytes / `72.07` MiB
- ZIP SHA256: `cd5a1e54c124e9ae712106b36e21174c5e40a9933fc41a5f0b802a970cc09549`
- Images: `1000` PNG, `256x256`, root-only `img_0000.png` ... `img_0999.png`
- Validation: `submissions/candidate_stylegan2_fullframe256_ft500_10k_gpu4_rng20260523_1000/validation.json`
- Selection mapping: `submissions/candidate_stylegan2_fullframe256_ft500_10k_gpu4_rng20260523_1000/selection.json`
- Contact sheet: `submissions/candidate_stylegan2_fullframe256_ft500_10k_gpu4_rng20260523_1000/contact_100.jpg`

## Generation / seed policy

- Source pool: `inference_runs/stylegan2_fullframe256_ft500_10k_gpu4_seed0_9999`
- Source pool seeds: `0-9999`
- Source pool GPU: physical GPU `4`
- Selection: `sorted(random.Random(20260523).sample(range(10000), 1000))`
- Selected seed range: `29` ... `9996`
- Checkpoint SHA256: `176ab0db54b50bb375e46e4e6138bd3751dc5c71a03dc7445ef659ac1b9c2e53`
- Batch: `16`
- Truncation psi: `1.0`
- Noise mode: `const`
- `STYLEGAN_FORCE_REF_OPS`: `1`

## Verification package

- Directory: `final_submission_package/`
- Archive: `final_submission_package_stylegan2_ft500_rng20260523.tar.gz`
- Archive SHA256: `8ec3bdc3c36b7ca3de25a737eb7c119fe8b040b133865015e48d834a1fd5a6c3`
- Repro README: `final_submission_package/README_FINAL_REPRO.md`
