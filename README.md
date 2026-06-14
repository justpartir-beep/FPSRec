# FPSRec-main

This directory reproduces `FPSRec: Mitigating Fine-grained Popularity Bias for Social Recommendation`

## Preprocess

```bash
cd src
python preprocess_fpsrec.py --dataset all --seeds 2024 2025 2026 2027 2028
```

## Train FPSRec

Single run:

```bash
cd src
python run_fpsrec.py --dataset Ciao --seed 2024 --config config/fpsrec_default.yaml
```
