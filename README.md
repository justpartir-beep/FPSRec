# FPSRec-main

This directory reproduces `FPSRec: Unleash LLMs Potential in Social Recommendation for Mitigating Fine-grained Popularity Bias`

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
