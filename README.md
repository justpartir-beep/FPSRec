# FPSRec-main

This directory reproduces `FPSRec: Unleash LLMs Potential in Social Recommendation for Mitigating Fine-grained Popularity Bias` on top of an `HDSR-main`-derived scaffold while keeping the original `HDSR-main` untouched.

## Layout

- `data/processed/<dataset>/seed_<seed>/`: cached paper-format splits and metadata
- `src/preprocess_fpsrec.py`: rebuild `Ciao`, `Epinions`, and `Yelp`
- `src/run_fpsrec.py`: train/evaluate FPSRec
- `src/run_hdsr_time.py`: local universality-style `HDSR+TIME` comparison
- `src/summarize_results.py`: aggregate 5-trial outputs into CSV and Markdown
- `docs/fpsrec_paper_code_mapping.md`: paper reading notes and paper-to-code mapping

## Environment

```bash
cd /root/shared-nvme/yby/socialrec_FPSRec/SIGIR25/baseline/FPSRec-main
conda env create -f environment.yml
conda activate fpsrec-sigir25
```

## Preprocess

```bash
cd src
python preprocess_fpsrec.py --dataset all --seeds 2024 2025 2026 2027 2028
```

## Train FPSRec

Single run:

```bash
cd src
python run_fpsrec.py --dataset Ciao --seed 2024 --config config/fpsrec_default.yaml --llm-backend offline_pattern
```

Validation search:

```bash
cd src
python run_fpsrec.py --dataset Yelp --seed 2024 --config config/fpsrec_default.yaml --search --llm-backend offline_pattern
```

Five-trial final evaluation:

```bash
cd src
for seed in 2024 2025 2026 2027 2028; do
  python run_fpsrec.py --dataset Epinions --seed ${seed} --config config/fpsrec_default.yaml --llm-backend offline_pattern
done
```

## HDSR+TIME

```bash
cd src
python run_hdsr_time.py --dataset Epinions --seed 2024 --config config/fpsrec_default.yaml
python run_hdsr_time.py --dataset Yelp --seed 2024 --config config/fpsrec_default.yaml
```

## Summaries

```bash
cd src
python summarize_results.py --results-root ../results
```

## Notes

- The anonymous paper repository currently returns `403`, so the local PDF is treated as the primary specification.
- The default LLM module is an offline and deterministic backend that preserves the paper’s data flow without requiring any external API.
- All paper-underspecified details and local reproduction assumptions are documented in `docs/fpsrec_paper_code_mapping.md`.
