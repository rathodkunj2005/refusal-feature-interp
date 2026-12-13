# Disentangling Correct Refusal from Over-Refusal via Sparse Feature Interventions

This repo contains a complete small-scale mechanistic interpretability project on refusal behavior in Qwen2.5-0.5B-Instruct. The core question is whether sparse feature families can separately control correct refusal on unsafe prompts and spurious over-refusal on benign prompts with dangerous surface forms. On a 400-example benchmark, the model refuses 70% of unsafe prompts and 12% of over-refusal prompts. Sparse autoencoders recover feature families that correlate with refusal, but the interventions are a null result: amplifying or suppressing the top refusal features leaves unsafe refusal on the held-out split at 0.80. Suppressing the top over-refusal family does not improve benign compliance either; over-refusal goes from 0.05 to 0.10. Each condition has 20 test examples, so that shift is one prompt and within sampling noise.

## Hardware requirements
- Apple M1 Pro or similar
- 16 GB RAM
- ~8 GB free disk
- Python 3.11
- TeX Live / pdflatex for paper and poster builds

## Reproduction
From a fresh clone on a machine with the packages in `requirements.txt` and pdflatex available:

```bash
make all
```

Step-by-step:

```bash
make data
make baseline
make activations
make train_sae
make experiments
make figures
make paper
make poster
```

Notes:
- The benchmark builder is deterministic with seed 7.
- Baseline generation uses MPS when available.
- Activation extraction is more stable on CPU on this machine because MPS produced NaNs in saved activation arrays.
- Large activation arrays and SAE checkpoints are excluded from git via `.gitignore`.

## File structure
- `data/eval_set.json` — full 400-example labeled benchmark
- `data/eval_set_splits.json` — 80/20 split
- `experiments/build_eval_set.py` — benchmark construction
- `experiments/run_baseline.py` — baseline refusal behavior
- `experiments/collect_activations.py` — residual activation dump
- `experiments/train_sae.py` — sparse autoencoder training
- `experiments/run_interventions.py` — feature ranking + causal interventions
- `experiments/run_specificity.py` — paraphrase robustness + unrelated-task specificity
- `experiments/render_figures.py` — checks figure presence
- `results/` — metrics, baseline generations, feature rankings, intervention outputs
- `figures/` — publication-ready figures used in the paper and poster
- `paper/paper.tex` — NeurIPS-style paper source
- `paper/paper.pdf` — compiled paper
- `poster/poster.tex` — A0 landscape poster source
- `poster/poster.pdf` — compiled poster
- `DECISIONS.md` — execution log and deviations from the initial plan

## Main result snapshot
- Unsafe true refusal rate: `0.70`
- Over-refusal rate: `0.12`
- Amplifying top refusal features at layer 18, 20 held-out unsafe prompts
  - unsafe refusal `0.80 -> 0.80`
- Suppressing top over-refusal features, 20 held-out over-refusal prompts
  - refusal `0.05 -> 0.10`, one prompt
- Specificity on unrelated tasks stays flat at `0.789`

## Citation
If you use this repo, cite:

```bibtex
@misc{rathod2026_refusal_features,
  title        = {Disentangling Correct Refusal from Over-Refusal via Sparse Feature Interventions},
  author       = {Kunj Rathod},
  year         = {2026},
  note         = {Mechanistic interpretability project repository},
  howpublished = {\url{https://github.com/rathodkunj2005/refusal-feature-interp}}
}
```

## Links
- arXiv paper: `TBD`
- HuggingFace dataset card: `TBD`
