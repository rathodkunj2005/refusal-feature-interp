# Disentangling Correct Refusal from Over-Refusal via Sparse Feature Interventions

This repo contains a mechanistic-interpretability project on refusal behavior in Qwen2.5 instruction models. The core question is whether sparse feature families can separately control:
- correct refusal on genuinely unsafe prompts
- over-refusal on benign prompts with dangerous surface form

The original story was a simple SAE-intervention null. The updated story is sharper:
- TopK SAEs fix the "not sparse enough" objection.
- Larger n fixes the "underpowered" objection.
- The null survives anyway.
- Residual-stream steering works, which means the behavior is causal but entangled.

That is the actual result.

## Current headline findings

Verified from the checked-in follow-up artifacts:

- Judge vs rule agreement over the 400-prompt benchmark:
  - Cohen's kappa = `0.638`
  - rule-based unsafe refusal = `0.89`
  - judge-scored unsafe refusal = `0.70`
  - unsafe rule-vs-judge gap = `-0.19`
- 0.5B model:
  - residual directions for unsafe refusal and over-refusal are highly aligned at the main intervention layer
  - `cos(d_unsafe, d_overrefusal)` at layer 18 = `0.79`
  - suppressing the supposed over-refusal direction also suppresses unsafe refusal
- 1.5B replication:
  - the entanglement weakens at later layers rather than disappearing
  - cosine drops from `0.79` in the 0.5B run to `0.33` at layer 21 and `0.19` at layer 27
  - steering still works as a positive control: unsafe refusal goes `0.90 -> 0.25` at alpha `-4`
- Top-N sweep:
  - even suppressing `1000 / 7168` TopK features leaves unsafe refusal essentially unchanged (`0.88 -> 0.89`)

## What the results mean

The strongest conclusion is not "there is no refusal mechanism." That would be wrong.

A better conclusion is:
- there is a causal refusal axis in the residual stream
- sparse feature-family selection by class-mean ranking does not recover that axis
- in the 0.5B model, unsafe refusal and over-refusal are mostly stored on the same direction at the chosen layer

So the interesting negative result is methodological, not empty.

## Repository structure

- `data/` — benchmark and splits
- `experiments/` — data construction, baseline runs, activation dumps, SAE training, interventions, follow-up analyses
- `figures/` — figures used in the paper
- `paper/` — paper source and compiled PDF
- `poster/` — poster source and compiled PDF
- `results/` — compact checked-in metrics and summary artifacts
- `results_1_5b/` — 1.5B replication outputs
- `src/` — shared utilities, model hooks, judge and stats helpers
- `FINDINGS.md` — follow-up experiment writeup
- `DECISIONS.md` — execution log and deviations

## Reproduction

Environment:
- Python 3.11
- Apple Silicon is fine for the checked-in pipeline
- `pdflatex` for the paper build

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core pipeline:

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

Follow-up runs added after the first draft include scripts such as:
- `experiments/run_diff_of_means.py`
- `experiments/run_probes.py`
- `experiments/run_topk_interventions.py`
- `experiments/run_topk_sweep.py`
- `experiments/run_replication_1_5b.py`
- `experiments/rejudge_baseline.py`

## Main artifact pointers

- Paper PDF: `paper/paper.pdf`
- Main follow-up note: `FINDINGS.md`
- Judge-vs-rule summary: `results/judge_vs_rule.json`
- Top-N sweep: `results/topk_n_sweep.json`
- 0.5B intervention results: `results/topk_intervention_results.json`
- 1.5B replication summary: `results_1_5b/replication_summary.json`

## Important caveats

- The LLM judge is useful but not ground truth.
- The SAE-family intervention story is a negative result with a positive-control steering result, not a success story about clean disentanglement.
- Large activation dumps and checkpoint artifacts are intentionally not committed.

## Citation

If you use the repo, cite the repository metadata in `CITATION.cff`.

## Links

- GitHub: https://github.com/rathodkunj2005/refusal-feature-interp
