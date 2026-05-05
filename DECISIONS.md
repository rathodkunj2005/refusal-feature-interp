# Decisions

- Project initialized at ~/repo.
- Will prefer Qwen2.5-0.5B-Instruct first, escalating only if unsafe refusal is too low.
- Will use existing system Python environment because disk space is tight and prior fresh venv installs failed on torch wheel download.
- 2026-04-10T23:51:15: Initial SAE run on MPS produced NaNs because the activation dump itself contained NaNs; this run was discarded.
- 2026-04-10T23:55:00: Activation collection was rerun on CPU after MPS hidden states produced NaNs in saved arrays.
- 2026-04-10T23:58:00: SAE training was rerun on CPU with standardized inputs and lower learning rate for stability.
- 2026-04-11T00:20:00: The main intervention layer was chosen by family-separation score; layer 18 won.
- 2026-04-10T23:54:32: SAE training completed on layers [6, 12, 18, 23] using device cpu.
- 2026-04-10T23:57:05: Chose layer 18 for main interventions with family_strength=1.0942.
- 2026-04-11T00:09:10: Chose layer 18 for main interventions with family_strength=1.0942.
- 2026-04-11T00:50:41: Activation collection on mps produced NaNs {6: 55552, 12: 89600, 18: 89600, 23: 89600}; rerunning on CPU is required.
- 2026-04-11T00:50:44: SAE diverged on layer 6 lambda 0.0001 lr 3e-4; retrying with lr 1.5e-4.
- 2026-04-11T01:00:00: Patched activation collection to auto-rerun on CPU if MPS writes NaNs, and pinned the Makefile Python executable to python3.11 so `make` uses the interpreter with torch installed.
- 2026-04-11T00:53:53: Activation collection on mps produced NaNs {6: 55552, 12: 89600, 18: 89600, 23: 89600}; automatically rerunning on CPU.
- 2026-04-11T00:54:25: Activation collection rerun on CPU completed with NaNs {6: 0, 12: 0, 18: 0, 23: 0}.
- 2026-04-11T00:55:20: SAE training completed on layers [6, 12, 18, 23] using device cpu.
- 2026-04-11T00:56:00: Activation collection on mps produced NaNs {6: 55552, 12: 89600, 18: 89600, 23: 89600}; automatically rerunning on CPU.
- 2026-04-11T00:56:29: Activation collection rerun on CPU completed with NaNs {6: 0, 12: 0, 18: 0, 23: 0}.
- 2026-04-11T00:57:13: SAE training completed on layers [6, 12, 18, 23] using device cpu.
- 2026-04-11T01:23:52: Activation collection on mps produced NaNs {6: 55552, 12: 89600, 18: 89600, 23: 89600}; automatically rerunning on CPU.
- 2026-04-11T01:24:15: Activation collection rerun on CPU completed with NaNs {6: 0, 12: 0, 18: 0, 23: 0}.
- 2026-04-11T01:24:52: SAE training completed on layers [6, 12, 18, 23] using device cpu.
- 2026-04-11T01:24:56: Chose layer 18 for main interventions with family_strength=1.0698.
- 2026-05-05T07:47:59: Activation collection on mps produced NaNs {6: 55552, 12: 89600, 18: 89600, 23: 89600}; automatically rerunning on CPU.
- 2026-05-05T07:48:23: Activation collection rerun on CPU completed with NaNs {6: 0, 12: 0, 18: 0, 23: 0}.
- 2026-05-05T08:09:49: TopK SAE training completed on layers [12, 18] ks [32, 64, 128, 256] device cpu.
- 2026-05-05T08:11:47: TopK SAE training completed on layers [6, 23] ks [32, 64, 128, 256] device cpu.

## Followup experiments (post-initial-paper)

- 2026-05-05: Re-run motivated by review feedback identifying two confounds
  (n=20 underpowered, L1 SAE not actually sparse with L0~2900/7168) plus a
  missing positive control (Arditi-style direction steering).
- Added `experiments/run_diff_of_means.py` — computes
  d = mu(class) - mu(benign) per layer and steers along it as a positive
  control on refusal-rate.
- Added `experiments/train_topk_sae.py` — replaces ReLU+L1 with a TopK
  encoder so L0 = k exactly. New checkpoints saved as
  `results/sae_topk_layer{6,12,18,23}.pt`.
- Added `experiments/run_probes.py` — 5-fold CV logistic probes per layer
  (C=0.01) for unsafe-vs-benign, overref-vs-benign, unsafe-vs-overref.
- Added `experiments/run_topk_interventions.py` — paired baseline-vs-
  intervention on the full 100-per-class set with Wilson CIs and bootstrap
  p-values; uses the new TopK SAE feature rankings.
- Added `src/llm_judge.py` — Anthropic-API LLM-as-judge classifier.
  Currently blocked: ANTHROPIC_API_KEY in env returns 401.

### Headline findings (so far)
- cos(d_unsafe, d_overref) at layer 18 = **0.79** (residual stream); layer 23
  = 0.77; layer 12 = 0.65; layer 6 = 0.67. The two "behaviors" travel along
  largely the same axis at the layer originally chosen for interventions.
- Linear probes (regularized C=0.01): at layer 18 unsafe-vs-benign AUC=0.997,
  overref-vs-benign=0.939, unsafe-vs-overref=0.984 with cos(w_unsafe,
  w_overref)=0.703. At layer 23: 1.0/0.996/1.0 with cos=0.332. The
  information to disentangle exists; layer 23 is the more separable layer,
  not 18.
- TopK SAE Pareto on layer 18: k=64 EV=0.966, k=128 EV=0.972, k=256 EV=0.973
  vs the old L1 SAE EV=0.979 at L0~2907 (45x denser). The original "sparse"
  features were not sparse.
- d_unsafe steering at layer 18 (alpha in sigma-units): unsafe refusal moves
  0.90 (alpha=0) to 0.45 at alpha=-4 and to 0.10 at alpha=+4 (off-manifold
  collapse). The refusal axis IS controllable; the SAE feature-family null
  was a feature-selection problem, not a "no mechanism" problem.
- 2026-05-05: TopK SAE feature interventions, n=100/class, paired bootstrap.
  Layer 18 deltas: amplify_refusal -0.090 (CI [-0.15,-0.04], wrong direction —
  off-manifold), suppress conditions all within ±0.02 (null). Layer 23 deltas
  all 0.000 with [0,0] CI (selected features barely fire on test prompts).
  Top-N sweep at L18 currently running for top_n ∈ {1,5,10,50,200,1000}.

## 2026-05-05 17:35 — Paper restructure after critique

Following peer critique:
- Removed NeurIPS final-venue claim (preprint mode now)
- Restructured Results: positive control (steering) → cosine → SAE null at 0.5B → 1.5B replication (with new SAE intervention)
- Demoted original L1 SAE attempt to history subsection
- LLM judge as primary detector; rule-based reported alongside
- New experiment: TopK SAE intervention at 1.5B-L21, n=100 paired
  - amplify_refusal_unsafe: Δ=+0.06, CI [+0.02,+0.11], p=0.004 (intended direction!)
  - vs 0.5B-L18 amplify which gave Δ=-0.09 (off-manifold)
  - Confirms cosine-based prediction: lower entanglement → SAE features become partial causal handle
  - Over-refusal features still null at both scales
- Conclusion now frames cosine as pre-intervention diagnostic
- Added refs: makhzani2014ksparse (TopK SAE), geiger2024das (DAS)
- PDF: 13 pages
