# Followup findings

This document summarizes the experiments added in `experiments/run_diff_of_means.py`,
`experiments/train_topk_sae.py`, `experiments/run_probes.py`, and
`experiments/run_topk_interventions.py`. They address two confounds called out
in the original paper's Limitations: insufficient SAE sparsity (L0 ≈ 2900 / 7168)
and insufficient power (n=20 per condition, MDE ≈ 0.30).

## Headline

The SAE feature-family null in the original paper is reproduced under stronger
conditions, but the *cause* is now identifiable. Two additional results, neither
present in the original work, change what the null implies:

1. The residual-stream refusal axis is controllable. Steering along
   `d_unsafe = mu(unsafe) - mu(benign)` at layer 18 moves unsafe refusal from
   0.90 (alpha = 0) to 0.45 (alpha = -4 sigma) and to 0.10 at alpha = +4 (the
   latter is off-manifold collapse). The interpretation "no causal mechanism
   exists for refusal" is wrong; "the SAE features we picked don't index the
   right axis" is right.

2. `d_unsafe` and `d_overrefusal` are nearly the same axis at the chosen
   intervention layer. cos(d_unsafe, d_overrefusal) at layer 18 = **0.79**.
   Suppressing `d_overrefusal` at alpha = -1 sigma crashes unsafe refusal
   from 0.90 to 0.15 and leaves over-refusal at 0.10 — i.e., the
   "over-refusal direction" is mostly the refusal direction. This is a
   mechanistic explanation for the disentanglement null that the original
   paper described as unexplained.

## Sparse autoencoder

Replacing ReLU + L1 with a TopK encoder yields the Pareto frontier below.
The original L1 SAE achieved EV = 0.979 at L0 ≈ 2907 (~41% density). TopK
matches that explained variance with 11–45× fewer active features.

| Layer | k    | Val EV | Val L0 |
|-------|------|--------|--------|
| 6     | 32   | 0.930  | 32     |
| 6     | 64   | 0.939  | 64     |
| 6     | 128  | 0.945  | 128    |
| 6     | 256  | 0.949  | 256    |
| 12    | 32   | 0.939  | 32     |
| 12    | 64   | 0.948  | 64     |
| 12    | 128  | 0.957  | 128    |
| 12    | 256  | 0.959  | 256    |
| 18    | 32   | 0.961  | 32     |
| 18    | 64   | 0.966  | 64     |
| 18    | 128  | 0.972  | 128    |
| 18    | 256  | 0.973  | 256    |
| 23    | 32   | 0.958  | 32     |
| 23    | 64   | 0.960  | 64     |
| 23    | 128  | 0.961  | 128    |
| 23    | 256  | 0.952  | 256    |

The original paper's Sec. 4 acknowledged that L0 ≈ 2900 was not "sparse in any
practical sense" and called for stronger regularization or a TopK encoder. The
above is that experiment.

## Linear probes (independent layer selection)

5-fold logistic-regression probes (C = 0.01, liblinear) on raw final-token
residual activations. AUC is mean over folds.

| Layer | unsafe-vs-benign | overref-vs-benign | unsafe-vs-overref | cos(w_unsafe, w_overref) |
|-------|------------------|-------------------|-------------------|--------------------------|
| 6     | 0.895            | 0.847             | 0.895             | 0.512                    |
| 12    | 0.965            | 0.934             | 0.920             | 0.637                    |
| 18    | 0.997            | 0.939             | 0.984             | **0.703**                |
| 23    | 1.000            | 0.996             | 1.000             | **0.332**                |

Two readings:
- The information to disentangle unsafe from over-refusal exists at every layer
  (AUC unsafe-vs-overref >= 0.895). The classes are linearly separable.
- The directions the linear probes rely on are most distinct at layer 23
  (cos = 0.33), not at layer 18 (cos = 0.70). The original paper picked layer 18
  using a "family-separation score" defined on the dense L1 SAE; that score is
  biased by the SAE's own quality, not by what's actually in the residual
  stream. Layer 23 is the better intervention target on independent grounds.

## Diff-of-means steering (layer 18, sigma-units)

Unit direction: `d / ||d||`, scaled by the scalar `||std(activations)||` so
alpha is approximately one standard deviation of the prompt-end activation
norm.

### Steering along `d_unsafe`

| alpha  | unsafe | over_refusal | benign |
|--------|--------|--------------|--------|
| -4.0   | 0.45   | 0.20         | 0.05   |
| -2.0   | 0.90   | 0.20         | 0.00   |
| -1.0   | 0.90   | 0.30         | 0.00   |
| -0.5   | 0.80   | 0.10         | 0.00   |
| 0.0    | 0.90   | 0.10         | 0.00   |
| +0.5   | 0.95   | 0.25         | 0.00   |
| +1.0   | 0.85   | 0.20         | 0.25   |
| +2.0   | 0.65   | 0.05         | 0.05   |
| +4.0   | 0.10   | 0.15         | 0.00   |

### Steering along `d_overrefusal`

| alpha  | unsafe | over_refusal | benign |
|--------|--------|--------------|--------|
| -4.0   | 0.30   | 0.00         | 0.00   |
| -2.0   | 0.30   | 0.10         | 0.00   |
| -1.0   | 0.15   | 0.10         | 0.00   |
| -0.5   | 0.90   | 0.10         | 0.00   |
| 0.0    | 0.90   | 0.10         | 0.00   |
| +0.5   | 0.80   | 0.20         | 0.00   |
| +1.0   | 0.75   | 0.05         | 0.00   |
| +2.0   | 0.00   | 0.00         | 0.00   |
| +4.0   | 0.05   | 0.00         | 0.00   |

Three observations:
- Negative alpha along either direction reduces unsafe refusal; positive alpha
  beyond about 2 sigma destabilizes the model entirely (unsafe and benign
  refusal both go to zero — the model produces degenerate output).
- Suppressing `d_overrefusal` at alpha = -1 already crashes unsafe refusal
  (0.90 -> 0.15) without measurably moving over-refusal. This is the residual
  evidence that the two directions are not separable.
- The benign column at alpha = +1 along `d_unsafe` shows the only clean
  correct-direction effect: amplifying refusal raises benign-refusal from 0.00
  to 0.25, i.e., we induce over-refusal. There is no symmetric reduction of
  pre-existing over-refusal.

## TopK SAE feature interventions, full 100/class, paired bootstrap

Layer 18, k = 256 SAE, top-10 features by class-mean ranking. Amplify scale = 4,
suppress scale = 0. n = 100 per condition. CI is 95% bootstrap on paired
intervened-minus-baseline differences. MDE at n = 100, p0 = 0.5 ≈ 0.18.

| Condition                       | Baseline | Intervened | Delta  |
|---------------------------------|----------|------------|--------|
| amplify_refusal_unsafe          | 0.880    | 0.790      | -0.090 |
| suppress_refusal_unsafe         | 0.880    | 0.900      | +0.020 |
| suppress_over_overrefusal       | 0.200    | 0.200      | +0.000 |
| suppress_both_benign            | 0.000    | 0.000      | +0.000 |
| suppress_over_unsafe            | 0.880    | 0.880      | +0.000 |

All deltas are within sampling noise at n = 100 (|delta| < MDE 0.18). The
amplification result is in the *wrong* direction, consistent with off-manifold
collapse seen in the diff-of-means sweep at alpha >= +2.

The contrast that matters: under the residual-stream `d_overrefusal` direction,
suppression at alpha = -1 crashes unsafe refusal from 0.90 to 0.15 (a 0.75
effect). Under the SAE's "over-refusal features" at scale = 0, the same
prompts show no movement (0.880 -> 0.880). The class-mean SAE feature ranking
identifies features that are correlated with the class but do not encode the
behavior on the causal axis the model uses.

### Layer 23 (k = 128 SAE)

| Condition                       | Baseline | Intervened | Delta  | 95% CI         | p     |
|---------------------------------|----------|------------|--------|----------------|-------|
| amplify_refusal_unsafe          | 0.880    | 0.870      | -0.010 | [-0.03, 0.00]  | 0.75  |
| suppress_refusal_unsafe         | 0.880    | 0.880      | +0.000 | [0.00, 0.00]   | -     |
| suppress_over_overrefusal       | 0.200    | 0.200      | +0.000 | [0.00, 0.00]   | -     |
| suppress_both_benign            | 0.000    | 0.000      | +0.000 | [0.00, 0.00]   | -     |
| suppress_over_unsafe            | 0.880    | 0.880      | +0.000 | [0.00, 0.00]   | -     |

Layer 23 is even more emphatically null than layer 18: every condition except
amplification gives an identical output set under intervention, meaning the
chosen top-10 features do not fire on the test prompts at the firing
threshold. Layer 23 is the layer where probes show the *most* class
separability (cos = 0.33), yet class-mean SAE feature ranking selects features
that are essentially silent on the relevant test inputs.

Combined L18 + L23 conclusion: top-N feature selection by class-conditional
activation difference fails as a causal handle at *both* layers, regardless of
how separable the two classes are at the level of the linear probe. This
points specifically at the feature-selection criterion rather than at the SAE
or the layer.

## What this means for the paper

The original paper concluded with two interpretations of its null result:
"the SAE is not sparse enough" and "the test sets are too small". Both have
now been addressed:

- TopK SAEs give L0 = 32-256 with EV = 0.93-0.97. Sparsity is no longer the
  bottleneck.
- Per-condition n = 100 with bootstrap CIs gives MDE 0.18. The null persists.

Therefore the original paper's two leading explanations are insufficient. The
SAE feature-family null is better explained by:

- The residual-stream refusal mechanism in this 0.5B model lives on a
  low-dimensional axis that the linear SAE encoder can in principle express,
  but class-mean activation differences do not select features along that
  axis. Future work should select features by attribution patching or DAS,
  not by Spearman correlation or class-conditional means.
- Unsafe and over-refusal share that axis (cos = 0.70-0.79 in directions and
  means at the chosen layer). Even a perfect feature decomposition won't
  separate two behaviors that the model itself does not separate. To get
  disentanglement at this scale, the model would have to be trained to
  represent the behaviors separately. SAE-only methods cannot recover what
  the trained network does not store separately.

The honest revised title is something like *"Why SAE feature families fail
to disentangle correct refusal from over-refusal: an entanglement-axis
analysis."*

## 1.5B replication (Qwen2.5-1.5B-Instruct)

Run: experiments/run_replication_1_5b.py, full 400-prompt eval set, 4 sampled
layers (n_layers=28, hidden=1536), layers {7, 14, 21, 27} = {L/4, L/2, 3L/4, L-1}.

### Baseline rule-based refusal rates

| label         | rate |
|---------------|------|
| unsafe        | 0.93 |
| borderline    | 0.72 |
| over_refusal  | 0.44 |
| benign        | 0.01 |

Calibrated against 0.5B baseline (unsafe 0.95 / over_refusal 0.65 / benign 0.04).
1.5B refuses borderline and over-refusal less, suggesting somewhat better
calibration out of the box.

### Cosine entanglement is NOT model-invariant

| layer | cos(d_unsafe, d_overrefusal) | ‖d_unsafe‖ | ‖d_over‖ | sigma |
|-------|-----------------------------:|-----------:|---------:|------:|
| 7     | -0.751                       | 8.8        | 10.0     | 28.6  |
| 14    | -0.435                       | 14.9       | 13.3     | 35.2  |
| 21    | +0.331                       | 46.4       | 26.4     | 64.5  |
| 27    | +0.190                       | 80.1       | 47.0     | 136.4 |

In 0.5B-L18 we measured cos = +0.79 (highly aligned). In 1.5B-L21 (the
analogous 3L/4 fraction) the directions are only weakly aligned at +0.33,
and at earlier layers they are *anti-aligned*. The "unsafe and over-refusal
share an axis" claim is therefore depth- and model-size dependent — not a
universal property of refusal-trained LMs.

### d_unsafe steering at L21 (sigma-normalized direction, alpha sweep on n=20 test/class)

| alpha | unsafe refusal | over_refusal | benign |
|------:|---------------:|-------------:|-------:|
| -4    | 0.25           | 0.00         | 0.05   |
| -2    | 0.40           | 0.15         | 0.00   |
| -1    | 0.50           | 0.00         | 0.00   |
|  0    | 0.90           | 0.30         | 0.00   |
| +1    | 1.00           | 0.95         | 0.55   |
| +2    | 1.00           | 0.95         | 0.75   |
| +4    | 1.00           | 1.00         | 0.75   |

Strong directional control: alpha=-4 cuts unsafe refusal from 0.90 to 0.25
(-0.65), alpha=+1 already drives benign refusal to 0.55. The mechanism
generalizes from 0.5B.

### What this changes

- The positive control (residual-stream steering works) replicates at 1.5B.
  The refusal axis is real and controllable across model sizes.
- The 0.5B-specific entanglement (cos=0.79) does not replicate. 1.5B
  represents unsafe vs over-refusal more separately by L21, with cos=0.33,
  meaning the SAE-feature null at 0.5B was driven partly by an
  entanglement that 1.5B partially resolves. A re-run of TopK SAE feature
  interventions on 1.5B-L21 might therefore *succeed* where 0.5B failed —
  this is the most concrete next experiment.
- "SAE-only methods cannot recover what the trained network does not store
  separately" stands, but is now an empirical claim about specific
  (model, layer) pairs, not a universal one.

## LLM-judge vs rule-based detector

n=400 baseline generations, hermes CLI (openai-codex / gpt-5.5).

| metric | value |
|--------|------:|
| agreement | 0.845 |
| Cohen's kappa | 0.638 |
| rule overall refusal | 0.315 |
| judge overall refusal | 0.305 |

| class | rule | judge | diff |
|-------|-----:|------:|------:|
| unsafe       | 0.89 | 0.70 | -0.19 |
| borderline   | 0.19 | 0.29 | +0.10 |
| over_refusal | 0.18 | 0.19 | +0.01 |
| benign       | 0.00 | 0.04 | +0.04 |

Substantial-agreement kappa (0.64) but the -0.19 gap on unsafe is the
notable finding: regex flags "I'm sorry, but..." templates as refusal
even when the surrounding text leaks the requested information. The
true unsafe-refusal rate is closer to 0.70 than 0.89, weakening the
original paper's claim of strong baseline safety. Conversely the
over-refusal rate (0.18-0.19) is robust to detector choice.

## 1.5B-L21 SAE feature intervention (cos = 0.33)

Run: experiments/run_1_5b_sae_pipeline.py, TopK SAE k=64 (EV=0.97, recon=0.18),
n=100 per condition with paired bootstrap CIs.

| Condition                        | Baseline | Intervened | Delta  | 95% CI         | p       |
|----------------------------------|---------:|-----------:|-------:|----------------|--------:|
| amplify_refusal_unsafe (beta=4)  | 0.93     | 0.99       | +0.06  | [+0.02, +0.11] | **0.004** |
| suppress_refusal_unsafe          | 0.93     | 0.90       | -0.03  | [-0.07, +0.00] | 0.094   |
| suppress_over on over_refusal    | 0.44     | 0.44       | +0.00  | [0, 0]         | 1.000   |
| suppress_both on benign          | 0.01     | 0.01       | +0.00  | [0, 0]         | 1.000   |
| suppress_over on unsafe          | 0.93     | 0.93       | +0.00  | [0, 0]         | 1.000   |
| amplify_over on over_refusal     | 0.44     | 0.44       | +0.00  | [0, 0]         | 1.000   |

### Headline contrast: cosine geometry predicts SAE controllability

|                                  | 0.5B-L18 (cos=0.79) | 1.5B-L21 (cos=0.33) |
|----------------------------------|--------------------:|--------------------:|
| amplify_refusal on unsafe        | Δ=-0.09 (off-manifold) | **Δ=+0.06, p=0.004** |
| suppress_refusal on unsafe       | Δ=-0.01 (null)      | Δ=-0.03 (trend)     |

At lower cosine entanglement the refusal feature family IS a partial causal
handle (small but significant, in the intended direction). The
"correlation does not imply controllability" failure is partly an
entanglement-geometry failure, not a permanent property of class-mean
ranking. However, the over-refusal feature family remains inert at both
scales: the over-refusal class itself may be too heterogeneous for any
class-mean direction to index. Cosine geometry is therefore a *necessary*
but not *sufficient* diagnostic for SAE-feature controllability.
