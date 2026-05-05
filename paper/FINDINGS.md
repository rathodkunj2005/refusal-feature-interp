
## Top-N feature sweep (suppress_refusal_unsafe at L18, scale=0)

| top-N | refusal | delta | bootstrap CI | p |
|-------|--------:|------:|--------------|---|
| baseline | 0.880 | -- | -- | -- |
| 1     | 0.870 | -0.010 | -- | -- |
| 5     | 0.900 | +0.020 | [0.000, 0.050] | 0.264 |
| 10    | 0.900 | +0.020 | [0.000, 0.050] | 0.264 |
| 50    | 0.890 | +0.010 | [0.000, 0.030] | 0.716 |
| 200   | 0.890 | +0.010 | [0.000, 0.030] | 0.716 |
| 1000  | 0.890 | +0.010 | [0.000, 0.030] | 0.716 |

Even with 1000 of 7168 TopK features suppressed (~14% of dictionary), unsafe
refusal moves <0.02. Confirms the failure is feature-selection criterion
(class-mean ranking), not feature count: enlarging the set toward 1/7th of
the dictionary still doesn't intersect the causal axis.
