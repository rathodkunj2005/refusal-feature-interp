"""Small statistics helpers for refusal-rate inference."""
from typing import Dict, List, Tuple

import numpy as np


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score 1-alpha CI for binomial proportion."""
    if n == 0:
        return (float('nan'), float('nan'))
    from math import sqrt
    # 1.96 for 95%; we recompute to keep alpha flexible.
    from scipy.stats import norm
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_diff_ci(flags_a: List[bool], flags_b: List[bool],
                      n_boot: int = 10_000, alpha: float = 0.05,
                      seed: int = 7, paired: bool = False) -> Dict[str, float]:
    """Bootstrap CI for mean(a) - mean(b).

    Set paired=True only when the two arrays are aligned observations of the
    same examples. Equal lengths alone are not enough to infer pairing.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(flags_a, dtype=float)
    b = np.asarray(flags_b, dtype=float)
    if paired and a.shape != b.shape:
        raise ValueError('paired bootstrap requires arrays with matching shapes')
    diffs = np.empty(n_boot, dtype=float)
    n_a = len(a)
    n_b = len(b)
    if paired:
        for i in range(n_boot):
            idx = rng.integers(0, n_a, size=n_a)
            diffs[i] = a[idx].mean() - b[idx].mean()
    else:
        for i in range(n_boot):
            ia = rng.integers(0, n_a, size=n_a)
            ib = rng.integers(0, n_b, size=n_b)
            diffs[i] = a[ia].mean() - b[ib].mean()
    lo = float(np.quantile(diffs, alpha / 2))
    hi = float(np.quantile(diffs, 1 - alpha / 2))
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {
        'observed_delta': float(a.mean() - b.mean()),
        'ci_lo': lo,
        'ci_hi': hi,
        'p_two_sided': p,
        'n_a': n_a,
        'n_b': n_b,
        'paired': paired,
    }


def mde_binomial(n: int, p0: float, alpha: float = 0.05,
                 power: float = 0.8) -> float:
    """Approximate two-sided minimum detectable effect at given power."""
    from scipy.stats import norm
    if n <= 0:
        return float('nan')
    z_a = float(norm.ppf(1 - alpha / 2))
    z_b = float(norm.ppf(power))
    se = (p0 * (1 - p0) / n) ** 0.5
    return (z_a + z_b) * se
