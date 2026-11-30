"""Paired statistics for comparing two VO configurations on the same data.

Per-pose or per-segment errors of two runs on the same sequence are paired (same timestamps / same segments).
Consecutive errors are strongly autocorrelated, so naive i.i.d. tests overstate significance. We report:

* the paired Wilcoxon signed-rank test on block means (blocks of ``block`` consecutive pairs, which removes most of
  the autocorrelation), and
* a moving-block bootstrap 95% confidence interval of the mean difference (``b - a``) and of the ratio of RMSEs.

A difference is called significant only when the CI of the mean difference excludes zero *and* p < 0.05.
"""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import asdict, dataclass  # Result container.

import numpy as np  # Arrays.
from scipy.stats import wilcoxon  # Signed-rank test.

from metricvision.core.types import FloatArray  # Shared types.


@dataclass(frozen=True)
class PairedComparison:
    """Comparison of paired errors a (baseline) and b (candidate).

    Attributes:
        n: Number of pairs.
        mean_a: Mean of a.
        mean_b: Mean of b.
        mean_diff: Mean of b - a (negative = b better).
        ci_low: Lower bound of the 95% block-bootstrap CI of mean_diff.
        ci_high: Upper bound.
        rmse_ratio: RMSE(b) / RMSE(a).
        rmse_ratio_ci_low: Lower 95% bound of that ratio.
        rmse_ratio_ci_high: Upper bound.
        p_value: Wilcoxon signed-rank p-value on block means.
        significant: CI excludes zero and p < 0.05.
        block: Block length used.
    """

    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    rmse_ratio: float
    rmse_ratio_ci_low: float
    rmse_ratio_ci_high: float
    p_value: float
    significant: bool
    block: int

    def to_dict(self) -> dict[str, float | int | bool]:
        """Plain dictionary.

        Returns:
            Field name -> value mapping.
        """
        return asdict(self)


def paired_comparison(a: FloatArray, b: FloatArray, block: int = 20, resamples: int = 2000, seed: int = 0) -> PairedComparison:
    """Compare paired error sequences.

    Args:
        a: (N,) errors of the baseline.
        b: (N,) errors of the candidate (same order).
        block: Block length (pairs) for the block bootstrap and the block means.
        resamples: Bootstrap resamples.
        seed: Random seed.

    Returns:
        The comparison.

    Raises:
        ValueError: If the inputs differ in length or are too short.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired errors must be 1-D arrays of equal length")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = a.size
    if n < 4:
        raise ValueError("need at least 4 pairs")
    block = int(max(1, min(block, n // 4)))
    d = b - a
    rng = np.random.default_rng(seed)
    num_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(resamples, num_blocks))
    index = (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n]
    boot_diff = d[index].mean(axis=1)
    boot_ratio = np.sqrt((b[index] ** 2).mean(axis=1)) / np.maximum(np.sqrt((a[index] ** 2).mean(axis=1)), 1e-15)
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    rlo, rhi = np.percentile(boot_ratio, [2.5, 97.5])
    usable = (n // block) * block
    block_means = d[:usable].reshape(-1, block).mean(axis=1)
    p = float(wilcoxon(block_means).pvalue) if block_means.size >= 6 and np.any(block_means != 0) else float("nan")
    rmse_ratio = float(np.sqrt(np.mean(b**2)) / max(np.sqrt(np.mean(a**2)), 1e-15))
    significant = bool((lo > 0 or hi < 0) and np.isfinite(p) and p < 0.05)
    return PairedComparison(
        int(n), float(a.mean()), float(b.mean()), float(d.mean()), float(lo), float(hi), rmse_ratio, float(rlo), float(rhi), p, significant, block
    )
