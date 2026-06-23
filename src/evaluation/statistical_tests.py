"""
Statistical tests for comparing model performance across LOSO folds.

Provides paired t-tests, Wilcoxon signed-rank tests, and a convenience
function for comparing against multiple baselines with significance markers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def paired_ttest(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
) -> dict[str, float]:
    """Perform a paired t-test on two sets of per-fold scores.

    Parameters
    ----------
    scores_a : array-like
        Per-fold scores from method A.
    scores_b : array-like
        Per-fold scores from method B (same length).

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``'t_statistic'``, ``'p_value'``,
        ``'mean_diff'``, ``'std_diff'``.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b), "Score arrays must have the same length."

    t_stat, p_val = stats.ttest_rel(a, b)
    diff = a - b

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
    }


def wilcoxon_test(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
) -> dict[str, float]:
    """Perform a Wilcoxon signed-rank test on two sets of per-fold scores.

    Parameters
    ----------
    scores_a : array-like
        Per-fold scores from method A.
    scores_b : array-like
        Per-fold scores from method B (same length).

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``'w_statistic'``, ``'p_value'``,
        ``'mean_diff'``.

    Notes
    -----
    If all differences are zero, the test cannot be performed and a
    p-value of 1.0 is returned.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b), "Score arrays must have the same length."

    diff = a - b
    if np.all(diff == 0):
        return {
            "w_statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
        }

    w_stat, p_val = stats.wilcoxon(diff, alternative="two-sided")

    return {
        "w_statistic": float(w_stat),
        "p_value": float(p_val),
        "mean_diff": float(np.mean(diff)),
    }


def _significance_marker(p: float) -> str:
    """Return significance stars based on p-value.

    Parameters
    ----------
    p : float
        P-value.

    Returns
    -------
    str
        ``'***'`` for p<0.001, ``'**'`` for p<0.01, ``'*'`` for p<0.05,
        or ``'n.s.'`` otherwise.
    """
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "n.s."


def compare_methods(
    our_scores: list[float] | np.ndarray,
    baseline_dict: dict[str, list[float] | np.ndarray],
    method_name: str = "Ours",
) -> dict[str, Any]:
    """Compare our method against multiple baselines with both tests.

    Parameters
    ----------
    our_scores : array-like
        Per-fold accuracy scores from our method.
    baseline_dict : dict[str, array-like]
        Mapping from baseline name to its per-fold scores.
    method_name : str
        Name label for our method in the output table.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``'table'`` (formatted string), ``'raw'``
        (per-baseline test results), and ``'our_mean'`` / ``'our_std'``.
    """
    our = np.asarray(our_scores, dtype=np.float64)
    our_mean = float(np.mean(our))
    our_std = float(np.std(our))

    raw_results: dict[str, dict[str, Any]] = {}

    # Build table header
    header = (
        f"{'Method':<25s} | {'Mean±Std':>12s} | "
        f"{'Δ Mean':>8s} | {'t-test p':>10s} | {'Wilcox p':>10s} | {'Sig':>5s}"
    )
    separator = "-" * len(header)
    lines = [separator, header, separator]

    # Our method row
    lines.append(
        f"{method_name:<25s} | {our_mean:5.2f}±{our_std:4.2f}  | "
        f"{'---':>8s} | {'---':>10s} | {'---':>10s} | {'---':>5s}"
    )

    for name, baseline_scores in baseline_dict.items():
        bl = np.asarray(baseline_scores, dtype=np.float64)
        bl_mean = float(np.mean(bl))
        bl_std = float(np.std(bl))

        # Perform both tests
        tt = paired_ttest(our, bl)
        wt = wilcoxon_test(our, bl)

        # Use the more conservative p-value for significance marker
        sig = _significance_marker(min(tt["p_value"], wt["p_value"]))

        raw_results[name] = {
            "baseline_mean": bl_mean,
            "baseline_std": bl_std,
            "paired_ttest": tt,
            "wilcoxon": wt,
            "significance": sig,
        }

        lines.append(
            f"{name:<25s} | {bl_mean:5.2f}±{bl_std:4.2f}  | "
            f"{tt['mean_diff']:+7.2f} | {tt['p_value']:10.4f} | "
            f"{wt['p_value']:10.4f} | {sig:>5s}"
        )

    lines.append(separator)
    table = "\n".join(lines)

    print(table)

    return {
        "table": table,
        "raw": raw_results,
        "our_mean": our_mean,
        "our_std": our_std,
    }
