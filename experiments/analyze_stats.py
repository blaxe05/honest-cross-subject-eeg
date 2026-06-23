"""W2 --- Statistical rigor for the oracle-vs-honest audit.

For each original-code method (A2b), and across the 15 LOSO folds, test whether oracle
selection significantly exceeds honest selection. We report, per (oracle, honest) pair:
  * paired Wilcoxon signed-rank statistic + p-value (non-parametric, fold-paired);
  * mean paired difference Delta with a 95% bootstrap CI (10k resamples);
  * paired Cohen's d_z effect size.

Run: python experiments/analyze_stats.py
Output: experiments/cache/audit_stats.json (+ printed table)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "DMMR (O1)":  ("external/DMMR/dmmr_audit_results.json", "honest_srcval"),
    "PR-PL (O2)": ("external/PR-PL/prpl_audit_results.json", "honest_srcacc"),
    "MS-MDA (O3)":("external/MS-MDA/msmda_audit_results.json", "honest_srcval"),
}
RNG = np.random.RandomState(0)


def boot_ci(diff, n=10000, alpha=0.05):
    means = np.array([RNG.choice(diff, len(diff), replace=True).mean() for _ in range(n)])
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def cohen_dz(diff):
    return float(diff.mean() / (diff.std(ddof=1) + 1e-12))


def analyze(path, honest_key):
    d = json.load(open(ROOT / path))
    o = np.array([r["oracle"] for r in d]) * 100
    res = {}
    for hk in ("honest_last", honest_key):
        h = np.array([r[hk] for r in d]) * 100
        diff = o - h
        try:
            w, p = stats.wilcoxon(o, h)
        except ValueError:
            w, p = float("nan"), float("nan")
        lo, hi = boot_ci(diff)
        res[hk] = dict(oracle_mean=float(o.mean()), honest_mean=float(h.mean()),
                       delta=float(diff.mean()), ci95=[lo, hi],
                       wilcoxon_W=float(w), p=float(p), cohen_dz=cohen_dz(diff), n=len(diff))
    return res


def main():
    out = {}
    print(f"{'='*92}\nW2 --- ORACLE vs HONEST: paired significance (15 LOSO folds, original-code A2b)\n{'='*92}")
    hdr = f"{'method':>12} | {'selector':>12} | {'oracle':>6} | {'honest':>6} | {'Delta':>6} | {'95% CI':>15} | {'p':>9} | {'d_z':>5}"
    print(hdr); print("-" * len(hdr))
    for name, (path, hk) in FILES.items():
        r = analyze(path, hk)
        out[name] = r
        for sel, s in r.items():
            ci = f"[{s['ci95'][0]:.1f},{s['ci95'][1]:.1f}]"
            sig = "***" if s["p"] < 1e-3 else "**" if s["p"] < 1e-2 else "*" if s["p"] < 5e-2 else "ns"
            print(f"{name:>12} | {sel:>12} | {s['oracle_mean']:6.2f} | {s['honest_mean']:6.2f} | "
                  f"{s['delta']:6.2f} | {ci:>15} | {s['p']:.2e}{sig:>3} | {s['cohen_dz']:5.2f}")
    json.dump(out, open(ROOT / "experiments" / "cache" / "audit_stats.json", "w"), indent=2)
    print("\nAll oracle>honest gaps: paired Wilcoxon p, 95% bootstrap CI on Delta, Cohen's d_z. "
          "-> audit_stats.json")


if __name__ == "__main__":
    main()
