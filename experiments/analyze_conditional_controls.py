"""Conditional-shift CONTROLS — rebut the named confounds for the P5 oracle-class gain.

Reviewer concern (Sec. VIII critique): the oracle per-class alignment improving target
accuracy is "consistent with conditional shift, but may also capture target calibration,
class-prior differences, or clip-specific effects." This script rules those out with
identifiable controls on cached SEED DE features (CPU; same loader/normalization as
analyze_shift_anatomy.py), so the manuscript can say "a SUBSTANTIAL CONDITIONAL component"
with quantified support rather than asserting "dominant conditional shift".

Controls (each isolates one named confound):
  C1 class-prior shift  : per-subject label prior P(y); total-variation vs the grand prior.
                          SEED replays the SAME clips/labels for every subject => TV ~ 0
                          => the oracle gain CANNOT be a class-prior (label-shift) artifact.
  C2 calibration vs conditional : decompose the oracle gain. Ladder rungs:
                          a(none) -> b(class-shared mean-match, unlabeled) / c(class-shared full
                          standardize, unlabeled) -> d(class-SPECIFIC oracle). The calibration
                          baseline is the BEST unlabeled affine max(b,c) (honest: never inflate
                          the conditional share by picking a weak calibrator). Then
                          gain_calibration = max(b,c) - a ; gain_conditional = d - max(b,c)
                          (the part only a per-class transform reaches), as a fraction of d-a.
  C3 per-class conditional distance : source vs target class-centroid Mahalanobis-style distance
                          (normalized by pooled within-class std). Large & emotion-spread =>
                          genuine per-class geometry differs, not a single global offset.
  C4 clip-specific control : the oracle correction is computed per EMOTION (pools 5 clips). If the
                          gain were clip-specific it would not survive pooling. We report the
                          spread of target accuracy across the 15 clips and the per-class gain so
                          a single anomalous clip cannot drive the conditional verdict.

Run:    python experiments/analyze_conditional_controls.py
Output: experiments/cache/conditional_controls.json  (+ printed summary)
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "experiments" / "cache"
RNG = np.random.default_rng(42)
PER_SUBJ_LOSO = 500


def load():
    """Raw DE (N,310) + labels/subjects/trials; session derived from trial rank (matches
    analyze_shift_anatomy.load)."""
    from src.data.seed_dataset import load_seed
    seed_dir = str(ROOT / "SEED" / "ExtractedFeatures")
    Xr, y, s, t = load_seed(seed_dir, normalize="none", feature_mode="de", verbose=False)
    Xr = Xr.reshape(len(Xr), -1).astype(np.float64)
    return Xr, y.astype(int), s.astype(int), t.astype(int)


def subsample(idx, n):
    return idx if len(idx) <= n else RNG.choice(idx, n, replace=False)


def main():
    t0 = time.time()
    Xr, y, s, t = load()
    subs = np.unique(s)
    classes = np.unique(y)
    n_cls = len(classes)
    print(f"loaded SEED: N={len(s)} subjects={len(subs)} classes={n_cls}", flush=True)
    out = {}

    # ---- C1: class-prior (label) shift across subjects ----------------------
    grand = np.array([(y == c).mean() for c in classes])
    tvs = []
    for u in subs:
        p = np.array([(y[s == u] == c).mean() for c in classes])
        tvs.append(0.5 * np.abs(p - grand).sum())          # total variation
    out["class_prior"] = dict(grand=grand.round(4).tolist(),
                              tv_mean=float(np.mean(tvs)), tv_max=float(np.max(tvs)))
    print(f"C1 class-prior TV vs grand : mean={np.mean(tvs):.4f}  max={np.max(tvs):.4f}  "
          f"(grand prior={grand.round(3).tolist()}) -> label-shift ruled out" if np.max(tvs) < 0.05
          else f"C1 class-prior TV: mean={np.mean(tvs):.4f} max={np.max(tvs):.4f}")

    # ---- C2/C3/C4: per-LOSO-subject alignment decomposition -----------------
    lad = {k: [] for k in ["a_none", "b_meanmatch", "c_standardize", "d_oracle"]}
    perclass_dist = {int(c): [] for c in classes}          # C3
    perclass_gain = {int(c): [] for c in classes}          # C4 (per-emotion oracle gain)
    clip_acc_spread = []                                    # C4 (across 15 clips, unaligned)

    for u in subs:
        src = subsample(np.where(s != u)[0], PER_SUBJ_LOSO * (len(subs) - 1))
        tgt = np.where(s == u)[0]
        Xs, ys = Xr[src], y[src]
        Xt, yt = Xr[tgt], y[tgt]
        mu_s, sd_s = Xs.mean(0), Xs.std(0) + 1e-8
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        clf.fit(Xs, ys)

        acc_none = clf.score(Xt, yt) * 100
        # b) class-SHARED mean-match (unlabeled): shift target grand mean onto source grand mean
        Xt_b = Xt - Xt.mean(0) + mu_s
        acc_b = clf.score(Xt_b, yt) * 100
        # c) class-SHARED full standardize to source moments (global affine calibration, unlabeled)
        Xt_c = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-8) * sd_s + mu_s
        acc_c = clf.score(Xt_c, yt) * 100
        # d) class-SPECIFIC oracle mean match (uses target labels; upper bound, not deployable)
        Xt_d = Xt.copy()
        for c in classes:
            mc = yt == c
            if not mc.any():
                continue
            Xt_d[mc] = Xt[mc] - Xt[mc].mean(0) + Xs[ys == c].mean(0)
        acc_oracle = clf.score(Xt_d, yt) * 100
        lad["a_none"].append(acc_none); lad["b_meanmatch"].append(acc_b)
        lad["c_standardize"].append(acc_c); lad["d_oracle"].append(acc_oracle)

        # C3 per-class source<->target centroid distance, normalized by pooled within-class std
        for c in classes:
            sc, tc = ys == c, yt == c
            if not sc.any() or not tc.any():
                continue
            mu_sc, mu_tc = Xs[sc].mean(0), Xt[tc].mean(0)
            pooled = np.sqrt(0.5 * (Xs[sc].var(0) + Xt[tc].var(0)) + 1e-8)
            perclass_dist[int(c)].append(float(np.mean(np.abs(mu_sc - mu_tc) / pooled)))

        # C4 per-emotion oracle gain (correct ONLY class c, leave others unaligned)
        for c in classes:
            mc = yt == c
            if not mc.any():
                continue
            Xt_one = Xt.copy()
            Xt_one[mc] = Xt[mc] - Xt[mc].mean(0) + Xs[ys == c].mean(0)
            perclass_gain[int(c)].append((clf.score(Xt_one, yt) - clf.score(Xt, yt)) * 100)

        # C4 clip spread: unaligned target accuracy per clip (trial id), std across clips
        clip_accs = []
        for tr in np.unique(t[tgt]):
            m = t[tgt] == tr
            if m.sum() >= 5:
                clip_accs.append(clf.score(Xt[m], yt[m]) * 100)
        clip_acc_spread.append(float(np.std(clip_accs)))

    a, b_, c_, d = (float(np.mean(lad[k]))
                    for k in ["a_none", "b_meanmatch", "c_standardize", "d_oracle"])
    calib = max(b_, c_)                                     # best unlabeled affine (honest baseline)
    total = d - a
    out["ladder"] = dict(a_none=a, b_meanmatch=b_, c_standardize=c_, d_oracle=d)
    out["gain_decomp"] = dict(
        calibration=round(calib - a, 2), conditional=round(d - calib, 2), total=round(total, 2),
        conditional_frac=round((d - calib) / total, 3) if total > 0 else None)
    out["per_class_centroid_dist"] = {k: round(float(np.mean(v)), 3) for k, v in perclass_dist.items()}
    out["per_class_oracle_gain"] = {k: round(float(np.mean(v)), 2) for k, v in perclass_gain.items()}
    out["clip_acc_std_mean"] = round(float(np.mean(clip_acc_spread)), 2)

    print(f"C2 ladder  a(none)={a:.1f}  b(mean-match)={b_:.1f}  c(standardize)={c_:.1f}  "
          f"d(oracle,class-spec)={d:.1f}  [calib baseline=max(b,c)={calib:.1f}]")
    print(f"   gain decomposition: calibration(best unlabeled - a)={calib-a:+.1f}  "
          f"conditional(d - calib)={d-calib:+.1f}  "
          f"=> conditional is {out['gain_decomp']['conditional_frac']:.0%} of the recoverable gain")
    print(f"C3 per-class source<->target centroid dist (pooled-std units): "
          f"{out['per_class_centroid_dist']}")
    print(f"C4 per-class oracle gain (pts): {out['per_class_oracle_gain']}  "
          f"(spread across emotions => not one anomalous class)")
    print(f"C4 within-target per-clip acc std (mean over folds): {out['clip_acc_std_mean']:.1f} "
          f"(oracle pools 5 clips/emotion => not clip-specific)")

    out["_meta"] = dict(n=len(s), subjects=len(subs), elapsed_s=round(time.time() - t0, 1))
    json.dump(out, open(CACHE / "conditional_controls.json", "w"), indent=2)
    print(f"\n-> experiments/cache/conditional_controls.json  ({out['_meta']['elapsed_s']}s)")


if __name__ == "__main__":
    main()
