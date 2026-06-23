"""W10 --- Anatomy of the cross-subject shift: WHY does generalization fail?

Sections 6--7 establish THAT the between-subject shift is maximal and representation-invariant.
This script asks WHAT KIND of shift it is, by ruling candidate sources in or out with
identifiable probes on SEED DE features (per-subject z-scored = the field standard, which
already removes each subject's global mean + per-channel scale: i.e. electrode-gain / DC-offset
confounds). SEED reuses the SAME 15 film clips with the SAME labels across all 3 sessions, so
session is a clean held-out axis (recovered from trial_ids: 45 trials/subject, 15 per session).

Probes (each rules a source IN or OUT):
  P1  within-subject within-session accuracy  -> label/signal quality  (high => labels learnable)
  P2  within-subject CROSS-session accuracy    -> session drift          (vs P1 = drift cost)
  P3  cross-subject linear accuracy (LOSO)      -> the barrier            (vs P2 = identity cost)
  P4  between-subject discriminability, raw vs per-subject z-scored
                                                -> electrode/scale        (persists => not scale)
  P5  marginal-vs-conditional alignment ladder  -> covariate vs conditional shift  (THE key)
        a none | b global-mean match (unlabeled) | c full standardize (unlabeled, CORAL-lite)
        d ORACLE per-class mean match (uses target labels = upper bound, not deployable)
      a~b~c << d  =>  the recoverable shift is CONDITIONAL, fixable only with target labels
      => marginal-aligning DA cannot help (explains the honest DA collapse of Sec. 5)
  P6  per-band between-subject discriminability -> spatial/spectral localization (broadband?)

Run:    python experiments/analyze_shift_anatomy.py
Output: experiments/cache/shift_anatomy.json  (+ printed summary)
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "experiments" / "cache"
RNG = np.random.default_rng(42)
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
PER_SUBJ_PAIR = 400      # subsample per subject for pairwise discriminability (speed)
PER_SUBJ_LOSO = 500      # subsample per source subject for the LOSO linear probe


# ----------------------------------------------------------------------
# data: raw DE (N,62,5) + labels/subjects/trials from cache; derive session
# ----------------------------------------------------------------------
def load():
    from src.data.seed_dataset import load_seed
    seed_dir = str(ROOT / "SEED" / "ExtractedFeatures")
    # raw (un-normalized) DE so we control the alignment ourselves
    Xr, y, s, t = load_seed(seed_dir, normalize="none", feature_mode="de", verbose=False)
    Xr = Xr.reshape(len(Xr), 62, 5).astype(np.float64)
    s = s.astype(int); y = y.astype(int); t = t.astype(int)
    # session from trial rank within subject (45 trials -> 3 sessions of 15)
    sess = np.full(len(s), -1, dtype=int)
    for u in np.unique(s):
        m = s == u
        uniq = np.sort(np.unique(t[m]))
        per = max(1, len(uniq) // 3)
        rank = {tr: i for i, tr in enumerate(uniq)}
        sess[m] = np.array([min(2, rank[x] // per) for x in t[m]])
    return Xr, y, s, t, sess


def zscore_per_subject(X, s):
    """Per-subject z-score (field standard); removes each subject's mean + per-feature scale."""
    Z = X.copy()
    for u in np.unique(s):
        m = s == u
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        Z[m] = (X[m] - mu) / sd
    return Z


def lin_acc_grouped(X, y, groups, n_splits=3):
    """Linear (LogReg) accuracy, grouped by trial so windows never straddle the split."""
    ns = min(n_splits, len(np.unique(groups)))
    if ns < 2:
        return np.nan
    accs = []
    for tr, te in GroupKFold(ns).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        clf.fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs)) * 100.0


def discrim(Xi, Xj):
    """Subject-pair linear discriminability (held-out accuracy); 1.0 => perfectly separable."""
    X = np.vstack([Xi, Xj]); yb = np.r_[np.zeros(len(Xi)), np.ones(len(Xj))]
    g = np.arange(len(X))                         # i.i.d. rows: plain 5-fold
    from sklearn.model_selection import StratifiedKFold
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yb):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, C=1.0))
        clf.fit(X[tr], yb[tr]); accs.append(clf.score(X[te], yb[te]))
    return float(np.mean(accs)) * 100.0


def main():
    t0 = time.time()
    Xr, y, s, t, sess = load()
    Xz = zscore_per_subject(Xr, s)
    subs = np.unique(s)
    Xr2 = Xr.reshape(len(Xr), -1); Xz2 = Xz.reshape(len(Xz), -1)
    print(f"loaded SEED: N={len(s)} subjects={len(subs)} "
          f"sessions/subj={[int((sess[s==subs[0]]==k).any()) for k in range(3)]}", flush=True)
    out = {}

    # ---- P1/P2: within-subject ceilings (within-session vs cross-session) ----
    win_acc, cross_acc = [], []
    for u in subs:
        m = s == u
        Xu, yu, tu, su = Xz2[m], y[m], t[m], sess[m]
        # P1 within-session: grouped (trial) CV inside each session, averaged
        per_sess = [lin_acc_grouped(Xu[su == k], yu[su == k], tu[su == k], 3)
                    for k in np.unique(su)]
        win_acc.append(np.nanmean(per_sess))
        # P2 cross-session: leave-one-session-out within the subject
        loso_s = []
        for k in np.unique(su):
            tr, te = su != k, su == k
            if len(np.unique(yu[tr])) < 2:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
            clf.fit(Xu[tr], yu[tr]); loso_s.append(clf.score(Xu[te], yu[te]) * 100)
        cross_acc.append(np.mean(loso_s))
    out["within_session_acc"] = float(np.mean(win_acc))
    out["cross_session_acc"] = float(np.mean(cross_acc))
    print(f"P1 within-subject within-session : {out['within_session_acc']:.2f}%  (label/signal ceiling)")
    print(f"P2 within-subject cross-session  : {out['cross_session_acc']:.2f}%  (session-drift transfer)")

    # ---- P3: cross-subject linear LOSO (the barrier), with alignment ladder (P5) ----
    def subsample(idx, n):
        return idx if len(idx) <= n else RNG.choice(idx, n, replace=False)

    ladders = {k: [] for k in ["a_none", "b_globalmean", "c_standardize", "d_oracle_class"]}
    barrier_z = []
    for u in subs:
        src = np.where(s != u)[0]; tgt = np.where(s == u)[0]
        src = subsample(src, PER_SUBJ_LOSO * 14)
        Xs, ys = Xr2[src], y[src]                    # raw source
        mu_s, sd_s = Xs.mean(0), Xs.std(0) + 1e-8
        Xt, yt = Xr2[tgt], y[tgt]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        clf.fit(Xs, ys)
        # cross-subject on per-subject z-scored DE (same features as the nesting P1/P2)
        clf_z = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        clf_z.fit(Xz2[src], ys)
        barrier_z.append(clf_z.score(Xz2[tgt], yt) * 100)
        # a) no alignment
        ladders["a_none"].append(clf.score(Xt, yt) * 100)
        # b) global mean match (unlabeled): shift target mean onto source mean
        Xt_b = Xt - Xt.mean(0) + mu_s
        ladders["b_globalmean"].append(clf.score(Xt_b, yt) * 100)
        # c) full per-feature standardize to source moments (unlabeled CORAL-lite)
        Xt_c = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-8) * sd_s + mu_s
        ladders["c_standardize"].append(clf.score(Xt_c, yt) * 100)
        # d) ORACLE per-class mean match (uses target labels -> upper bound, NOT deployable)
        Xt_d = Xt.copy()
        for c in np.unique(yt):
            mc = yt == c
            src_c = Xs[ys == c].mean(0)
            Xt_d[mc] = Xt[mc] - Xt[mc].mean(0) + src_c
        ladders["d_oracle_class"].append(clf.score(Xt_d, yt) * 100)
    out["barrier_linear_acc"] = float(np.mean(ladders["a_none"]))          # raw DE
    out["barrier_linear_acc_zscored"] = float(np.mean(barrier_z))           # per-subj z-scored
    out["align_ladder"] = {k: float(np.mean(v)) for k, v in ladders.items()}
    print(f"P3 cross-subject linear (LOSO)   : raw={out['barrier_linear_acc']:.2f}%  "
          f"z-scored={out['barrier_linear_acc_zscored']:.2f}%  (the barrier)")
    print(f"P5 alignment ladder  a(none)={out['align_ladder']['a_none']:.1f}  "
          f"b(globalmean)={out['align_ladder']['b_globalmean']:.1f}  "
          f"c(standardize)={out['align_ladder']['c_standardize']:.1f}  "
          f"d(ORACLE class)={out['align_ladder']['d_oracle_class']:.1f}")

    # ---- balanced per-subject subsample for pairwise discriminability ----
    bysub_z, bysub_r = {}, {}
    for u in subs:
        idx = np.where(s == u)[0]
        idx = subsample(idx, PER_SUBJ_PAIR)
        bysub_z[u] = Xz2[idx]; bysub_r[u] = Xr2[idx]

    # ---- P4: electrode/scale --- between-subject discriminability raw vs z-scored ----
    def mean_between_discrim(bysub):
        vals = []
        for a in range(len(subs)):
            for b in range(a + 1, len(subs)):
                vals.append(discrim(bysub[subs[a]], bysub[subs[b]]))
        return float(np.mean(vals)), vals
    draw, _ = mean_between_discrim(bysub_r)
    dz, _ = mean_between_discrim(bysub_z)
    out["between_subj_discrim_raw"] = draw
    out["between_subj_discrim_zscored"] = dz
    print(f"P4 between-subject discriminability: raw={draw:.2f}%  per-subj z-scored={dz:.2f}%  "
          f"(z-scoring removes mean+scale; shift persists => not an electrode/scale artifact)")

    # ---- P2b: within-subject BETWEEN-session discriminability (own two days) ----
    wb = []
    for u in subs:
        m = s == u; Xu, su = Xz2[m], sess[m]
        ks = np.unique(su)
        for ia in range(len(ks)):
            for ib in range(ia + 1, len(ks)):
                Xi = Xu[su == ks[ia]]; Xj = Xu[su == ks[ib]]
                if len(Xi) > PER_SUBJ_PAIR: Xi = Xi[RNG.choice(len(Xi), PER_SUBJ_PAIR, replace=False)]
                if len(Xj) > PER_SUBJ_PAIR: Xj = Xj[RNG.choice(len(Xj), PER_SUBJ_PAIR, replace=False)]
                wb.append(discrim(Xi, Xj))
    out["within_subj_between_session_discrim"] = float(np.mean(wb))
    print(f"P2b within-subj between-session discriminability: "
          f"{out['within_subj_between_session_discrim']:.2f}%  (own two days; vs {dz:.1f}% between subjects)")

    # ---- P6: per-band between-subject discriminability (localization) ----
    band_d = {}
    for bi, band in enumerate(BANDS):
        bysub_b = {u: bysub_z[u].reshape(-1, 62, 5)[:, :, bi] for u in subs}
        vals = []
        for a in range(len(subs)):
            for b in range(a + 1, len(subs)):
                vals.append(discrim(bysub_b[subs[a]], bysub_b[subs[b]]))
        band_d[band] = float(np.mean(vals))
    out["per_band_discrim"] = band_d
    print("P6 per-band between-subject discriminability: " +
          "  ".join(f"{b}={band_d[b]:.1f}" for b in BANDS))

    # NOTE: the 15-way subject-identity orthogonality probe (subject-ID before vs after removing
    # per-class means) is computed in the companion script experiments/analyze_shift_sources.py
    # on the stable per-subject-z-scored model inputs (raw load_seed DE is ill-conditioned for the
    # multinomial fit here): subject-ID 30.7% -> 30.8% class-centered (chance 6.7%), i.e. the
    # subject fingerprint is orthogonal to the emotion code. Cross-checked across both scripts.

    out["_meta"] = dict(n=len(s), subjects=len(subs), elapsed_s=round(time.time() - t0, 1))
    json.dump(out, open(CACHE / "shift_anatomy.json", "w"), indent=2)
    print(f"\n-> experiments/cache/shift_anatomy.json  ({out['_meta']['elapsed_s']}s)")


if __name__ == "__main__":
    main()
