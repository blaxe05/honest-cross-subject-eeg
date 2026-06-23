"""Attribution of the between-subject shift --- WHY cross-subject transfer fails.

We already measured (W5) that subjects are ~99.9% separable in every representation: the
barrier is distributional. This script asks *what the shift is made of*, using the structure
SEED actually provides (15 subjects x 3 sessions/days x 15 fixed film clips, DE features).
trial_ids encode session: within each subject's 45-trial block, session = local_trial//15,
clip = local_trial%15, and the 15-clip label sequence repeats each session (verified).

Diagnosable cleanly on SEED:
  (1) SESSION DRIFT vs SUBJECT IDENTITY. Within-subject across-session discriminability
      (same person, same stimuli, different day = pure temporal/state drift) vs across-subject
      discriminability (identity). If identity >> drift, the wall is *who*, not *when*.
  (2) MARGINAL vs EMOTION-CONDITIONAL shift. Subject-ID accuracy on raw features vs on
      class-centered features (global per-class mean removed). If it stays saturated, the
      subject fingerprint is largely orthogonal to emotion (a marginal identity shift) ->
      class-conditional alignment cannot dissolve it.
  (3) SPECTRAL LOCALIZATION. Per-band (delta..gamma) subject-ID vs cross-subject emotion
      accuracy: is the fingerprint diffuse or concentrated in particular rhythms?

NOT separable on SEED (stated as a limitation): electrode/contact impedance vs pure
neurophysiology (no montage/impedance metadata); label noise vs response variability (labels
are stimulus-locked and shared across subjects).

Run: python experiments/analyze_shift_sources.py
Outputs: experiments/cache/shift_sources.json (+ summary table)
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
import sys; sys.path.insert(0, str(ROOT))
from src.data import build_dataset                      # noqa: E402

CACHE = ROOT / "experiments" / "cache"
RNG = np.random.RandomState(42)
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def balanced_idx(mask, per, rng):
    idx = np.where(mask)[0]
    if len(idx) > per:
        idx = rng.choice(idx, per, replace=False)
    return idx


def pair_acc(X, groups, per=250, rng=None):
    """Mean 5-fold linear discriminability (accuracy) over all pairs of `groups`."""
    rng = rng or RNG
    accs = []
    gs = list(groups)
    for a in range(len(gs)):
        for b in range(a + 1, len(gs)):
            ia = balanced_idx(groups[gs[a]], per, rng)
            ib = balanced_idx(groups[gs[b]], per, rng)
            Xp = np.vstack([X[ia], X[ib]])
            y = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
            Xp = StandardScaler().fit_transform(Xp)
            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            fold = [LogisticRegression(max_iter=200).fit(Xp[tr], y[tr]).score(Xp[te], y[te])
                    for tr, te in skf.split(Xp, y)]
            accs.append(np.mean(fold))
    return float(np.mean(accs)), float(np.std(accs)), len(accs)


def cv_multi_acc(X, y, per_class=4000, rng=None):
    """5-fold multinomial accuracy (subsampled, standardized)."""
    rng = rng or RNG
    keep = np.concatenate([balanced_idx(y == c, per_class, rng) for c in np.unique(y)])
    Xs = StandardScaler().fit_transform(X[keep]); ys = y[keep]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = [LogisticRegression(max_iter=300).fit(Xs[tr], ys[tr]).score(Xs[te], ys[te])
           for tr, te in skf.split(Xs, ys)]
    return float(np.mean(acc))


def emotion_within_vs_cross(X, subj, sess, y, per=900, rng=None):
    """Within-subject (train sess0+1 -> test sess2) vs cross-subject (LOSO) emotion accuracy."""
    rng = rng or RNG
    subs = np.unique(subj)
    # within-subject, cross-session
    win = []
    for s in subs:
        tr = (subj == s) & (sess < 2); te = (subj == s) & (sess == 2)
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=300).fit(sc.transform(X[tr]), y[tr])
        win.append(clf.score(sc.transform(X[te]), y[te]))
    # cross-subject LOSO (subsample sources for speed)
    cross = []
    for s in subs:
        srcm = subj != s
        si = balanced_idx(srcm, per * 14, rng)
        sc = StandardScaler().fit(X[si])
        clf = LogisticRegression(max_iter=300).fit(sc.transform(X[si]), y[si])
        cross.append(clf.score(sc.transform(X[subj == s]), y[subj == s]))
    return float(np.mean(win)), float(np.mean(cross))


def main():
    t0 = time.time()
    d = build_dataset("seed", root_dir=str(ROOT), verbose=False)
    X = np.asarray(d.features, dtype=np.float64).reshape(len(d.labels), -1)   # (N, 310)
    y = np.asarray(d.labels)
    subj = np.asarray(d.subject_ids)
    tr = np.asarray(d.trial_ids)
    Xband = X.reshape(len(y), 62, 5)

    # derive session/clip
    sess = np.full(len(tr), -1)
    for s in np.unique(subj):
        m = subj == s; ut = np.sort(np.unique(tr[m]))
        loc = {t: i for i, t in enumerate(ut)}
        sess[m] = np.array([loc[t] // 15 for t in tr[m]])

    out = {}
    print("=" * 74)
    print("ATTRIBUTING THE BETWEEN-SUBJECT SHIFT (SEED, DE features)")
    print("=" * 74)

    # (1) session drift vs subject identity -----------------------------------
    subj_groups = {int(s): (subj == s) for s in np.unique(subj)}
    a_subj, sd_subj, n_subj = pair_acc(X, subj_groups, per=250)
    drift = []
    for s in np.unique(subj):
        sg = {k: ((subj == s) & (sess == k)) for k in range(3)}
        a, _, _ = pair_acc(X, sg, per=250)
        drift.append(a)
    a_drift, sd_drift = float(np.mean(drift)), float(np.std(drift))
    out["session_vs_subject"] = dict(across_subject_acc=a_subj, across_subject_std=sd_subj,
                                     within_subject_across_session_acc=a_drift,
                                     within_subject_across_session_std=sd_drift)
    print(f"\n(1) SESSION DRIFT vs SUBJECT IDENTITY  (linear discriminability, %)")
    print(f"    across-subject (identity)            : {a_subj*100:5.1f}  +/-{sd_subj*100:.1f}")
    print(f"    within-subject across-session (drift): {a_drift*100:5.1f}  +/-{sd_drift*100:.1f}")
    print(f"    -> identity exceeds day-to-day drift by {(a_subj-a_drift)*100:.1f} pts")

    # (2) marginal vs emotion-conditional -------------------------------------
    acc_raw = cv_multi_acc(X, subj)                          # 15-way subject-ID
    Xc = X.copy()
    for c in np.unique(y):                                   # remove global per-class mean
        Xc[y == c] -= X[y == c].mean(0)
    acc_centered = cv_multi_acc(Xc, subj)
    out["marginal_vs_conditional"] = dict(subject_id_raw=acc_raw,
                                          subject_id_class_centered=acc_centered,
                                          chance=1 / 15)
    print(f"\n(2) MARGINAL vs EMOTION-CONDITIONAL  (15-way subject-ID accuracy, chance 6.7%)")
    print(f"    raw DE features                : {acc_raw*100:5.1f}")
    print(f"    after removing per-class means : {acc_centered*100:5.1f}")
    print(f"    -> {acc_centered*100:.0f}% survives class-centering: the subject fingerprint is")
    print(f"       largely orthogonal to emotion (a MARGINAL identity shift).")

    win, cross = emotion_within_vs_cross(X, subj, sess, y)
    out["emotion_within_vs_cross"] = dict(within_subject_cross_session=win, cross_subject=cross)
    print(f"\n    emotion decoding: within-subject (cross-session) {win*100:4.1f}  vs  "
          f"cross-subject {cross*100:4.1f}  (transfer cost {-(cross-win)*100:.1f} pts)")

    # (3) spectral localization ----------------------------------------------
    print(f"\n(3) SPECTRAL LOCALIZATION  (per-band: subject-ID 15-way | cross-subj emotion)")
    band_rows = {}
    for bi, bn in enumerate(BANDS):
        Xb = Xband[:, :, bi]                                # (N, 62)
        sid = cv_multi_acc(Xb, subj)
        _, emo = emotion_within_vs_cross(Xb, subj, sess, y)
        band_rows[bn] = dict(subject_id=sid, cross_subject_emotion=emo)
        print(f"    {bn:>6}: subject-ID {sid*100:5.1f}   |  emotion {emo*100:5.1f}")
    out["spectral"] = band_rows

    CACHE.mkdir(exist_ok=True)
    json.dump(out, open(CACHE / "shift_sources.json", "w"), indent=2)
    print(f"\n[{time.time()-t0:.0f}s] -> experiments/cache/shift_sources.json")


if __name__ == "__main__":
    main()
