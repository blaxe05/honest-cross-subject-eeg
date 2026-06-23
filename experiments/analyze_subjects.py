"""Per-subject quality / transferability audit (model-independent).

Diagnoses *why* a few subjects (notably subject 3 on SEED) cap the
cross-subject mean. Uses simple linear probes + distribution statistics on
the DE features directly — NOT our MLP — so the findings are an unbiased
property of the data, not of our architecture.

For each subject it reports:
  within   : within-subject decodability (5-fold CV, linear probe).
             Can emotion be read out from THIS subject's own EEG at all?
  loso     : leave-this-subject-out linear-probe accuracy (train on all
             others, test on this subject) — the cross-subject number a
             simple linear model gets, mirroring our LOSO protocol.
  gap      : within - loso. Large gap => distribution SHIFT (transfer
             problem, model-fixable). Small within => DATA-QUALITY problem
             (this subject's EEG is weakly emotion-informative).
  outlier  : z-scored distance of the subject's raw-feature centroid to the
             grand centroid — how far this subject sits from the population.
  sil      : silhouette of emotion labels within the subject (class
             separability; higher = cleaner emotion structure).

Both window-level and trial-level (soft-vote) accuracies are reported.

Run:  python experiments/analyze_subjects.py [seed|seediv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_SUBJECTS  # noqa: E402
from src.data.seed_dataset import load_seed, load_seediv  # noqa: E402


def _flat(f: np.ndarray) -> np.ndarray:
    return f.reshape(len(f), -1)


def _trial_vote_acc(proba: np.ndarray, y: np.ndarray, tr: np.ndarray) -> float:
    """Trial-level accuracy via mean-probability soft voting."""
    correct = total = 0
    for tid in np.unique(tr):
        m = tr == tid
        pred = proba[m].mean(axis=0).argmax()
        correct += int(pred == y[m][0])
        total += 1
    return 100.0 * correct / max(total, 1)


def _probe() -> LogisticRegression:
    # Multinomial logistic regression — a clean, fast linear decodability probe.
    return LogisticRegression(max_iter=200, C=1.0, n_jobs=-1)


def within_subject(fn: np.ndarray, y: np.ndarray, tr: np.ndarray) -> tuple[float, float]:
    """5-fold within-subject CV accuracy (window-level, trial-level)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    w_accs, t_accs = [], []
    for tr_idx, te_idx in skf.split(fn, y):
        clf = _probe().fit(fn[tr_idx], y[tr_idx])
        proba = clf.predict_proba(fn[te_idx])
        w_accs.append(100.0 * (proba.argmax(1) == y[te_idx]).mean())
        t_accs.append(_trial_vote_acc(proba, y[te_idx], tr[te_idx]))
    return float(np.mean(w_accs)), float(np.mean(t_accs))


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    if name == "seed":
        seed_dir = str(ROOT / "SEED" / "ExtractedFeatures")
        fn, y, s, tr = load_seed(seed_dir, normalize="per_subject", verbose=True)
        fr, *_ = load_seed(seed_dir, normalize="none", verbose=False)
    else:
        sdir = str(ROOT / "SEED-IV" / "eeg_feature_smooth")
        fn, y, s, tr = load_seediv(sdir, normalize="per_subject", verbose=True)
        fr, *_ = load_seediv(sdir, normalize="none", verbose=False)

    fn, fr = _flat(fn), _flat(fr)
    subjects = np.unique(s)

    # Grand centroid on raw features for outlier distance.
    grand = fr.mean(axis=0, keepdims=True)
    subj_dist = {}
    for su in subjects:
        c = fr[s == su].mean(axis=0, keepdims=True)
        subj_dist[su] = float(np.linalg.norm(c - grand))
    d = np.array([subj_dist[su] for su in subjects])
    d_z = (d - d.mean()) / (d.std() + 1e-9)

    print(f"\n{'='*78}")
    print(f"PER-SUBJECT AUDIT [{name}]  (linear probe on DE features, model-independent)")
    print(f"{'='*78}")
    print(f"{'subj':>4} | {'within_w':>8} {'within_t':>8} | {'loso_w':>7} {'loso_t':>7} | "
          f"{'gap_t':>6} | {'outlier':>7} | {'sil':>6}")
    print("-" * 78)

    rows = []
    for i, su in enumerate(subjects):
        m = s == su
        fn_s, y_s, tr_s = fn[m], y[m], tr[m]

        win_w, win_t = within_subject(fn_s, y_s, tr_s)

        # LOSO linear probe: train on everyone else, test on this subject.
        clf = _probe().fit(fn[~m], y[~m])
        proba = clf.predict_proba(fn_s)
        loso_w = 100.0 * (proba.argmax(1) == y_s).mean()
        loso_t = _trial_vote_acc(proba, y_s, tr_s)

        # Class separability within subject (subsample for speed).
        idx = np.random.RandomState(0).permutation(len(fn_s))[:2000]
        try:
            sil = silhouette_score(fn_s[idx], y_s[idx])
        except Exception:
            sil = float("nan")

        gap_t = win_t - loso_t
        rows.append((su, win_w, win_t, loso_w, loso_t, gap_t, d_z[i], sil))
        print(f"{su:>4} | {win_w:8.1f} {win_t:8.1f} | {loso_w:7.1f} {loso_t:7.1f} | "
              f"{gap_t:6.1f} | {d_z[i]:+7.2f} | {sil:6.3f}", flush=True)

    arr = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
    print("-" * 78)
    print(f"{'mean':>4} | {arr[:,0].mean():8.1f} {arr[:,1].mean():8.1f} | "
          f"{arr[:,2].mean():7.1f} {arr[:,3].mean():7.1f} |")

    # Flag the worst LOSO subjects and interpret.
    rows_sorted = sorted(rows, key=lambda r: r[4])
    print(f"\nWorst LOSO-trial subjects: "
          f"{[(int(r[0]), round(r[4],1)) for r in rows_sorted[:3]]}")
    print("\nInterpretation key:")
    print("  high within + low loso  -> distribution SHIFT (transfer-fixable: DG/GroupDRO)")
    print("  low within (+/- loso)   -> DATA QUALITY (weak emotion signal in this subject)")
    print("  high |outlier|          -> this subject is a population outlier (style/sensor)")


if __name__ == "__main__":
    main()
