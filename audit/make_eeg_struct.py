"""Shared converter: canonical SEED de_LDS -> the EEGMatch / DS-AGC struct format.

Both EEGMatch (`implementation_EEGMatch.get_dataset_aug`) and DS-AGC
(`implementation_DS_AGC.get_dataset`) read per-subject .mat files of the form

    dataset_session{N}.feature : (n_windows, 310)  float
    dataset_session{N}.label   : (n_windows, 1)    in {0,1,2}  (= SEED label + 1)

produced by the authors' own MATLAB pipeline (`data_prepare_seed.m` + `feature_wrap.m`).
This script reproduces that pipeline in Python, faithfully:

  * source       = canonical SEED ExtractedFeatures (per subject-session, keys de_LDS1..15),
                   organised by session at external/MS-MDA/ExtractedFeatures/{1,2,3}/.
  * feature_wrap : for each de_LDS clip (62 ch, n win, 5 band), each window is flattened
                   channel-fastest / band-slowest exactly like MATLAB
                   reshape(de_LDS(:,i,:),1,310)  ==>  vec[ch + 62*band].
                   Vectorised as de_LDS.transpose(1,2,0).reshape(n,310) (C-order):
                   axes (win, band, ch) -> flat index band*62+ch == ch+62*band.  (verified)
  * stack order  : clips de_LDS1 .. de_LDS15 in NUMERIC order (not string-sorted).
  * label        : SEED clip label (label.mat) + 1  ->  {0,1,2}, repeated per window.

Output (one directory set, consumed by BOTH runners):
    external/_eeg_struct/feature_for_net_session{N}_LDS_de/sub_{ii}_session_{N}.mat
zero-padded so sorted(os.listdir) order == subject 1..15.

Run (conda EEG):  python external/make_eeg_struct.py
"""
from __future__ import annotations
import os
import sys
import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ROOT = os.path.join(HERE, "MS-MDA", "ExtractedFeatures")          # {1,2,3}/{subj}_{date}.mat
LABEL_PATH = os.path.join(HERE, "DMMR", "seed_data", "label.mat")     # (1,15) in {-1,0,1}
OUT_ROOT = os.path.join(HERE, "_eeg_struct")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass


def subject_files(session_dir):
    """Return the 15 files sorted by the leading integer => subject 1..15 in numeric order."""
    files = [f for f in os.listdir(session_dir) if f.endswith(".mat")]
    return sorted(files, key=lambda f: int(f.split("_")[0]))


def wrap_subject(mat):
    """de_LDS1..15 -> (sum_n, 310) channel-fastest, plus per-clip window counts."""
    feats, counts = [], []
    for clip in range(1, 16):
        d = mat[f"de_LDS{clip}"]                      # (62, n, 5)
        n = d.shape[1]
        f = d.transpose(1, 2, 0).reshape(n, 310)      # (n, 310): vec[ch + 62*band]
        feats.append(f.astype(np.float64))
        counts.append(n)
    return np.vstack(feats), counts


def main():
    label_vec = sio.loadmat(LABEL_PATH)["label"].ravel().astype(int)  # 15 clip labels in {-1,0,1}
    assert len(label_vec) == 15, label_vec
    for session in (1, 2, 3):
        sdir = os.path.join(SRC_ROOT, str(session))
        out_dir = os.path.join(OUT_ROOT, f"feature_for_net_session{session}_LDS_de")
        os.makedirs(out_dir, exist_ok=True)
        files = subject_files(sdir)
        assert len(files) == 15, (session, len(files))
        for subj_idx, fname in enumerate(files, start=1):
            mat = sio.loadmat(os.path.join(sdir, fname))
            feature, counts = wrap_subject(mat)
            label = np.concatenate(
                [np.full(n, label_vec[c] + 1, dtype=np.int64) for c, n in enumerate(counts)]
            ).reshape(-1, 1)
            assert feature.shape[0] == label.shape[0] == sum(counts)
            key = f"dataset_session{session}"
            out_name = f"sub_{subj_idx:02d}_session_{session}.mat"
            sio.savemat(os.path.join(out_dir, out_name),
                        {key: {"feature": feature, "label": label}})
            if subj_idx == 1:
                print(f"[session {session}] {fname} -> {out_name}  feature{feature.shape} "
                      f"label{label.shape} clips={counts} labels(+1)="
                      f"{(label_vec + 1).tolist()}", flush=True)
        print(f"[session {session}] wrote 15 files -> {out_dir}", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
