# Datasets

The experiments use the public SEED and SEED-IV EEG emotion datasets. They aren't
included here, since the license requires requesting access from the dataset providers.

## Getting the data

Request SEED and SEED-IV from the SJTU BCMI lab: https://bcmi.sjtu.edu.cn/home/seed/

We use the precomputed differential-entropy (DE) features (`ExtractedFeatures/` for SEED,
the smoothed DE features for SEED-IV), key prefix `de_LDS`, 62 channels by 5 bands.

## Where it goes

Put (or symlink) the feature folders here so the loaders find them:

```
data/
├── SEED/
│   └── ExtractedFeatures/      # one .mat per subject-session
└── SEED-IV/
    └── eeg_feature_smooth/     # session 1/2/3 subfolders of .mat files
```

The default paths live in `src/config.py` (`DataConfig.seed_dir`, `DataConfig.seediv_dir`,
`root_dir`). Either keep this layout and point `root_dir` at this folder, or set the
config fields to wherever your copy lives.

## Labels

SEED has three classes (negative / neutral / positive), 15 trials per session. SEED-IV
has four (neutral / sad / fear / happy), 24 trials per session. The exact per-trial label
vectors are in `src/config.py`.

No new recordings were made for this work; everything uses these existing public datasets
under their original terms.
