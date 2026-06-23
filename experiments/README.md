# Experiments

Each script here is a standalone entry point. Run them from the repository root, since
they import from `src`:

```bash
python experiments/run_sourceval.py
```

Check a script's docstring for its exact arguments, training budget, and where it writes
output (mostly JSON under `cache/` or `results/`, both git-ignored).

Unless a script deliberately changes the selection rule or the input representation, the
setup is fixed: full 15-fold LOSO, source-only training, segment-level accuracy, Adam at
lr 3e-4 with a cosine schedule, dropout 0.5, batch 512, 40 epochs, patience 15.

## Protocol and Audit I (re-implementations on a common pipeline)

| Script | What it does |
|---|---|
| `run_sourceval.py` | The core comparison: DE-MLP under honest (source-validation, trial and subject) vs oracle selection. This is the headline collapse. |
| `run_ablation.py` | DE-MLP, +IRM, and Causal-MLP under both selectors. Pass `--epochs 40 --patience 15` to match the paper (the argparse defaults are lower). |
| `run_dann.py`, `run_msmda.py`, `run_prpl.py`, `run_shot.py` | The re-implemented DA methods on the shared pipeline. |
| `run_groupdro.py`, `run_vrex.py` | Extra DG baselines (GroupDRO, V-REx). |
| `run_audit.py` | Aggregates the Audit I runs. |
| `run_table2_extra.py` | Extra per-method columns for the Audit I table. |

## Representation sweep

| Script | What it does |
|---|---|
| `run_features.py` | Summary of the input-side sweep (DE vs richer/learned features). |
| `run_psd.py` | PSD and relative-PSD spectral baselines. |
| `run_connectivity.py` | PLV node-strength and Riemannian tangent features, plus DE+PLV and DE+tangent. |
| `run_raw_frontend.py`, `run_raweeg.py` | EEGNet trained end-to-end on the raw waveform. |

## Anatomy of the shift

| Script | What it does |
|---|---|
| `analyze_distribution_shift.py` | A-distance, subject-discrimination accuracy, and MMD across representations. |
| `analyze_shift_anatomy.py` | The cross-subject ladder: unaligned, then marginal alignment, then oracle per-class alignment. |
| `analyze_shift_sources.py` | Attributes the shift to electrode/scale, session drift, per-band residual. |
| `analyze_conditional_controls.py` | Rules out class-prior/label shift and weak calibration. |

## Consistency, statistics, per-subject

| Script | What it does |
|---|---|
| `run_irm_sweep_15fold.py`, `run_irm_sweep_subject.py` | The IRM variance-vs-accuracy trade-off under both selectors. |
| `analyze_stats.py` | Paired tests (Wilcoxon, Cohen's d_z) on the oracle−honest gaps. |
| `per_subject_honest.py`, `analyze_subjects.py` | Per-subject honest accuracy and subject-level breakdowns. |
| `run_srcval_frac_sensitivity.py` | Varies the source-validation fraction (10/20/30%) to show the gap doesn't depend on it. |

## Utilities

`ensemble_seeds.py`, `profile_models.py`, the `sweep_*.py` scripts (baseline, irm_weight,
norm, mlp_push), and the consolidate/export helpers support sweeps and bookkeeping.

`run_recondg.py` and `run_recondg_2stage.py` are leftovers from the earlier architecture
work (they use the `fbcgt_net` / hypergraph models). Nothing in the paper depends on them.
