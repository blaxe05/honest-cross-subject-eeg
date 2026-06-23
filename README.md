# An Honest Benchmark for Cross-Subject EEG Emotion Recognition

Code and reproduction harness for the paper "In Search of Lost Generalization: An
Honest Benchmark for Cross-Subject EEG Emotion Recognition" (under review, IEEE
Transactions on Affective Computing, 2026).

Muhamad Hafiz Abd Latif (Universiti Teknologi PETRONAS) and Nur Syahirah Roslan
(Universiti Tunku Abdul Rahman).

## What this is

Reported cross-subject accuracies on SEED and SEED-IV now reach the mid-90s. We argue
that a large part of that number comes from how the methods are evaluated rather than
from the methods themselves. The specific problem we target is oracle model selection:
reporting the training checkpoint that scores best on the held-out subject's own test
labels, which a deployed system does not have.

If you instead pick the checkpoint on source-validation data (a rule that is computable
at deployment), most of the reported advantage goes away. We find that:

- nine re-implemented DA/DG methods land in a narrow ~69–74% band around a plain MLP on
  differential-entropy (DE) features;
- the same inflation shows up inside eight recent methods' own released code;
- richer inputs (spectral, connectivity, Riemannian) and a learned EEGNet frontend do
  not beat the DE-MLP once selection is honest, so the barrier looks distributional, not
  representational.

The repository contains the evaluation protocol, the re-implementation pipeline, and
the instrumentation we used to audit the original code.

## Layout

```
src/                 core package (data loaders, models, training, evaluation)
experiments/         scripts that produce the tables and figures (see its README)
audit/               instrumentation to reproduce the leak inside authors' own code
data/                where SEED / SEED-IV go (not redistributed; see its README)
requirements.txt, environment.yml, pyproject.toml, LICENSE
```

A word on `src/`: it grew out of an earlier architecture project, so a few modules
(FBCGT-Net and the hypergraph / graph-attention layers) are not used anywhere in this
paper. The models the paper actually uses are `simple_baseline.py` (the DE-MLP),
`causal_mlp.py`, `msmda.py`, `prpl.py`, `rgnn.py`, and `eeg_convnet.py` (EEGNet).

## Install

```bash
git clone <repo-url> honest-cross-subject-eeg
cd honest-cross-subject-eeg

# pip
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# then install a PyTorch build for your CUDA, e.g. (we used cu128):
#   pip install torch --index-url https://download.pytorch.org/whl/cu128

# or conda
conda env create -f environment.yml && conda activate honest-eeg
```

We ran everything on Python 3.11, torch 2.7.1+cu128, CUDA 12.8, a single RTX 3090. The
runners work on CPU too, just slower.

## Data

The experiments use the public SEED and SEED-IV DE features. We don't ship them (they
need an access request to the dataset authors). `data/README.md` says where to drop the
extracted-feature folders.

## Running it

The shortest way to see the effect is the DE-MLP under honest vs oracle selection:

```bash
python experiments/run_sourceval.py
```

Each fold prints `oracle` (best epoch on the target), `honest(last)` (final checkpoint),
and `honest(src-val)` (checkpoint picked on held-out source subjects). The gap between
the first and the last is the inflation we report.

For the rest of the paper:

- Audit I (re-implementations on one pipeline): `experiments/README.md` maps each script
  to the table or figure it feeds.
- Audit II (original released code): `audit/MANIFEST.md` lists the repos and pinned
  commits. To run one:
  ```bash
  cd audit && ./fetch_repos.sh
  cd repos/MS-MDA && python run_msmda_audit.py full 15
  ```

Unless a script says otherwise, every run is full 15-fold LOSO, source-only training,
segment-level accuracy, and one shared recipe (Adam, lr 3e-4, cosine schedule, dropout
0.5, batch 512, 40 epochs, patience 15). Only the selection rule or the representation
changes within a comparison.

## Citation

See `CITATION.cff`. We'll add the BibTeX entry and DOI once the paper is accepted.

## License

MIT (`LICENSE`). The audited third-party code is not included here. It is cloned from
its original sources at the commits in `audit/MANIFEST.md` and stays under each
project's own license.
