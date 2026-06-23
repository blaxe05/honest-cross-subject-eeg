# Audit II: the leak inside the original code

This part reproduces the oracle-vs-honest selection gap in the original released code of
eight recent methods, plus the DDC ancestor. It backs up the re-implementation results:
if the gap only showed up in our own code, you could blame our re-implementations. It
shows up in the authors' code too.

We don't redistribute that code. `fetch_repos.sh` clones each repository at the commit
we audited and copies the matching runner into the clone.

## What the runners change

A runner in `runners/<METHOD>/` imports the authors' own model and training loop and adds
two things:

1. a source-validation split (a held-out slice of the source subjects' windows; the
   target subject is never used to pick a checkpoint), and
2. per-checkpoint logging of target accuracy (the authors' oracle signal) and
   source-validation accuracy (the honest signal).

Per fold it then reports `oracle` (max target accuracy over checkpoints, the authors'
metric), `honest(last)` (target accuracy at the final checkpoint), and `honest(src-val)`
(target accuracy at the checkpoint chosen on source-validation). The model and the
training objective are left alone.

## How to run

```bash
cd audit
./fetch_repos.sh                 # all of them, or e.g. ./fetch_repos.sh MS-MDA
cd repos/MS-MDA
python run_msmda_audit.py full 15
```

`smoke` or `full` picks a quick check vs the authors' full budget; the integer after it
is the fold count (use 15). An optional fourth argument sets the source-validation
fraction (default 0.2); `run_frac_sweep.sh` runs the 10/20/30% sensitivity check.

`MANIFEST.md` has the repositories, commits, budgets, and the small compatibility shims
each one needed.

## Files

```
runners/<METHOD>/run_*_audit.py   the instrumentation (the only code shipped here)
fetch_repos.sh                    clone, checkout, and drop the runners in
run_frac_sweep.sh                 source-validation fraction sweep
make_eeg_struct.py                shared feature-struct helper used by some runners
MANIFEST.md                       repos, commits, budgets, changes
repos/                            created by fetch_repos.sh (git-ignored)
```
