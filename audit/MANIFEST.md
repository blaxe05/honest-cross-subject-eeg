# Audit II reproduction manifest

The table below lists every repository we audited, the exact commit, and the runner that
instruments it. We don't redistribute the third-party code; `fetch_repos.sh` clones each
repo at its commit and copies the runner in.

Each runner adds only a held-out source-validation split (the target is never used for
selection) and per-checkpoint logging of target and source-validation accuracy. Neither
touches the model or the audited objective. All runs use each repository's default
single-session (session 1) protocol over the full 15-fold LOSO.

| Tag | Method     | Repository (GitHub)     | Commit (full SHA)                          | Runner                  | Budget            | Instrumentation |
|-----|------------|-------------------------|--------------------------------------------|-------------------------|-------------------|-----------------|
| O1  | DMMR       | CodeBreathing/DMMR      | `5fd5e6ebf1a14d7afa1c07213a71aa97980b5b8b` | `run_dmmr_audit.py`     | 5+60 ep (reduced) | vectorized sampler; +src-val |
| O2  | PR-PL      | KAZABANA/PR-PL          | `0c455571e558acdf5d103f489d3c3492d27375c6` | `run_prpl_audit.py`     | 1000 ep (full)    | np.float→float; +src-val |
| O3  | MS-MDA     | VoiceBeer/MS-MDA        | `2146117cb30036bc452ca75c99b3e0204bd7d94c` | `run_msmda_audit.py`    | 10,000 it (full)  | +src-val |
| O4  | ASJDA      | Pam098/ASJDA            | `0ddf74ad3d0584e8a78dcd80ca7be488a6fc82de` | `run_asjda_audit.py`    | full              | +20% src-val |
| O5  | S²A²-MSDA  | YYingDL/SSAA-MSDA       | `1d6478e390fef1d26b02ba1722f21fbcc615b187` | `run_ssaamsda_audit.py` | full              | +20% src-val |
| O6  | DDA        | JC-Journal-Club/DDA     | `1f1b2bdbbf9a1156272dfdf67831dc43fffb23d1` | `run_dda_audit.py`      | full              | +20% src-val |
| O7  | EEGMatch   | KAZABANA/EEGMatch       | `61fa1b10bb1a6b9eb15cef726169f07e74ccbde9` | `run_eegmatch_audit.py` | 1000 it (full)    | np.float shim; +src-val |
| O8  | DS-AGC     | Vesan-yws/DS-AGC        | `0c72e74a7a355fab9d9ed26ac38e0f60e5434c7c` | `run_dsagc_audit.py`    | full              | np.float shim; +src-val |
| —   | DDC        | VoiceBeer/MS-MDA        | `2146117cb30036bc452ca75c99b3e0204bd7d94c` | `run_ddc_audit.py`      | 200 ep (full)     | +src-val (CSS-family ancestor) |

Two notes on the table. The commits are the full 40-character SHAs we instrumented; the
paper's Supplement S-A abbreviates them to the first 10 characters. `fetch_repos.sh` checks
out these commits, and you can confirm with `git rev-parse HEAD`. MS-MDA/DDC pin
`2146117cb3…` ("Update README.md"); the upstream repo has since added a later README-only
commit (`a2946c38…`, "Fix typo in README.md") on top of identical code, so a fresh clone's
HEAD may differ while the audited source is unchanged. DMMR (O1) ran at a reduced budget for
tractability; because the oracle bias grows with the number of checkpoints, its measured
inflation is a lower bound, as the paper's Limitations section explains.

## Running it

```bash
cd audit
./fetch_repos.sh          # clones into audit/repos/<METHOD> at the pinned commits
                          # and copies the matching runner into each clone
cd repos/MS-MDA && python run_msmda_audit.py full 15
```

A runner writes `*_audit_results.json` (15-fold oracle / honest-last / honest-src-val).
`run_frac_sweep.sh` repeats the split at 10% and 30% to show the gap doesn't depend on the
held-out fraction.
