#!/usr/bin/env bash
# Clone each audited repository at the exact commit we instrumented, then copy the
# matching source-validation runner into the clone. Third-party code is NOT
# redistributed in this repository — it is fetched from its original GitHub source.
#
# Usage:  ./fetch_repos.sh           # fetch all
#         ./fetch_repos.sh MS-MDA    # fetch one (by method key)
#
# Requires: git, network access. See MANIFEST.md for budgets and per-method notes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOS="$HERE/repos"
mkdir -p "$REPOS"

# method-key  org/repo  commit-prefix  runner-dir
ENTRIES=(
  "DMMR      CodeBreathing/DMMR    5fd5e6ebf1  DMMR"
  "PR-PL     KAZABANA/PR-PL        0c455571e5  PR-PL"
  "MS-MDA    VoiceBeer/MS-MDA      2146117cb3  MS-MDA"
  "ASJDA     Pam098/ASJDA          0ddf74ad3d  ASJDA"
  "SSAA-MSDA YYingDL/SSAA-MSDA     1d6478e390  SSAA-MSDA"
  "DDA       JC-Journal-Club/DDA   1f1b2bdbbf  DDA"
  "EEGMatch  KAZABANA/EEGMatch     61fa1b10bb  EEGMatch"
  "DS-AGC    Vesan-yws/DS-AGC      0c72e74a7a  DS-AGC"
)

fetch_one() {
  local key="$1" slug="$2" commit="$3" runner_dir="$4"
  local dest="$REPOS/$key"
  echo "==== $key  ($slug @ $commit) ===="
  if [ -d "$dest/.git" ]; then
    echo "  already cloned -> $dest (skipping clone)"
  else
    git clone "https://github.com/$slug.git" "$dest"
  fi
  ( cd "$dest" && git fetch --all --quiet || true && git checkout --quiet "$commit" \
      && echo "  checked out $(git rev-parse HEAD)" )
  # copy our instrumentation runner(s) into the clone
  if [ -d "$HERE/runners/$runner_dir" ]; then
    cp "$HERE/runners/$runner_dir/"*.py "$dest/"
    echo "  copied runner(s): $(ls "$HERE/runners/$runner_dir/")"
  fi
  echo
}

if [ "$#" -ge 1 ]; then
  for e in "${ENTRIES[@]}"; do
    read -r key slug commit rdir <<< "$e"
    [ "$key" = "$1" ] && fetch_one "$key" "$slug" "$commit" "$rdir"
  done
else
  for e in "${ENTRIES[@]}"; do
    read -r key slug commit rdir <<< "$e"
    fetch_one "$key" "$slug" "$commit" "$rdir"
  done
fi
echo "Done. The DDC ancestor runner ships inside the MS-MDA runner dir (same repo)."
