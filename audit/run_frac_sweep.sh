#!/usr/bin/env bash
# Source-validation fraction sensitivity sweep for the original-code audit.
# Full budget, 15-fold LOSO, fractions 10% and 30% (20% already in Table III).
# Runs sequentially so the GPU is never oversubscribed. Each run writes its own
# *_audit_results_frac{NN}.json and a per-run log.
set -u
ROOT="C:/Users/hafiz/Desktop/seed_seedIV_eeg_emotionrecognition/external"
PY="python"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

run() {  # name  dir  script  budget_args  frac
  local name="$1" dir="$2" script="$3" budget="$4" frac="$5"
  local pct; pct=$(python -c "print(f'{int(round($frac*100)):02d}')")
  echo "==== [$(stamp)] START $name frac=$frac ===="
  ( cd "$ROOT/$dir" && $PY "$script" full 15 $budget "$frac" ) \
      > "$ROOT/$dir/${name}_frac${pct}.log" 2>&1
  echo "==== [$(stamp)] DONE  $name frac=$frac (exit $?) -> $dir/${name}_frac${pct}.log ===="
}

echo "######## FRACTION SWEEP START $(stamp) ########"
for FRAC in 0.10 0.30; do
  run msmda    "MS-MDA"    run_msmda_audit.py     10000 "$FRAC"
  run asjda    "ASJDA"     run_asjda_audit.py     10000 "$FRAC"
  run ssaamsda "SSAA-MSDA" run_ssaamsda_audit.py  10000 "$FRAC"
  run dda      "DDA/UDDA"  run_dda_audit.py         600 "$FRAC"
done
echo "######## FRACTION SWEEP COMPLETE $(stamp) ########"
