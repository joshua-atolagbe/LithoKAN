#!/usr/bin/env bash
# All final experiments (seed 42) followed by the report. Resumable: finished runs are skipped.
# Activate your Python environment first, or point VENV at it: VENV=/path/to/venv scripts/run_all_final.sh
set -u
cd "$(dirname "$0")/.."
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
mkdir -p runs/logs
python scripts/make_final_suites.py
python scripts/prune_stale_runs.py
for s in main ablation_e inputs balancing sensitivity cv5; do
  python -u scripts/run_suite.py configs/suites/$s.json > runs/logs/final_$s.log 2>&1
done
python scripts/report.py > runs/logs/report.log 2>&1
python scripts/plot_ablation.py >> runs/logs/report.log 2>&1
python scripts/plot_blind_figures.py >> runs/logs/report.log 2>&1
python scripts/plot_perclass_cv118.py >> runs/logs/report.log 2>&1
echo ALL_DONE >> runs/logs/report.log
