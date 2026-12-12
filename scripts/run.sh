#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs results cache
export VECLIB_MAXIMUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=1
source .venv/bin/activate
python scripts/download.py >logs/fetch 2>&1 &
download=$!
bash scripts/get_model.sh >logs/model 2>&1 &
model=$!
python -u scripts/prep.py >logs/prep 2>&1 &
prep=$!
wait "$model"
python -u scripts/features.py >logs/features 2>&1 &
features=$!
python -u scripts/encode.py >logs/encoding 2>&1 &
encoding=$!
wait "$download"
wait "$features"
wait "$prep"
wait "$encoding"
python scripts/audit.py --full
python scripts/figures.py
python scripts/report.py
python scripts/control.py
python scripts/summary.py
python scripts/verify_plots.py
