#!/usr/bin/env bash
# Runs the final public-data analysis end to end (see ../README.md).
# Per-subject results are cached in ../results/cache/final_*; delete a cache
# folder to recompute that step.
set -euo pipefail
cd "$(dirname "$0")"
JOBS="${JOBS:-4}"
./run.sh scripts/final_01_dataset_audit.py
./run.sh scripts/final_02_attention_eegmat.py --jobs "$JOBS"
./run.sh scripts/final_02b_pdc_check.py
./run.sh scripts/final_03_movement_eegmmidb.py --jobs "$JOBS"
./run.sh scripts/final_04_brandl_external.py --jobs "$JOBS"
./run.sh scripts/final_04b_brandl_training.py
./run.sh scripts/final_05_demo_stream.py
./run.sh scripts/final_07_sample_size.py
./run.sh scripts/final_08_brandl_erd_riemann.py
./run.sh scripts/final_06_figures.py
./run.sh scripts/final_09_supp_figures.py
echo "done -> ../results/tables/final_numbers.md, ../results/figures/Fig_final_*.png, ../results/demo/"
