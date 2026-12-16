#!/usr/bin/env bash
set -euo pipefail
CFG=${1:-configs/default.yaml}
cd "$(dirname "$0")"
python src/prepare_data.py --config "$CFG"
python src/encode.py       --config "$CFG"
python src/bm25.py         --config "$CFG"
python src/run_ann.py      --config "$CFG"
python src/evaluate.py     --config "$CFG"
python src/significance.py --config "$CFG"
python src/error_analysis.py --config "$CFG"
