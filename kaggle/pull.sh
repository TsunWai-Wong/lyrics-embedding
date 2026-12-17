#!/usr/bin/env bash
# Bring a finished Kaggle run home: kaggle/pull.sh <run> [serve]
# A training run replaces any local outputs/<run>/ and results/<run>/.
# With serve, only results/<run>/serving.json is copied from the run's serve kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: kaggle/pull.sh <run> [serve]}
mode=${2:-train}
set -a; source .env; set +a

slug=lyrics-embedding-${run//[_+]/-}
download=kaggle/build/output/$run
if [[ $mode == serve ]]; then
  slug=$slug-serve
  download=$download-serve
elif [[ $mode != train ]]; then
  echo "The mode must be train or serve, not $mode." >&2; exit 1
fi
rm -rf "$download"
uv run kaggle kernels output "$KAGGLE_USERNAME/$slug" -p "$download"
if [[ ! -d $download/results/$run ]]; then
  echo "The run wrote no results/$run. See the log in $download." >&2; exit 1
fi
if [[ $mode == serve ]]; then
  mkdir -p "$RESULTS_DIR/$run"
  mv "$download/results/$run/serving.json" "$RESULTS_DIR/$run/"
else
  mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR"
  rm -rf "${OUTPUT_DIR:?}/$run" "${RESULTS_DIR:?}/$run"
  mv "$download/outputs/$run" "$OUTPUT_DIR/"
  mv "$download/results/$run" "$RESULTS_DIR/"
fi
echo "Pulled $run. The Kaggle log is in $download."
