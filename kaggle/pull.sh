#!/usr/bin/env bash
# Bring a finished Kaggle run home into outputs/ and results/: kaggle/pull.sh <run>
# It replaces any local outputs/<run>/ and results/<run>/.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: kaggle/pull.sh <run>}
set -a; source .env; set +a

download=kaggle/build/output/$run
rm -rf "$download"
uv run kaggle kernels output "$KAGGLE_USERNAME/lyrics-embedding-${run//[_+]/-}" -p "$download"
if [[ ! -d $download/results/$run ]]; then
  echo "The run wrote no results/$run. See the log in $download." >&2; exit 1
fi
mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR"
rm -rf "${OUTPUT_DIR:?}/$run" "${RESULTS_DIR:?}/$run"
mv "$download/outputs/$run" "$OUTPUT_DIR/"
mv "$download/results/$run" "$RESULTS_DIR/"
echo "Pulled $run. The Kaggle log is in $download."
