#!/usr/bin/env bash
# Start a T4 run of the current commit on Kaggle: kaggle/push.sh <run> [test|serve [<kernel>]]
# Each config gets its own kernel, so runs of different configs never mix.
# With test or serve, a separate kernel scores the merged model that <kernel> trained
# on the test split, or serves it and checks its vectors. <kernel> defaults to the
# run's own training kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: kaggle/push.sh <run> [test|serve [<kernel>]]}
mode=${2:-train}
set -a; source .env; set +a

if [[ ! -f configs/$run.yaml ]]; then
  echo "No configs/$run.yaml." >&2; exit 1
fi
if ! git diff --quiet HEAD; then
  echo "Commit your changes first: Kaggle runs the commit, not your files." >&2; exit 1
fi
commit=$(git rev-parse HEAD)
if [[ -z $(git branch -r --contains "$commit") ]]; then
  echo "Push $commit to GitHub first." >&2; exit 1
fi

slug=lyrics-embedding-${run//[_+]/-}
sources=
if [[ $mode == test || $mode == serve ]]; then
  sources="\"$KAGGLE_USERNAME/${3:-$slug}\""
  slug=$slug-$mode
elif [[ $mode != train ]]; then
  echo "The mode must be train, test or serve, not $mode." >&2; exit 1
fi
mkdir -p kaggle/build
sed -e "s|__RUN__|$run|" -e "s|__COMMIT__|$commit|" -e "s|__MODE__|$mode|" \
  -e "s|__REPO_URL__|$(git remote get-url origin)|" \
  -e "s|__ENCODE_BATCH_SIZE__|$KAGGLE_ENCODE_BATCH_SIZE|" \
  kaggle/run_template.py > kaggle/build/run.py
sed -e "s|<user>|$KAGGLE_USERNAME|g" -e "s|<slug>|$slug|g" \
  -e "s|\"kernel_sources\": \[\]|\"kernel_sources\": [$sources]|" \
  kaggle/kernel-metadata.json > kaggle/build/kernel-metadata.json
uv run kaggle kernels push -p kaggle/build
echo "Check it with: uv run kaggle kernels status $KAGGLE_USERNAME/$slug"
