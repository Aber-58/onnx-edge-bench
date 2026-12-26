#!/usr/bin/env bash
# Runs the built binary on a tiny model and checks the CSV and the error cases.
# Usage: cli_test.sh <onnx-bench> <model.onnx>
set -euo pipefail
bench=$1
model=$2
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$dir"

"$bench" --model "$model" --iterations 5 --warmup 1 --batch-size 3 --csv out.csv \
  --verify-provider 2>log.txt

[[ $(wc -l <out.csv) -eq 2 ]] || { echo "expected a header and one row"; exit 1; }
grep -q 'CPUExecutionProvider=' out.csv || { echo "provider report is missing"; exit 1; }
[[ $(tail -n 1 out.csv | cut -d, -f6) == 3 ]] || { echo "wrong batch size"; exit 1; }

# This build has no NNAPI, so asking for it must fail instead of falling back to the CPU.
if "$bench" --model "$model" --provider nnapi --csv out.csv 2>/dev/null; then
  echo "nnapi on a desktop build should fail"; exit 1
fi
if "$bench" --model missing.onnx --csv out.csv 2>/dev/null; then
  echo "a missing model should fail"; exit 1
fi
[[ $(wc -l <out.csv) -eq 2 ]] || { echo "failed runs must not write a row"; exit 1; }
