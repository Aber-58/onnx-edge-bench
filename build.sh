#!/usr/bin/env bash
# Host (Linux x86_64) build: CPU provider always, CUDA provider optionally.
#
# Usage:
#   ./build.sh                  # CPU only
#   ONNX_BENCH_ENABLE_CUDA=ON ./build.sh   # + CUDA provider
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

CMAKE_ARGS=(-S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release)
if [[ "${ONNX_BENCH_ENABLE_CUDA:-OFF}" == "ON" ]]; then
  CMAKE_ARGS+=(-DONNX_BENCH_ENABLE_CUDA=ON)
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "Binary: ${BUILD_DIR}/onnx-bench"
echo "Run with: ${BUILD_DIR}/onnx-bench --help"
