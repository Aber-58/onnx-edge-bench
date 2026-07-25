#!/usr/bin/env bash
# Cross-compiles onnx-bench for Android arm64-v8a using the NDK's CMake
# toolchain file. Tested against NDK r27c LTS
# (https://developer.android.com/ndk/downloads).
#
# Usage:
#   ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
#
# Output (build-android/): `onnx-bench` binary + `libonnxruntime.so`,
# ready to `adb push` together -- see README.md for the full adb workflow.
set -euo pipefail

: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to your NDK r27+ install (e.g. ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build-android"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_TOOLCHAIN_FILE="${SCRIPT_DIR}/cmake/android-arm64.toolchain.cmake" \
  -DANDROID_NDK_HOME="${ANDROID_NDK_HOME}" \
  -DCMAKE_BUILD_TYPE=Release \
  "$@"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "Binary:  ${BUILD_DIR}/onnx-bench"
echo "Runtime: ${BUILD_DIR}/libonnxruntime.so ${BUILD_DIR}/libc++_shared.so"
echo "adb push all three to the device -- see README.md for the full workflow."
