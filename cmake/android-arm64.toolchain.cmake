# Thin wrapper around the Android NDK's own CMake toolchain file, pinned to
# arm64-v8a and the settings onnx-bench needs. Tested against NDK r27c LTS
# (https://developer.android.com/ndk/downloads, "r27c" / July 2024 LTS).
# NDK r28/r29 are also expected to work (they postdate r27's ABI).
#
# Usage:
#   cmake -S . -B build-android \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/android-arm64.toolchain.cmake \
#     -DANDROID_NDK_HOME=/path/to/android-ndk-r27c
# (build_android.sh wraps this.)

set(CMAKE_SYSTEM_NAME Android)
set(ANDROID_ABI arm64-v8a)

# NNAPI EP requires Android 8.1 (API 27) minimum. NNAPI_FLAG_USE_NCHW and
# NNAPI_FLAG_CPU_DISABLED additionally require API 29+ at *runtime* on the
# device -- see README for details. API 27 is kept as the compile-time floor
# so the binary still runs (falling back to CPU for those two flags) on
# older-but-still-NNAPI-capable devices.
set(ANDROID_PLATFORM android-27)
set(ANDROID_STL c++_shared)

if(NOT DEFINED ANDROID_NDK_HOME)
  if(DEFINED ENV{ANDROID_NDK_HOME})
    set(ANDROID_NDK_HOME "$ENV{ANDROID_NDK_HOME}")
  else()
    message(FATAL_ERROR
      "onnx-bench: ANDROID_NDK_HOME is not set. Pass -DANDROID_NDK_HOME=... "
      "or export the environment variable before configuring (build_android.sh "
      "does this for you).")
  endif()
endif()

set(_ndk_toolchain "${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake")
if(NOT EXISTS "${_ndk_toolchain}")
  message(FATAL_ERROR
    "onnx-bench: could not find ${_ndk_toolchain} -- ANDROID_NDK_HOME "
    "('${ANDROID_NDK_HOME}') doesn't look like a valid NDK install.")
endif()

include("${_ndk_toolchain}")

# Google Play now requires 16KB-page-size-safe native libraries (devices are
# shipping with 16KB kernel pages). NDK r28+ aligns to 16KB by default; for
# r27 and earlier these linker flags are required explicitly so onnx-bench
# itself is safe regardless of which NDK version built it. This does NOT
# affect the alignment of the prebuilt libonnxruntime.so pulled from the AAR
# -- that depends on which NDK Microsoft built *that* release with.
add_link_options(-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
