# Android NDK toolchain for arm64-v8a, tested with NDK r27c. Used by build_android.sh.

set(CMAKE_SYSTEM_NAME Android)
set(ANDROID_ABI arm64-v8a)

# Minimum for NNAPI. The nchw and cpu-disabled flags need API 29 on the device.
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
    "onnx-bench: could not find ${_ndk_toolchain}, ANDROID_NDK_HOME "
    "('${ANDROID_NDK_HOME}') doesn't look like a valid NDK install.")
endif()

include("${_ndk_toolchain}")

# Newer devices use 16 KB pages. NDK r28 aligns to that by default, r27 does not.
add_link_options(-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
