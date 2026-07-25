# Fetches a prebuilt ONNX Runtime Linux x64 package (CPU or CUDA variant)
# from the official GitHub releases and exposes it as the imported target
# `onnxruntime::onnxruntime`, matching the target name/shape produced by
# FetchOnnxRuntimeAndroid.cmake so src/ code never needs to care which one
# ran.

include(FetchContent)

if(ONNX_BENCH_ENABLE_CUDA)
  set(_onnxruntime_pkg_name "onnxruntime-linux-x64-gpu-${ONNXRUNTIME_VERSION}")
else()
  set(_onnxruntime_pkg_name "onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}")
endif()

set(_onnxruntime_url
    "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${_onnxruntime_pkg_name}.tgz"
)

message(STATUS "onnx-bench: fetching ${_onnxruntime_url}")

FetchContent_Declare(
  onnxruntime_desktop_pkg
  URL "${_onnxruntime_url}"
)
FetchContent_MakeAvailable(onnxruntime_desktop_pkg)

# The tarball's single top-level onnxruntime-linux-x64-<ver>/ directory is
# hoisted away by FetchContent's extraction, so include/ and lib/ land
# directly in the source dir.
set(_onnxruntime_root "${onnxruntime_desktop_pkg_SOURCE_DIR}")

add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${_onnxruntime_root}/lib/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${_onnxruntime_root}/include"
)

# Runtime needs to find libonnxruntime.so next to the binary or via
# LD_LIBRARY_PATH; copy it into the build output directory for convenience.
add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/libonnxruntime.so"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${_onnxruntime_root}/lib/libonnxruntime.so"
          "${CMAKE_BINARY_DIR}/libonnxruntime.so"
  DEPENDS "${_onnxruntime_root}/lib/libonnxruntime.so"
)
add_custom_target(onnxruntime_shared_lib_copy ALL
  DEPENDS "${CMAKE_BINARY_DIR}/libonnxruntime.so"
)
