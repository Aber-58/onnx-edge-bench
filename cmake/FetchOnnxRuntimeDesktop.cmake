# Defines onnxruntime::onnxruntime from the official Linux x64 release.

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

set(_onnxruntime_root "${onnxruntime_desktop_pkg_SOURCE_DIR}")

add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${_onnxruntime_root}/lib/libonnxruntime.so"
  INTERFACE_INCLUDE_DIRECTORIES "${_onnxruntime_root}/include"
)

# The binary looks for the library in its own folder.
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
