cmake_minimum_required(VERSION 3.19)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
project(onnx-bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ONNXRUNTIME_VERSION "1.22.0" CACHE STRING "ONNX Runtime version for the desktop Linux build")
set(ONNXRUNTIME_ANDROID_VERSION "1.22.0" CACHE STRING "ONNX Runtime version for the Android AAR")

option(ONNX_BENCH_ENABLE_CUDA "Enable the CUDA execution provider (desktop only)" OFF)

include(FetchContent)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(nlohmann_json)

add_executable(onnx-bench
  src/main.cpp
  src/cli.cpp
  src/session.cpp
  src/stats.cpp
  src/device_info.cpp
)
target_link_libraries(onnx-bench PRIVATE nlohmann_json::nlohmann_json)

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
  if(ONNX_BENCH_ENABLE_CUDA)
    message(WARNING "onnx-bench: ONNX_BENCH_ENABLE_CUDA has no effect on Android; disabling.")
    set(ONNX_BENCH_ENABLE_CUDA OFF)
  endif()

  include(cmake/FetchOnnxRuntimeAndroid.cmake)
  target_compile_definitions(onnx-bench PRIVATE ONNX_BENCH_HAVE_NNAPI)

  # c++_shared has to be pushed to the device together with the binary.
  set(_libcxx_shared "${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so")
  add_custom_command(
    OUTPUT "${CMAKE_BINARY_DIR}/libc++_shared.so"
    COMMAND ${CMAKE_COMMAND} -E copy "${_libcxx_shared}" "${CMAKE_BINARY_DIR}/libc++_shared.so"
    DEPENDS "${_libcxx_shared}"
  )
  add_custom_target(libcxx_shared_copy ALL DEPENDS "${CMAKE_BINARY_DIR}/libc++_shared.so")
  add_dependencies(onnx-bench libcxx_shared_copy)
else()
  include(cmake/FetchOnnxRuntimeDesktop.cmake)
  if(ONNX_BENCH_ENABLE_CUDA)
    target_compile_definitions(onnx-bench PRIVATE ONNX_BENCH_HAVE_CUDA)
  endif()
endif()

target_link_libraries(onnx-bench PRIVATE onnxruntime::onnxruntime)
add_dependencies(onnx-bench onnxruntime_shared_lib_copy)

# Find libonnxruntime.so next to the binary. The rpath properties alone do not reach
# the linker with the NDK toolchain.
set_target_properties(onnx-bench PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)
target_link_options(onnx-bench PRIVATE "-Wl,-rpath,\$ORIGIN")

include(CTest)
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
  add_executable(unit_tests tests/unit_tests.cpp src/cli.cpp src/stats.cpp)
  target_include_directories(unit_tests PRIVATE src)
  add_test(NAME unit_tests COMMAND unit_tests)
  add_test(NAME cli_end_to_end
    COMMAND bash "${CMAKE_SOURCE_DIR}/tests/cli_test.sh"
            "$<TARGET_FILE:onnx-bench>" "${CMAKE_SOURCE_DIR}/tests/tiny.onnx")
endif()
