# Defines onnxruntime::onnxruntime from the official Android package (AAR) on Maven
# Central. It contains the library and the headers. To use a package that was
# downloaded by hand, set ONNXRUNTIME_ANDROID_AAR_DIR (see docs/ANDROID.md).

set(ONNXRUNTIME_ANDROID_AAR_DIR "" CACHE PATH
    "Path to a manually extracted onnxruntime-android AAR (headers/ + jni/)")

if(ONNXRUNTIME_ANDROID_AAR_DIR)
  message(STATUS "onnx-bench: using manually provided ONNX Runtime Android AAR at ${ONNXRUNTIME_ANDROID_AAR_DIR}")
  set(_onnxruntime_android_root "${ONNXRUNTIME_ANDROID_AAR_DIR}")
else()
  include(FetchContent)

  set(_onnxruntime_aar_url
      "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/${ONNXRUNTIME_ANDROID_VERSION}/onnxruntime-android-${ONNXRUNTIME_ANDROID_VERSION}.aar"
  )
  message(STATUS "onnx-bench: fetching ${_onnxruntime_aar_url}")

  FetchContent_Declare(
    onnxruntime_android_aar
    URL "${_onnxruntime_aar_url}"
    DOWNLOAD_NO_EXTRACT TRUE
  )
  FetchContent_MakeAvailable(onnxruntime_android_aar)

  # FetchContent does not recognize .aar as a zip file.
  set(_aar_file "${onnxruntime_android_aar_SOURCE_DIR}/onnxruntime-android-${ONNXRUNTIME_ANDROID_VERSION}.aar")
  set(_onnxruntime_android_root "${CMAKE_BINARY_DIR}/onnxruntime-android-extracted")

  if(NOT EXISTS "${_onnxruntime_android_root}/headers")
    file(MAKE_DIRECTORY "${_onnxruntime_android_root}")
    file(ARCHIVE_EXTRACT INPUT "${_aar_file}" DESTINATION "${_onnxruntime_android_root}")
  endif()
endif()

if(NOT EXISTS "${_onnxruntime_android_root}/headers/onnxruntime_c_api.h")
  message(FATAL_ERROR
    "onnx-bench: expected ONNX Runtime Android headers at "
    "${_onnxruntime_android_root}/headers/onnxruntime_c_api.h but they're "
    "missing. If you set ONNXRUNTIME_ANDROID_AAR_DIR manually, double check "
    "it points at the extracted AAR (it must contain headers/ and jni/ "
    "subdirectories), not the .aar file itself.")
endif()

set(_onnxruntime_android_lib "${_onnxruntime_android_root}/jni/${ANDROID_ABI}/libonnxruntime.so")
if(NOT EXISTS "${_onnxruntime_android_lib}")
  message(FATAL_ERROR
    "onnx-bench: expected ${_onnxruntime_android_lib} but it's missing, "
    "this AAR may not ship a slice for ABI '${ANDROID_ABI}'.")
endif()

add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${_onnxruntime_android_lib}"
  INTERFACE_INCLUDE_DIRECTORIES "${_onnxruntime_android_root}/headers"
)

add_custom_command(
  OUTPUT "${CMAKE_BINARY_DIR}/libonnxruntime.so"
  COMMAND ${CMAKE_COMMAND} -E copy
          "${_onnxruntime_android_lib}"
          "${CMAKE_BINARY_DIR}/libonnxruntime.so"
  DEPENDS "${_onnxruntime_android_lib}"
)
add_custom_target(onnxruntime_shared_lib_copy ALL
  DEPENDS "${CMAKE_BINARY_DIR}/libonnxruntime.so"
)
