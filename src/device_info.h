#pragma once

#include <string>

namespace onnx_bench {

struct DeviceInfo {
  std::string soc;         // e.g. "Snapdragon 8 Gen 3" / "Qualcomm SM8650" on Android
  std::string os_version;  // e.g. "Android 14 (API 34)" on Android, kernel/uname on Linux
};

// Best-effort device identification for the CSV --device-info column.
// On Android this reads SoC and OS properties directly via the bionic
// property API (no `getprop` subprocess needed). On desktop Linux it falls
// back to /proc/cpuinfo and uname().
DeviceInfo GetDeviceInfo();

}  // namespace onnx_bench
