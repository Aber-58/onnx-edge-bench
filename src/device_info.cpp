#include "device_info.h"

#ifdef __ANDROID__
#include <sys/system_properties.h>
#else
#include <sys/utsname.h>
#include <fstream>
#include <sstream>
#endif

namespace onnx_bench {

#ifdef __ANDROID__

namespace {

std::string GetProp(const char* name) {
  char value[PROP_VALUE_MAX] = {0};
  int len = __system_property_get(name, value);
  return len > 0 ? std::string(value, len) : std::string();
}

}  // namespace

DeviceInfo GetDeviceInfo() {
  DeviceInfo info;

  // ro.soc.model/ro.soc.manufacturer are only populated on API 31+; older
  // devices only expose the coarser ro.hardware / ro.board.platform.
  std::string soc_manufacturer = GetProp("ro.soc.manufacturer");
  std::string soc_model = GetProp("ro.soc.model");
  if (!soc_manufacturer.empty() || !soc_model.empty()) {
    info.soc = soc_manufacturer;
    if (!info.soc.empty() && !soc_model.empty()) info.soc += " ";
    info.soc += soc_model;
  } else {
    std::string board_platform = GetProp("ro.board.platform");
    std::string hardware = GetProp("ro.hardware");
    info.soc = !board_platform.empty() ? board_platform : hardware;
  }

  std::string release = GetProp("ro.build.version.release");
  std::string sdk = GetProp("ro.build.version.sdk");
  info.os_version = "Android " + release;
  if (!sdk.empty()) info.os_version += " (API " + sdk + ")";

  return info;
}

#else  // !__ANDROID__

DeviceInfo GetDeviceInfo() {
  DeviceInfo info;

  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (line.rfind("model name", 0) == 0) {
      auto colon = line.find(':');
      if (colon != std::string::npos) {
        info.soc = line.substr(colon + 2);
      }
      break;
    }
  }
  if (info.soc.empty()) info.soc = "unknown (non-Android host)";

  struct utsname uts{};
  if (uname(&uts) == 0) {
    std::ostringstream oss;
    oss << uts.sysname << " " << uts.release << " (" << uts.machine << ")";
    info.os_version = oss.str();
  } else {
    info.os_version = "unknown";
  }

  return info;
}

#endif  // __ANDROID__

}  // namespace onnx_bench
