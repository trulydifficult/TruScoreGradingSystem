"""Read-only AMD GPU telemetry. Missing sensors remain unavailable, never zero."""
from pathlib import Path
import re
import time


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def _number(path, scale=1):
    try:
        return int(_read(path)) / scale
    except (TypeError, ValueError):
        return None


def discover_amd_devices(root=Path("/sys/class/drm")):
    devices = {}
    for card in sorted(Path(root).glob("card*")):
        if not re.fullmatch(r"card[0-9]+", card.name):
            continue
        device = card / "device"
        if _read(device / "vendor") != "0x1002":
            continue
        if not (device / "mem_info_vram_total").exists():
            continue
        devices[device.resolve().name] = device
    return devices


def read_amd_telemetry(device):
    device = Path(device)
    result = {
        "timestamp": time.time(),
        "pci_address": device.resolve().name,
        "gpu_utilization_pct": _number(device / "gpu_busy_percent"),
        "vram_used_bytes": _number(device / "mem_info_vram_used"),
        "vram_total_bytes": _number(device / "mem_info_vram_total"),
        "gpu_clock_mhz": None,
        "temperatures_c": {},
        "power_w": None,
        "fan_rpm": None,
    }
    for line in (_read(device / "pp_dpm_sclk") or "").splitlines():
        match = re.search(r"([0-9]+)\s*MHz.*\*", line, re.IGNORECASE)
        if match:
            result["gpu_clock_mhz"] = int(match.group(1))
            break
    for hwmon in sorted((device / "hwmon").glob("hwmon*")):
        if _read(hwmon / "name") != "amdgpu":
            continue
        for sensor in sorted(hwmon.glob("temp*_input")):
            label = _read(hwmon / sensor.name.replace("_input", "_label")) or sensor.name
            value = _number(sensor, 1000)
            if value is not None:
                result["temperatures_c"][label] = value
        result["power_w"] = _number(hwmon / "power1_average", 1000000)
        if result["power_w"] is None:
            result["power_w"] = _number(hwmon / "power1_input", 1000000)
        result["fan_rpm"] = _number(hwmon / "fan1_input")
        break
    return result


def sample_single_amd_gpu(root=Path("/sys/class/drm")):
    """Do not guess which GPU is training on multi-AMD-GPU systems."""
    devices = discover_amd_devices(root)
    if len(devices) != 1:
        return {"available": False, "reason": "No unique AMD GPU; explicit PCI selection required"}
    return {"available": True, **read_amd_telemetry(next(iter(devices.values())))}
