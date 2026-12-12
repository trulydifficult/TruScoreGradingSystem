from modules.phoenix_trainer.amd_telemetry import sample_single_amd_gpu


def test_amd_sysfs_sample(tmp_path):
    device = tmp_path / "card0" / "device"
    hwmon = device / "hwmon" / "hwmon0"
    hwmon.mkdir(parents=True)
    for name, value in {
        "vendor": "0x1002", "mem_info_vram_total": str(24 * 1024**3),
        "mem_info_vram_used": str(8 * 1024**3), "gpu_busy_percent": "97",
        "pp_dpm_sclk": "0: 500Mhz\n1: 2300Mhz *",
    }.items():
        (device / name).write_text(value)
    for name, value in {
        "name": "amdgpu", "temp1_input": "65000", "temp1_label": "edge",
        "temp2_input": "81000", "temp2_label": "junction",
        "power1_average": "275000000",
    }.items():
        (hwmon / name).write_text(value)
    sample = sample_single_amd_gpu(tmp_path)
    assert sample["available"]
    assert sample["gpu_utilization_pct"] == 97
    assert sample["vram_total_bytes"] == 24 * 1024**3
    assert sample["gpu_clock_mhz"] == 2300
    assert sample["temperatures_c"] == {"edge": 65, "junction": 81}
    assert sample["power_w"] == 275
    assert sample["fan_rpm"] is None


def test_ambiguous_amd_devices(tmp_path):
    assert not sample_single_amd_gpu(tmp_path)["available"]
    for index in range(2):
        device = tmp_path / f"card{index}" / "device"
        device.mkdir(parents=True)
        (device / "vendor").write_text("0x1002")
        (device / "mem_info_vram_total").write_text("1024")
    # Real sysfs device directories resolve to distinct PCI addresses.
    # Use distinct targets here to simulate those symlinks.
    for index in range(2):
        device = tmp_path / f"card{index}" / "device"
        target = tmp_path / f"0000:0{index}:00.0"
        device.rename(target)
        device.symlink_to(target, target_is_directory=True)
    assert not sample_single_amd_gpu(tmp_path)["available"]
