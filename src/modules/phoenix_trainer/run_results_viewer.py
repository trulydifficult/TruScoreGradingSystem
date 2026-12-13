"""Independent Phoenix results viewer; no training or accelerator imports."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path


def read_run_reports(run_dir):
    root = Path(run_dir)
    reports = {}
    for name in ("run.json", "test_metrics.json", "training_history.json", "training_config.json"):
        try:
            reports[name] = json.loads((root / name).read_text())
        except (OSError, ValueError) as exc:
            reports[name] = {"unavailable": str(exc)}
    reports["Artifacts"] = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    return reports


def read_hardware_history(run_dir):
    """Read complete valid samples, tolerating an interrupted final write."""
    rows = []
    try:
        with (Path(run_dir) / "hardware_telemetry.jsonl").open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    stamp = datetime.fromisoformat(row["sampled_at"]).timestamp()
                    rows.append((stamp, row))
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                    continue
    except OSError:
        pass
    return sorted(rows, key=lambda item: item[0])


def hardware_series(rows, key):
    if not rows:
        return [], []
    x, y = [], []
    for stamp, row in rows:
        value = row.get(key)
        if key == "vram_percent":
            used, total = row.get("vram_used_bytes"), row.get("vram_total_bytes")
            value = 100 * used / total if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total > 0 else None
        if key.startswith("temperature:"):
            value = (row.get("temperatures_c") or {}).get(key.split(":", 1)[1])
        x.append((stamp - rows[0][0]) / 60)
        y.append(value if isinstance(value, (int, float)) and math.isfinite(value) else float("nan"))
    return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error("Run directory does not exist")
    import dearpygui.dearpygui as dpg
    reports = read_run_reports(args.run_dir)
    dpg.create_context()
    try:
        dpg.create_viewport(title="Phoenix Results — " + args.run_dir.name, width=1100, height=800)
        with dpg.window(tag="results_window"):
            dpg.add_text(str(args.run_dir), wrap=1000)
            with dpg.tab_bar():
                with dpg.tab(label="Performance Summary"):
                    metrics = reports.get("test_metrics.json", {})
                    history = reports.get("training_history.json", {})
                    dpg.add_text("Held-out test performance", color=(90, 205, 220))
                    for key in ("mean_dice", "mean_iou", "outer_dice", "graphic_dice", "outer_iou", "graphic_iou"):
                        value = metrics.get(key)
                        if isinstance(value, (int, float)):
                            dpg.add_text(key.replace("_", " ").title())
                            dpg.add_progress_bar(default_value=max(0, min(1, value)), overlay=f"{value:.2%}", width=-1)
                    dice = history.get("mean_dice", [])
                    if dice:
                        best = max(range(len(dice)), key=lambda i: dice[i])
                        dpg.add_text(f"Best validation Dice: {dice[best]:.2%} at epoch {best + 1}")
                    with dpg.plot(label="Loss history", width=-1, height=220):
                        dpg.add_plot_legend()
                        dpg.add_plot_axis(dpg.mvXAxis, label="Epoch")
                        axis = dpg.add_plot_axis(dpg.mvYAxis, label="Loss")
                        for key in ("train_loss", "val_loss"):
                            values = history.get(key, [])
                            dpg.add_line_series(list(range(1, len(values)+1)), values, label=key, parent=axis)
                    with dpg.plot(label="Validation contour Dice", width=-1, height=-1):
                        dpg.add_plot_legend()
                        dpg.add_plot_axis(dpg.mvXAxis, label="Epoch")
                        axis = dpg.add_plot_axis(dpg.mvYAxis, label="Dice")
                        dpg.set_axis_limits(axis, 0, 1)
                        for key in ("outer_dice", "graphic_dice", "mean_dice"):
                            values = history.get(key, [])
                            dpg.add_line_series(list(range(1, len(values)+1)), values, label=key, parent=axis)
                with dpg.tab(label="Hardware History"):
                    rows = read_hardware_history(args.run_dir)
                    if not rows:
                        dpg.add_text("No hardware telemetry recorded for this run.")
                    else:
                        dpg.add_text(f"{len(rows)} recorded samples")
                        temperatures = sorted({key for _, row in rows for key in (row.get("temperatures_c") or {})})
                        for title, unit, keys in (
                            ("Utilization", "%", [("GPU", "gpu_utilization_pct"), ("VRAM", "vram_percent")]),
                            ("Temperatures", "°C", [(key, "temperature:" + key) for key in temperatures]),
                            ("Board power", "W", [("Power", "power_w")]),
                        ):
                            with dpg.plot(label=title, width=-1, height=210):
                                dpg.add_plot_legend()
                                dpg.add_plot_axis(dpg.mvXAxis, label="Elapsed minutes")
                                axis = dpg.add_plot_axis(dpg.mvYAxis, label=unit)
                                for label, key in keys:
                                    x, y = hardware_series(rows, key)
                                    if any(math.isfinite(value) for value in y):
                                        dpg.add_line_series(x, y, label=label, parent=axis)
                for name, report in reports.items():
                    with dpg.tab(label=name):
                        value = json.dumps(report, indent=2)
                        dpg.add_button(label="Copy report", callback=lambda s, a, u: dpg.set_clipboard_text(u), user_data=value)
                        dpg.add_input_text(default_value=value, readonly=True, multiline=True, width=-1, height=-1)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("results_window", True)
        dpg.start_dearpygui()
    finally:
        dpg.destroy_context()


if __name__ == "__main__":
    main()
