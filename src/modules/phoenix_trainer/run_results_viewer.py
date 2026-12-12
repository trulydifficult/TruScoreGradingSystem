"""Independent Phoenix results viewer; no training or accelerator imports."""
import argparse
import json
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
