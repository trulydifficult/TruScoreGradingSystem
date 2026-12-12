"""Independent Phoenix results viewer; no training or accelerator imports."""
import argparse
import json
from pathlib import Path


def read_run_reports(run_dir):
    root = Path(run_dir)
    reports = {}
    for name in ("run_manifest.json", "test_metrics.json", "training_history.json", "training_config.json"):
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
