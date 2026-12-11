from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "src/modules/annotation_studio/plugins/border_detection_plugin.py"


def _widget_methods():
    tree = ast.parse(PLUGIN.read_text(encoding="utf-8"))
    widget = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BorderDetectionSettingsWidget"
    )
    return {
        node.name: node
        for node in widget.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _calls(method):
    return {
        node.func.attr if isinstance(node.func, ast.Attribute)
        else node.func.id if isinstance(node.func, ast.Name)
        else None
        for node in ast.walk(method) if isinstance(node, ast.Call)
    }


def test_dense_edit_controls_are_separate_and_opt_in():
    methods = _widget_methods()
    assert "create_dense_contour_section" in methods
    assert "set_dense_edit_mode" in methods
    source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["create_dense_contour_section"])
    assert "Off — Original Quad" in source
    assert "Insert Vertex" in source
    assert "Move Vertex" in source
    assert "Remove Vertex" in source


def test_dense_paths_initialize_from_quads_without_replacing_them():
    methods = _widget_methods()
    assert "initialize_dense_paths" in methods
    calls = _calls(methods["initialize_dense_paths"])
    assert "from_quad" in calls
    assert "BorderAnnotation" not in calls


def test_canvas_click_and_drag_use_independent_dense_path_operations():
    methods = _widget_methods()
    click_source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["on_canvas_click"])
    drag_source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["handle_drag"])
    assert "path.insert_vertex" in click_source
    assert "path.remove_vertex" in click_source
    assert "path.nearest_vertex" in click_source
    assert "path.move_vertex" in drag_source
    assert "dragging_dense_vertex" in drag_source


def test_dense_sidecar_is_hash_bound_immutable_and_never_training_ready():
    methods = _widget_methods()
    save_source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["save_dense_contours"])
    assert "get_review_candidate" in save_source
    assert "validate_dual_contour_record" in save_source
    assert "image_sha256" in save_source
    assert "segmentation_ground_truth" in save_source
    assert "training_ready" in save_source
    assert "NamedTemporaryFile" in save_source
    assert "os.link(temporary_path, output_path)" in save_source
    assert "os.replace" not in save_source
    assert "dual_contour_ground_truth" in save_source


def test_magnifier_uses_dense_path_only_when_dense_mode_is_active():
    methods = _widget_methods()
    source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["draw_magnifier_overlay"])
    assert 'getattr(self, "dense_edit_mode", "off") != "off"' in source
    assert "dense_path.vertices" in source



def _calls_named(method, name):
    return [
        node for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
    ]


def test_switching_dense_modes_forces_plugin_overlay_redraw():
    methods = _widget_methods()
    mode_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["set_dense_edit_mode"]
    )
    mode_calls = _calls_named(methods["set_dense_edit_mode"], "update_visualization")
    assert any(
        any(keyword.arg == "force_redraw" and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True for keyword in call.keywords)
        for call in mode_calls
    )
    redraw_calls = _calls_named(methods["update_visualization"], "quick_redraw_with_rotation")
    assert any(
        any(keyword.arg == "force_redraw" and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "force_redraw" for keyword in call.keywords)
        for call in redraw_calls
    )
    assert "no contour geometry changed" in mode_source.lower()


def test_dense_insert_projects_click_onto_nearest_edge_and_checks_hit_tolerance():
    methods = _widget_methods()
    click = methods["on_canvas_click"]
    calls = _calls_named(click, "insert_vertex")
    assert len(calls) == 1
    assert any(
        keyword.arg == "max_distance"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value == 1.0
        for keyword in calls[0].keywords
    )
    source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), click)
    assert "segment, distance, projection = path.nearest_segment(point)" in source
    assert "if distance > 18.0" in source
    assert "path.insert_vertex(segment, projection" in source


def test_dense_edit_overlay_draws_high_contrast_handles_for_selected_path():
    methods = _widget_methods()
    overlay = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["draw_overlay"]
    )
    handles = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["draw_dense_vertex_handles"]
    )
    assert "dense_active" in overlay
    assert "is_selected and dense_active" in overlay
    assert "draw_dense_vertex_handles" in overlay
    assert "radius = 10 if is_corner else 7" in handles
    assert "dark halo" in handles.lower()
