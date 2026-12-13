from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "src/modules/annotation_studio/plugins/border_detection_plugin.py"
STUDIO = ROOT / "src/modules/annotation_studio/modular_annotation_studio.py"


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



def test_dense_paths_sync_original_quad_edits_only_when_entering_dense_mode():
    methods = _widget_methods()
    mode_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["set_dense_edit_mode"]
    )
    sync_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["_sync_dense_paths_from_quad_edits"]
    )
    init_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["initialize_dense_paths"]
    )
    assert 'previous_mode == "off" and next_mode != "off"' in mode_source
    assert "self._sync_dense_paths_from_quad_edits()" in mode_source
    assert "current_quad == previous_quad" in sync_source
    assert "EditableContourPath.from_quad" in sync_source
    assert "DENSE_PATH_SYNCED_FROM_QUAD" in sync_source
    assert "_dense_path_source_quads" in init_source
    assert "self.dense_paths[class_id]" in sync_source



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
    save_source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["_write_dense_contour_sidecar"])
    wrapper_source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["save_dense_contours"])
    assert "get_review_candidate" in save_source
    assert "auto_create_training_labels(save_dense=False)" in wrapper_source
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



def test_border_diagnostics_logger_writes_only_to_its_own_file():
    tree = ast.parse(PLUGIN.read_text(encoding="utf-8"))
    helper = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_border_diagnostics_logger"
    )
    source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), helper)
    assert "logging.FileHandler" in source
    assert "propagate = False" in source
    assert "border_detection_debug.log" in source
    assert "StreamHandler" not in source


def test_studio_records_border_mouse_dispatch_to_dedicated_logger():
    tree = ast.parse(STUDIO.read_text(encoding="utf-8"))
    studio = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ModularAnnotationStudio"
    )
    methods = {
        node.name: node for node in studio.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    source = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["on_image_mouse_press"]
    )
    assert "diagnostics_logger" in source
    assert "STUDIO_MOUSE_PRESS" in source
    assert "STUDIO_CLICK_DISPATCH_RESULT" in source


def test_plugin_records_dense_mode_overlay_and_insert_decisions():
    methods = _widget_methods()
    mode_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["set_dense_edit_mode"]
    )
    overlay_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["draw_overlay"]
    )
    click_source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["on_canvas_click"]
    )
    assert "DENSE_MODE_CHANGED" in mode_source
    assert "OVERLAY_STATE" in overlay_source
    assert "INSERT_NEAREST_SEGMENT" in click_source
    assert "INSERT_REJECTED" in click_source
    assert "INSERT_SUCCEEDED" in click_source

def test_automatic_yolo_detection_initializes_dense_paths_before_redraw():
    methods = _widget_methods()
    detection = methods["run_detection"]
    calls = [
        node for node in ast.walk(detection)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    ]
    init_calls = [node for node in calls if node.func.attr == "initialize_dense_paths"]
    redraw_calls = [node for node in calls if node.func.attr == "update_visualization"]
    emit_calls = [node for node in calls if node.func.attr == "emit"]
    assert len(init_calls) == 1
    assert redraw_calls and emit_calls
    assert init_calls[0].lineno < min(node.lineno for node in redraw_calls)
    assert init_calls[0].lineno < min(node.lineno for node in emit_calls)
    source = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), detection)
    assert "YOLO_DENSE_PATHS_READY" in source
    assert "print(" not in source
    assert 'logging.getLogger("AnnotationStudio")' not in source
    assert "diagnostics_logger.exception" in source



def test_border_detection_logging_is_file_only_and_never_prints_to_app_cli():
    plugin_tree = ast.parse(PLUGIN.read_text(encoding="utf-8"))
    plugin_classes = {
        node.name: node for node in plugin_tree.body
        if isinstance(node, ast.ClassDef)
    }
    for class_name in ("BorderDetectionSettingsWidget", "BorderDetectionPlugin"):
        init = next(
            node for node in plugin_classes[class_name].body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        init_source = ast.get_source_segment(
            PLUGIN.read_text(encoding="utf-8"), init
        )
        assert "self.logger = self.diagnostics_logger" in init_source

    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
        for node in ast.walk(plugin_tree)
    )

    studio_tree = ast.parse(STUDIO.read_text(encoding="utf-8"))
    studio_class = next(
        node for node in studio_tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "ModularAnnotationStudio"
    )
    studio_methods = {
        node.name: node for node in studio_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    init_source = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), studio_methods["__init__"]
    )
    assert "self._application_logger = logger" in init_source

    for method_name in ("on_plugin_selected", "load_plugin_from_file"):
        source = ast.get_source_segment(
            STUDIO.read_text(encoding="utf-8"), studio_methods[method_name]
        )
        assert "self.logger = self.diagnostics_logger" in source



def _studio_methods():
    tree = ast.parse(STUDIO.read_text(encoding="utf-8"))
    studio = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ModularAnnotationStudio"
    )
    return {
        node.name: node
        for node in studio.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _plugin_methods():
    tree = ast.parse(PLUGIN.read_text(encoding="utf-8"))
    plugin = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BorderDetectionPlugin"
    )
    return {
        node.name: node
        for node in plugin.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_space_export_persists_dense_contours_before_returning_success():
    methods = _widget_methods()
    source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["auto_create_training_labels"]
    )
    assert "self._sync_dense_paths_from_quad_edits()" in source
    assert "if save_dense and self._dense_paths_dirty:" in source
    assert "self._write_dense_contour_sidecar(notify=False)" in source
    assert source.index("os.replace(temp, output)") < source.index("_write_dense_contour_sidecar")


def test_save_dense_contours_exports_without_advancing_the_card():
    methods = _widget_methods()
    source = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["save_dense_contours"]
    )
    assert "auto_create_training_labels(save_dense=False)" in source
    assert "_write_dense_contour_sidecar(notify=True)" in source


def test_saved_quad_and_dense_sidecar_restore_before_auto_yolo_is_queued():
    methods = _plugin_methods()
    on_change = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["on_image_changed"]
    )
    restore = ast.get_source_segment(
        PLUGIN.read_text(encoding="utf-8"), methods["_restore_saved_card_annotations"]
    )
    assert on_change.index("_restore_saved_card_annotations") < on_change.index("QTimer.singleShot")
    assert "load_existing_labels" in restore
    assert "load_dual_contour_record" in restore
    assert "source_image_sha256" in restore
    assert "image_sha256" in restore
    assert "widget.dense_paths = paths" in restore


def test_studio_magnifier_draws_the_active_dense_contour_geometry():
    methods = _studio_methods()
    source = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["draw_borders_on_magnifier"]
    )
    assert 'getattr(widget, "dense_edit_mode", "off") != "off"' in source
    assert 'getattr(widget, "dense_paths", {})' in source
    assert "dense_path.vertices" in source


def test_dense_geometry_edits_mark_the_sidecar_dirty():
    methods = _widget_methods()
    drag = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["handle_drag"])
    click = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["on_canvas_click"])
    sync = ast.get_source_segment(PLUGIN.read_text(encoding="utf-8"), methods["_sync_dense_paths_from_quad_edits"])
    assert "self._dense_paths_dirty = True" in drag
    assert click.count("self._dense_paths_dirty = True") >= 2
    assert "self._dense_paths_dirty = True" in sync



def test_studio_resets_widget_before_plugin_restores_saved_annotations():
    methods = _studio_methods()
    source = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["load_current_image"]
    )
    assert source.index("current_plugin_widget.set_current_image") < source.index("current_plugin.on_image_changed")



def test_studio_resets_widget_before_plugin_restores_saved_annotations():
    methods = _studio_methods()
    source = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["load_current_image"]
    )
    assert source.index("current_plugin_widget.set_current_image") < source.index("current_plugin.on_image_changed")


def test_completed_batch_keeps_final_card_loaded_for_review():
    methods = _studio_methods()
    complete = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["_show_annotation_complete"]
    )
    assert "self._annotation_complete = True" in complete
    assert "self.image_label.clear()" not in complete
    assert "self.current_image = None" not in complete
    assert "self.current_image_path = None" not in complete
    assert "self.update_status(" in complete


def test_completion_disables_repeat_space_but_not_previous_navigation():
    methods = _studio_methods()
    navigation = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["update_navigation_buttons"]
    )
    save = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["save_and_next_image"]
    )
    assert 'has_images = bool(self.image_files)' in navigation
    assert 'not getattr(self, "_annotation_complete", False)' not in navigation
    assert 'getattr(self, "_annotation_complete", False)' in save


def test_returning_to_previous_card_exits_completion_state_after_successful_load():
    methods = _studio_methods()
    previous = ast.get_source_segment(
        STUDIO.read_text(encoding="utf-8"), methods["prev_image_placeholder"]
    )
    assert "if success:" in previous
    assert previous.index("if success:") < previous.index("self._annotation_complete = False")
    reset_position = previous.index("self._annotation_complete = False")
    assert previous.index("self.update_navigation_buttons()", reset_position) > reset_position
