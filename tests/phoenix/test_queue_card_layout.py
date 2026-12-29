"""Static regression for Phoenix queue dataset-card selection visibility.

The queue list uses a full-window scrolling container; individual cards must
not have their own scrollbar or clip the Select button with theme spacing.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src/modules/phoenix_trainer/phoenix_training_queue_standalone.py"


def test_dataset_card_no_independent_scrollbar_and_includes_select():
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    method = next(
        item for item in ast.walk(tree)
        if isinstance(item, ast.FunctionDef) and item.name == "update_queue_display"
    )
    card_windows = [
        item for item in ast.walk(method)
        if isinstance(item, ast.With)
        and any(
            isinstance(part.context_expr, ast.Call)
            and isinstance(part.context_expr.func, ast.Attribute)
            and part.context_expr.func.attr == "child_window"
            for part in item.items
        )
    ]
    assert len(card_windows) == 1
    card = card_windows[0]
    call = card.items[0].context_expr
    assert any(
        kw.arg == "no_scrollbar" and isinstance(kw.value, ast.Constant)
        and kw.value.value is True for kw in call.keywords
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_button"
        and any(
            kw.arg == "label" and isinstance(kw.value, ast.Constant)
            and kw.value.value == "Select" for kw in node.keywords
        )
        for node in ast.walk(card)
    )


def test_operations_monitor_keeps_horizontal_navigation_enabled():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    method = next(
        item for item in ast.walk(tree)
        if isinstance(item, ast.FunctionDef) and item.name == "create_monitor_panel"
    )
    monitor = next(
        node for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_input_text"
        and any(
            kw.arg == "tag"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "operations_monitor_text"
            for kw in node.keywords
        )
    )
    assert any(
        kw.arg == "no_horizontal_scroll"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for kw in monitor.keywords
    )
