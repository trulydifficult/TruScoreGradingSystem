"""Only explicitly registered Studio tools are selectable. Never import prototypes."""

# Key = module filename. Delay heavyweight detector imports until selection.
AVAILABLE_PLUGINS = {
    "border_detection_plugin": "Border Detection Plugin",
    "corner_condition_plugin": "Corner Condition • RGB",
    "edge_condition_plugin": "Edge Condition • RGB",
}


def __getattr__(name):
    # Preserve the previous public import without initializing detection on startup.
    if name == "BorderDetectionPlugin":
        from .border_detection_plugin import BorderDetectionPlugin
        return BorderDetectionPlugin
    raise AttributeError(name)
