"""Shared Phoenix theme extracted from the operator-preferred trainer UI."""

PHOENIX_COLORS = {
            'background': (20, 20, 25),        # Deep dark background
            'panel_bg': (32, 32, 42),          # Panel background (lighter for contrast)
            'panel_border': (70, 70, 90),      # Visible border
            'header': (40, 40, 50),            # Section headers
            'button': (60, 120, 216),          # Primary button (TruScore blue)
            'button_hover': (80, 140, 230),    # Button hover
            'button_active': (50, 110, 200),   # Button active
            'text': (240, 240, 245),           # Primary text (bright white)
            'text_dim': (180, 180, 190),       # Secondary text (more visible)
            'success': (76, 175, 80),          # Green (success)
            'error': (244, 67, 54),            # Red (error)
            'warning': (255, 152, 0),          # Orange (warning)
            'accent': (100, 200, 255),         # Bright cyan accent (headers)
            'glow': (100, 200, 255),           # Glow effect
            'separator': (90, 90, 100)         # Separator line (more visible)
        }

def apply_phoenix_theme(dpg, colors):
    """Apply premium TruScore glassmorphism theme"""
    with dpg.theme() as global_theme:
        with dpg.theme_component(dpg.mvAll):
            # Window backgrounds - dark theme
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, colors['background'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, colors['panel_bg'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, colors['panel_bg'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border, colors['panel_border'], category=dpg.mvThemeCat_Core)
            
            # Buttons - Premium style
            dpg.add_theme_color(dpg.mvThemeCol_Button, colors['button'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, colors['button_hover'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, colors['button_active'], category=dpg.mvThemeCat_Core)
            
            # Text colors
            dpg.add_theme_color(dpg.mvThemeCol_Text, colors['text'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, colors['text_dim'], category=dpg.mvThemeCat_Core)
            
            # Headers and separators
            dpg.add_theme_color(dpg.mvThemeCol_Header, colors['header'], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (45, 45, 55), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, (55, 55, 65), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Separator, colors['separator'], category=dpg.mvThemeCat_Core)
            
            # Input fields
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (30, 30, 40), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (40, 40, 50), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (50, 50, 60), category=dpg.mvThemeCat_Core)
            
            # Progress bar
            dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram, colors['success'], category=dpg.mvThemeCat_Core)
            
            # Styling - Rounded corners and padding for premium look
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 12, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 10, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 6, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 6, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 8, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 12, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, 1, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1, category=dpg.mvThemeCat_Core)
    
    dpg.bind_theme(global_theme)

