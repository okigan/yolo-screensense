"""
Theme definitions for synthetic GUI generation.

Each theme defines a color palette, typography, border radius, and shadow
style. Themes are combinations of:
  - Background: light / dark
  - Visual style: flat / glassmorphism
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Theme:
    name: str
    bg_color: str
    text_color: str
    surface_color: str
    surface_border: str
    primary_color: str
    primary_hover: str
    secondary_color: str
    accent_color: str
    danger_color: str
    warning_color: str
    success_color: str
    border_radius: str
    shadow: str
    font_family: str
    font_size_base: int = 14
    spacing: int = 12
    is_dark: bool = False
    is_glass: bool = False
    # Additional CSS for glassmorphism
    glass_bg: str = ""
    glass_border: str = ""
    glass_shadow: str = ""
    # Input-specific styles
    input_bg: str = ""
    input_border: str = ""
    input_text: str = ""
    input_placeholder: str = ""


# ── Light Flat ─────────────────────────────────────────────────────────────
THEME_LIGHT_FLAT = Theme(
    name="light-flat",
    bg_color="#f5f5f5",
    text_color="#1a1a1a",
    surface_color="#ffffff",
    surface_border="#e0e0e0",
    primary_color="#4f46e5",
    primary_hover="#4338ca",
    secondary_color="#6b7280",
    accent_color="#06b6d4",
    danger_color="#ef4444",
    warning_color="#f59e0b",
    success_color="#10b981",
    border_radius="8px",
    shadow="0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.06)",
    font_family="'Inter', 'Segoe UI', system-ui, sans-serif",
    spacing=12,
)

# ── Dark Flat ──────────────────────────────────────────────────────────────
# surface_color MUST contrast enough with bg_color so containers are visible.
# Using a more saturated blue-tint so the difference from bg is perceptible.
THEME_DARK_FLAT = Theme(
    name="dark-flat",
    bg_color="#1a1a2e",
    text_color="#e0e0e0",
    surface_color="#2a2a50",          # solid — noticeably lighter + blue-tint
    surface_border="#4a4a70",
    primary_color="#818cf8",
    primary_hover="#a5b4fc",
    secondary_color="#9ca3af",
    accent_color="#22d3ee",
    danger_color="#f87171",
    warning_color="#fbbf24",
    success_color="#34d399",
    border_radius="6px",
    shadow="0 2px 4px rgba(0,0,0,0.4)",
    font_family="'Inter', 'Segoe UI', system-ui, sans-serif",
    spacing=12,
    # Input fields need a solid background distinct from the page bg
    input_bg="#2e2e52",
    input_border="#5a5a80",
    input_text="#e0e0e0",
    input_placeholder="#6b7280",
)

# ── Light Glass ────────────────────────────────────────────────────────────
THEME_LIGHT_GLASS = Theme(
    name="light-glass",
    bg_color="#e8ecf1",
    text_color="#1e293b",
    surface_color="rgba(255,255,255,0.65)",
    surface_border="rgba(255,255,255,0.3)",
    primary_color="#6366f1",
    primary_hover="#818cf8",
    secondary_color="#64748b",
    accent_color="#0ea5e9",
    danger_color="#ef4444",
    warning_color="#f59e0b",
    success_color="#10b981",
    border_radius="16px",
    shadow="0 8px 32px rgba(0,0,0,0.08)",
    font_family="'SF Pro Display', 'Inter', system-ui, sans-serif",
    spacing=14,
    is_glass=True,
    glass_bg="rgba(255,255,255,0.55)",
    glass_border="rgba(255,255,255,0.25)",
    glass_shadow="0 8px 32px rgba(31, 38, 135, 0.15)",
    input_bg="rgba(255,255,255,0.5)",
    input_border="rgba(255,255,255,0.3)",
    input_text="#1e293b",
    input_placeholder="#94a3b8",
)

# ── Dark Glass ─────────────────────────────────────────────────────────────
# NOTE: surface_color is an override applied by layouts that use is_glass.
# The hex fallback below is used when a layout references theme.surface_color
# directly (e.g., as a solid fill). We keep it bright enough that even a
# solid fill stays visible on the dark background.
THEME_DARK_GLASS = Theme(
    name="dark-glass",
    bg_color="#0f0f23",
    text_color="#e2e8f0",
    surface_color="#1e1e3a",          # solid fallback — must contrast with bg
    surface_border="rgba(100,100,200,0.25)",
    primary_color="#a78bfa",
    primary_hover="#c4b5fd",
    secondary_color="#94a3b8",
    accent_color="#38bdf8",
    danger_color="#f87171",
    warning_color="#fbbf24",
    success_color="#4ade80",
    border_radius="20px",
    shadow="0 8px 32px rgba(0,0,0,0.3)",
    font_family="'SF Pro Display', 'Inter', system-ui, sans-serif",
    spacing=14,
    is_glass=True,
    is_dark=True,
    glass_bg="rgba(30,30,60,0.75)",   # more opaque for visibility
    glass_border="rgba(100,100,200,0.2)",
    glass_shadow="0 8px 32px rgba(0, 0, 0, 0.3)",
    input_bg="rgba(30,30,60,0.6)",
    input_border="rgba(100,100,200,0.2)",
    input_text="#e2e8f0",
    input_placeholder="#64748b",
)


THEMES: Dict[str, Theme] = {
    "light_flat": THEME_LIGHT_FLAT,
    "dark_flat": THEME_DARK_FLAT,
    "light_glass": THEME_LIGHT_GLASS,
    "dark_glass": THEME_DARK_GLASS,
}


# ── macOS-like Themes ──────────────────────────────────────────────────────
THEME_MACOS_LIGHT = Theme(
    name="macos-light",
    bg_color="#ececec",
    text_color="#1d1d1f",
    surface_color="#ffffff",
    surface_border="#d2d2d7",
    primary_color="#007aff",
    primary_hover="#0056b3",
    secondary_color="#86868b",
    accent_color="#5856d6",
    danger_color="#ff3b30",
    warning_color="#ff9500",
    success_color="#34c759",
    border_radius="10px",
    shadow="0 2px 8px rgba(0,0,0,0.12)",
    font_family="'-apple-system', 'SF Pro Text', 'Helvetica Neue', sans-serif",
    font_size_base=13,
    spacing=10,
    input_bg="#ffffff",
    input_border="#c7c7cc",
    input_text="#1d1d1f",
    input_placeholder="#8e8e93",
)

THEME_MACOS_DARK = Theme(
    name="macos-dark",
    bg_color="#1e1e1e",
    text_color="#f5f5f7",
    surface_color="#2c2c2e",
    surface_border="#38383a",
    primary_color="#0a84ff",
    primary_hover="#409cff",
    secondary_color="#98989d",
    accent_color="#5e5ce6",
    danger_color="#ff453a",
    warning_color="#ff9f0a",
    success_color="#30d158",
    border_radius="10px",
    shadow="0 2px 8px rgba(0,0,0,0.4)",
    font_family="'-apple-system', 'SF Pro Text', 'Helvetica Neue', sans-serif",
    font_size_base=13,
    spacing=10,
    is_dark=True,
    input_bg="#1c1c1e",
    input_border="#38383a",
    input_text="#f5f5f7",
    input_placeholder="#636366",
)

THEME_MACOS_LIGHT_VIBRANT = Theme(
    name="macos-light-vibrant",
    bg_color="#f0f0f5",
    text_color="#1d1d1f",
    surface_color="rgba(255,255,255,0.72)",
    surface_border="rgba(0,0,0,0.06)",
    primary_color="#007aff",
    primary_hover="#0056b3",
    secondary_color="#86868b",
    accent_color="#5856d6",
    danger_color="#ff3b30",
    warning_color="#ff9500",
    success_color="#34c759",
    border_radius="10px",
    shadow="0 0 0 0.5px rgba(0,0,0,0.08), 0 2px 8px rgba(0,0,0,0.08)",
    font_family="'-apple-system', 'SF Pro Text', 'Helvetica Neue', sans-serif",
    font_size_base=13,
    spacing=10,
    is_glass=True,
    glass_bg="rgba(255,255,255,0.72)",
    glass_border="rgba(0,0,0,0.06)",
    glass_shadow="0 0 0 0.5px rgba(0,0,0,0.08)",
    input_bg="rgba(255,255,255,0.6)",
    input_border="rgba(0,0,0,0.1)",
    input_text="#1d1d1f",
    input_placeholder="#8e8e93",
)

THEME_MACOS_DARK_VIBRANT = Theme(
    name="macos-dark-vibrant",
    bg_color="#1e1e1e",
    text_color="#f5f5f7",
    surface_color="rgba(44,44,46,0.8)",
    surface_border="rgba(255,255,255,0.08)",
    primary_color="#0a84ff",
    primary_hover="#409cff",
    secondary_color="#98989d",
    accent_color="#5e5ce6",
    danger_color="#ff453a",
    warning_color="#ff9f0a",
    success_color="#30d158",
    border_radius="10px",
    shadow="0 0 0 0.5px rgba(255,255,255,0.06), 0 2px 8px rgba(0,0,0,0.3)",
    font_family="'-apple-system', 'SF Pro Text', 'Helvetica Neue', sans-serif",
    font_size_base=13,
    spacing=10,
    is_dark=True,
    is_glass=True,
    glass_bg="rgba(44,44,46,0.8)",
    glass_border="rgba(255,255,255,0.08)",
    glass_shadow="0 2px 8px rgba(0,0,0,0.3)",
    input_bg="rgba(30,30,32,0.8)",
    input_border="rgba(255,255,255,0.1)",
    input_text="#f5f5f7",
    input_placeholder="#636366",
)

THEMES["macos_light"] = THEME_MACOS_LIGHT
THEMES["macos_dark"] = THEME_MACOS_DARK
THEMES["macos_light_vibrant"] = THEME_MACOS_LIGHT_VIBRANT
THEMES["macos_dark_vibrant"] = THEME_MACOS_DARK_VIBRANT


def get_theme(name: str) -> Theme:
    """Get a theme by name. Returns None if not found."""
    return THEMES.get(name)


def get_all_theme_names() -> List[str]:
    """Get all available theme names."""
    return list(THEMES.keys())
