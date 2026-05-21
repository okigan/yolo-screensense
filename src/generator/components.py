"""
Component definitions for synthetic GUI generation.

Each component defines:
- CSS class name
- Default size (min/max width, height)
- HTML structure
- Theme-aware styling
- Randomization options
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ComponentStyle:
    """Computed style for a rendered component."""
    x: int
    y: int
    width: int
    height: int
    css: Dict[str, str] = field(default_factory=dict)


@dataclass
class ComponentDef:
    """Definition of a GUI component type."""
    class_name: str           # COCO class ID mapping
    label: str                # Display name
    min_w: int               # Minimum rendered width
    max_w: int               # Maximum rendered width
    min_h: int               # Minimum rendered height
    max_h: int               # Maximum rendered height
    min_text: int            # Minimum number of text lines
    max_text: int            # Maximum number of text lines
    has_children: bool = False  # Can contain other components
    is_container: bool = False   # Acts as layout container
    # Component-specific options
    options: List[str] = field(default_factory=list)
    icon_chars: List[str] = field(default_factory=lambda: ["☰", "➜", "⚙", "✕", "✓", "⌧", "▸", "▼", "▲", "⊕", "⊖"])


# ── Component Definitions ──────────────────────────────────────────────────

COMPONENTS: Dict[str, ComponentDef] = {
    # Basic Controls
    "button": ComponentDef(
        class_name="button",
        label="button",
        min_w=80, max_w=180,
        min_h=32, max_h=48,
        min_text=1, max_text=3,
    ),
    "primary_button": ComponentDef(
        class_name="button",  # same COCO class as button, different visual style
        label="button",
        min_w=80, max_w=200,
        min_h=36, max_h=52,
        min_text=1, max_text=3,
    ),
    "icon_button": ComponentDef(
        class_name="icon_button",
        label="icon_button",
        min_w=36, max_w=56,
        min_h=36, max_h=56,
        min_text=0, max_text=0,
    ),
    "text_input": ComponentDef(
        class_name="text_input",
        label="text_input",
        min_w=160, max_w=400,
        min_h=36, max_h=48,
        min_text=0, max_text=0,
    ),
    "password_input": ComponentDef(
        class_name="text_input",
        label="text_input",  # same COCO class
        min_w=160, max_w=360,
        min_h=36, max_h=48,
        min_text=0, max_text=0,
    ),
    "textarea": ComponentDef(
        class_name="textarea",
        label="textarea",
        min_w=160, max_w=400,
        min_h=80, max_h=160,
        min_text=2, max_text=6,
    ),
    "checkbox": ComponentDef(
        class_name="checkbox",
        label="checkbox",
        min_w=24, max_w=28,
        min_h=24, max_h=28,
        min_text=1, max_text=1,
    ),
    "radio_button": ComponentDef(
        class_name="radio_button",
        label="radio_button",
        min_w=24, max_w=28,
        min_h=24, max_h=28,
        min_text=1, max_text=1,
    ),
    "dropdown": ComponentDef(
        class_name="dropdown",
        label="dropdown",
        min_w=160, max_w=360,
        min_h=36, max_h=48,
        min_text=1, max_text=2,
    ),
    "slider": ComponentDef(
        class_name="slider",
        label="slider",
        min_w=120, max_w=400,
        min_h=24, max_h=32,
        min_text=0, max_text=0,
    ),
    "toggle_switch": ComponentDef(
        class_name="toggle_switch",
        label="toggle_switch",
        min_w=52, max_w=68,
        min_h=28, max_h=34,
        min_text=1, max_text=1,
    ),
    "progress_bar": ComponentDef(
        class_name="progress_bar",
        label="progress_bar",
        min_w=120, max_w=500,
        min_h=8, max_h=16,
        min_text=0, max_text=0,
    ),
    # Text Elements
    "label_text": ComponentDef(
        class_name="label_text",
        label="label_text",
        min_w=40, max_w=300,
        min_h=16, max_h=24,
        min_text=1, max_text=1,
    ),
    "heading": ComponentDef(
        class_name="heading",
        label="heading",
        min_w=60, max_w=500,
        min_h=24, max_h=64,
        min_text=1, max_text=2,
    ),
    "link": ComponentDef(
        class_name="link",
        label="link",
        min_w=40, max_w=200,
        min_h=16, max_h=24,
        min_text=1, max_text=1,
    ),
    "image_placeholder": ComponentDef(
        class_name="image_placeholder",
        label="image_placeholder",
        min_w=80, max_w=400,
        min_h=60, max_h=300,
        min_text=0, max_text=0,
    ),
    # Composite Components
    "card": ComponentDef(
        class_name="card",
        label="card",
        min_w=200, max_w=500,
        min_h=120, max_h=400,
        min_text=1, max_text=2,
        has_children=True,
        is_container=True,
    ),
    "dialog": ComponentDef(
        class_name="dialog",
        label="dialog",
        min_w=300, max_w=600,
        min_h=200, max_h=450,
        min_text=1, max_text=3,
        has_children=True,
        is_container=True,
    ),
    "navigation_bar": ComponentDef(
        class_name="navigation_bar",
        label="navigation_bar",
        min_w=400, max_w=800,
        min_h=40, max_h=64,
        min_text=2, max_text=6,
        has_children=True,
        is_container=True,
    ),
}


def get_component(name: str) -> Optional[ComponentDef]:
    """Get a component definition by name."""
    return COMPONENTS.get(name)


def get_all_component_names() -> List[str]:
    """Get all available component names."""
    return list(COMPONENTS.keys())


def get_containers() -> List[str]:
    """Get container components (can have children)."""
    return [n for n, c in COMPONENTS.items() if c.is_container]


def get_basic_components() -> List[str]:
    """Get non-container components."""
    return [n for n, c in COMPONENTS.items() if not c.is_container]


def random_text_for_component(comp: ComponentDef) -> str:
    """Generate random text content for a component."""
    num_lines = random.randint(comp.min_text, comp.max_text)

    button_texts = ["Submit", "Cancel", "Save", "Delete", "Edit", "Search",
                    "Login", "Register", "Next", "Back", "Confirm", "Apply",
                    "Reset", "Upload", "Download", "Share", "More", "OK"]
    input_texts = ["Enter name...", "Search...", "Type here...", "Email...",
                   "Password...", "Phone...", "Address...", "Description..."]
    label_texts = ["Username", "Email", "Password", "Name", "Phone",
                   "Address", "City", "Country", "Zip Code", "Amount"]
    heading_texts = ["Dashboard", "Settings", "Profile", "Account",
                     "Welcome", "Overview", "My Apps", "Analytics", "Reports"]
    link_texts = ["Learn more", "Read article", "View details",
                  "Go to page", "See all", "Click here", "Open link"]

    if comp.class_name == "button" or comp.class_name == "icon_button":
        return random.choice(button_texts)
    elif comp.class_name == "text_input":
        return random.choice(input_texts)
    elif comp.class_name == "dropdown":
        return random.choice(["Select...", "Choose...", "Pick one..."])
    elif comp.class_name == "label_text":
        return random.choice(label_texts)
    elif comp.class_name == "heading":
        return random.choice(heading_texts)
    elif comp.class_name == "link":
        return random.choice(link_texts)
    elif comp.class_name == "textarea":
        lines = []
        for _ in range(num_lines):
            lines.append(f"Sample text line {len(lines)+1} for textarea content.")
        return " ".join(lines)
    else:
        # Fallback: random short text
        words = ["Hello", "World", "Test", "Item", "Data", "Info",
                 "User", "System", "Panel", "Widget", "Control", "Field"]
        count = num_lines if num_lines > 0 else 1
        return " ".join(random.choice(words) for _ in range(random.randint(1, count)))


def random_size(comp: ComponentDef) -> Tuple[int, int]:
    """Generate random width and height for a component."""
    w = random.randint(comp.min_w, comp.max_w)
    h = random.randint(comp.min_h, comp.max_h)
    return w, h


def random_color(base_color: str, lightness_delta: float = 0.15) -> str:
    """Generate a slightly adjusted color from a base color."""
    # Parse hex color
    r = int(base_color[1:3], 16)
    g = int(base_color[3:5], 16)
    b = int(base_color[5:7], 16)

    # Apply lightness delta
    factor = 1.0 + lightness_delta * random.uniform(-1, 1)
    r = max(0, min(255, int(r * factor)))
    g = max(0, min(255, int(g * factor)))
    b = max(0, min(255, int(b * factor)))

    return f"#{r:02x}{g:02x}{b:02x}"
