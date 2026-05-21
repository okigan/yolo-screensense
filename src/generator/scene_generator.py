"""
Main scene generator — orchestrates layout + theme + component generation.

Pipeline:
  1. Pick a random layout template
  2. Pick a random theme
  3. Generate component placements using the layout template
  4. Apply random styling variations
  5. Render via Playwright
  6. Return (image_path, annotations)

Usage:
    from src.generator.scene_generator import SceneGenerator

    gen = SceneGenerator()
    image_path, annotations = gen.generate()
"""

import random
from pathlib import Path
from typing import List, Optional, Tuple

from .themes import get_all_theme_names, get_theme, Theme
from .layouts import (
    get_weighted_layouts,
    get_layout,
    PlacedComponent,
    generate_layout,
)
from .components import COMPONENTS
from .playwright_renderer import Renderer, RenderResult


# COCO class ID mapping
CLASS_ID_MAP: dict[str, int] = {
    "button": 0,
    "text_input": 1,
    "textarea": 2,
    "checkbox": 3,
    "radio_button": 4,
    "dropdown": 5,
    "slider": 6,
    "toggle_switch": 7,
    "label_text": 8,
    "heading": 9,
    "link": 10,
    "image_placeholder": 11,
    "icon_button": 12,
    "progress_bar": 13,
    "card": 14,
    "dialog": 15,
    "navigation_bar": 16,
}

# Class name to style overrides (randomized per scene)
# Note: "50%" is excluded from generic border-radius because it turns
# rectangles (inputs, cards) into ellipses. Circular components like
# icon_buttons set "50%" explicitly in their own layout/_compute_styles.
STYLE_VARIATIONS = {
    "border_radius_options": ["2px", "4px", "6px", "8px", "12px", "16px", "24px"],
    "font_sizes": [11, 12, 13, 14, 15, 16, 18, 20, 24],
    "padding_options": ["4px 8px", "6px 12px", "8px 16px", "10px 20px", "12px 24px"],
    "shadow_options": [
        "none",
        "0 1px 2px rgba(0,0,0,0.1)",
        "0 2px 4px rgba(0,0,0,0.15)",
        "0 4px 8px rgba(0,0,0,0.2)",
        "0 8px 16px rgba(0,0,0,0.15)",
    ],
    "opacity_options": [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0],
}


class SceneGenerator:
    """Generates synthetic GUI scenes."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (800, 600),
        output_dir: str = "datasets/gui/images/train",
        renderer: Optional[Renderer] = None,
    ):
        self.image_size = image_size
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._renderer = renderer
        self._scene_count = 0

    @property
    def renderer(self) -> Renderer:
        if self._renderer is None:
            self._renderer = Renderer(image_size=self.image_size)
            self._renderer.start()
        return self._renderer

    def generate(
        self,
        theme_name: Optional[str] = None,
        layout_name: Optional[str] = None,
    ) -> Tuple[str, List[dict]]:
        """
        Generate a single scene.

        Args:
            theme_name: Optional specific theme name (random if None)
            layout_name: Optional specific layout name (random if None)

        Returns:
            (image_path, annotations) tuple
        """
        self._scene_count += 1

        # 1. Pick theme
        if theme_name is None:
            theme_name = random.choice(get_all_theme_names())
        theme = get_theme(theme_name)

        # 2. Pick layout
        if layout_name is None:
            layout_name = random.choice(get_weighted_layouts())
        layout = get_layout(layout_name)

        # 3. Generate component placements
        components = generate_layout(layout_name, theme, *self.image_size)

        # 4. Apply random style variations
        self._apply_style_variations(components, theme)

        # 5. Render
        result = self.renderer.render(components, theme, str(self.output_dir))

        # 6. Convert annotations to COCO-compatible format
        annotations = []
        for ann in result.annotations:
            annotations.append({
                "x": ann["x"],
                "y": ann["y"],
                "w": ann["w"],
                "h": ann["h"],
                "class_name": ann["class_name"],
                "class_id": CLASS_ID_MAP.get(ann["class_name"], 0),
            })

        return result.image_path, annotations

    def generate_batch(self, count: int, theme_name: Optional[str] = None) -> List[Tuple[str, List[dict]]]:
        """Generate a batch of scenes."""
        results = []
        for _ in range(count):
            result = self.generate(theme_name=theme_name)
            results.append(result)
        return results

    def _apply_style_variations(self, components: List[PlacedComponent], theme: Theme):
        """Apply random style variations to components.

        Skips components whose intent is preserved by exact CSS (e.g. circular
        icon buttons with `border_radius: 50%`, headings with specific font
        sizes that match their height).
        """
        for comp in components:
            # Random border radius variation — only for pixel-valued radii.
            # Don't override "50%" (turns into ellipse on rectangles when
            # rerolled to px, or breaks circles when applied to icons).
            existing_radius = comp.css.get("border_radius")
            if existing_radius and "px" in str(existing_radius):
                comp.css["border_radius"] = random.choice(STYLE_VARIATIONS["border_radius_options"])

            # Random shadow
            if "box_shadow" in comp.css:
                comp.css["box_shadow"] = random.choice(STYLE_VARIATIONS["shadow_options"])

            # Random padding — keep simple "Npx Mpx" patterns only
            if "padding" in comp.css and len(comp.css["padding"]) < 15:
                comp.css["padding"] = random.choice(STYLE_VARIATIONS["padding_options"])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self._renderer:
            self._renderer.stop()
