"""
Playwright-based headless renderer for synthetic GUI generation.

Generates HTML from PlacedComponent data, renders it in headless Chrome,
captures a screenshot, and extracts precise bounding boxes via getBoundingClientRect().

Usage:
    from src.generator.playwright_renderer import Renderer

    renderer = Renderer()
    image_path, annotations = renderer.render(placed_components, width, height, theme)
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .layouts import PlacedComponent
from .themes import Theme


@dataclass
class RenderResult:
    """Result of a render operation."""
    image_path: str
    annotations: List[dict]  # {x, y, w, h, class_name, class_id}


class Renderer:
    """Headless browser renderer for synthetic GUIs."""

    def __init__(self, image_size: Tuple[int, int] = (800, 600)):
        self.image_size = image_size
        self._page_count = 0
        self._playwright = None
        self._browser = None
        self._page = None

    def start(self):
        """Start the headless browser (lazy init)."""
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
            ],
        )
        self._page = self._browser.new_page(
            viewport={"width": self.image_size[0], "height": self.image_size[1]}
        )

    def stop(self):
        """Close the browser."""
        if self._page:
            self._page.close()
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def render(
        self,
        components: List[PlacedComponent],
        theme: Theme,
        output_dir: str,
    ) -> RenderResult:
        """
        Render a scene and return the image path and annotations.
        """
        if not self._browser:
            self.start()

        self._page_count += 1

        # Build HTML from components
        html = self._build_html(components, theme)

        # Write to temp file
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            f.write(html.encode("utf-8"))
            html_path = f.name

        try:
            # Navigate to the file and wait for network (images) to finish loading
            self._page.goto(f"file://{html_path}", wait_until="networkidle")

            # Brief extra settle for any CSS transitions
            self._page.wait_for_timeout(100)

            # Capture screenshot
            screenshot_dir = Path(output_dir)
            screenshot_dir.mkdir(parents=True, exist_ok=True)

            img_name = f"scene_{self._page_count:06d}.png"
            image_path = str(screenshot_dir / img_name)

            self._page.screenshot(path=image_path, full_page=False)

            # Extract bounding boxes from DOM
            annotations = self._extract_bboxes(components)

            return RenderResult(
                image_path=image_path,
                annotations=annotations,
            )

        finally:
            os.unlink(html_path)

    def _build_html(self, components: List[PlacedComponent], theme: Theme) -> str:
        """Build HTML string from component placements using real HTML elements."""
        elements = []

        for comp in components:
            elem = self._element_for_component(comp, theme)
            elements.append(elem)

        # Glassmorphism backdrop-filter
        extra_css = ""
        if theme.is_glass:
            extra_css = (
                "body { background: linear-gradient(135deg, "
                + theme.bg_color + ", " + theme.primary_color + "44); }\n"
                ".gui-el { backdrop-filter: blur(12px); "
                "-webkit-backdrop-filter: blur(12px); }"
            )

        # Reset native control look without using `all: unset`, which would
        # also wipe `box-sizing` and lead to inputs overflowing their cards.
        native_override = (
            'input, select, textarea, button { '
            "font-family: " + theme.font_family + "; "
            "appearance: none; -webkit-appearance: none; "
            "border: none; background: none; outline: none; "
            "color: inherit; font-size: inherit; "
            "box-sizing: border-box; margin: 0; }\n"
            'input[type="checkbox"] { '
            "width: 18px; height: 18px; border-radius: 3px; "
            "background: " + theme.surface_color + "; "
            "border: 2px solid " + theme.surface_border + "; cursor: pointer; }\n"
            'input[type="radio"] { '
            "width: 18px; height: 18px; border-radius: 50%; "
            "background: " + theme.surface_color + "; "
            "border: 2px solid " + theme.surface_border + "; cursor: pointer; }\n"
            # Force `<dialog>` to behave like a plain div: kill UA border,
            # padding, margin auto, and position-static reset.
            "dialog { display: block; position: static; margin: 0; "
            "padding: 0; border: none; background: transparent; color: inherit; }"
        )

        html = (
            "<!DOCTYPE html>\n<html>\n<head>\n<style>\n"
            "* { margin: 0; padding: 0; box-sizing: border-box; }\n"
            "html, body { width: " + str(self.image_size[0]) + "px; "
            "height: " + str(self.image_size[1]) + "px; overflow: hidden; "
            "background: " + theme.bg_color + "; "
            "font-family: " + theme.font_family + "; font-size: 14px; }\n"
            + extra_css + "\n"
            + native_override + "\n"
            "</style>\n</head>\n<body>\n"
            + "\n".join(elements) + "\n</body>\n</html>"
        )
        return html

    def _element_for_component(self, comp: PlacedComponent, theme: Theme) -> str:
        """Generate proper HTML element for a component type."""
        styles = self._compute_styles(comp, theme)
        # Layouts/components author CSS keys in Python style (font_size) — convert
        # to CSS form (font-size) so the browser actually applies them.
        style_str = "; ".join(f"{k.replace('_', '-')}: {v}" for k, v in styles.items())
        attrs = f'class="gui-el" data-class="{comp.class_name}" style="{style_str}"'

        class_name = comp.class_name

        # Real HTML elements with proper semantics
        if class_name == "text_input":
            return f'<input type="text" {attrs} placeholder="{comp.text}" readonly>'
        elif class_name == "textarea":
            return f'<textarea {attrs}>{comp.text}</textarea>'
        elif class_name == "dropdown":
            return f'<select {attrs}><option>{comp.text}</option></select>'
        elif class_name == "checkbox":
            return f'<input type="checkbox" {attrs}>'
        elif class_name == "radio_button":
            return f'<input type="radio" {attrs}>'
        elif class_name in ("button",):
            return f'<button {attrs}>{comp.text}</button>'
        elif class_name == "icon_button":
            return f'<button {attrs}></button>'
        elif class_name == "toggle_switch":
            return f'<div {attrs}><div class="knob"></div></div>'
        elif class_name == "slider":
            return f'<div {attrs}><div class="slider-fill"></div><div class="slider-thumb"></div></div>'
        elif class_name == "progress_bar":
            return f'<div {attrs}><div class="progress-fill"></div></div>'
        elif class_name == "navigation_bar":
            return f'<nav {attrs}><span class="nav-title">{comp.text}</span></nav>'
        elif class_name == "dialog":
            # Use a div, not <dialog>, to avoid UA defaults (thick border,
            # display:none-unless-open, position-absolute centering).
            return f'<div {attrs}>{comp.text}</div>'
        elif class_name == "image_placeholder":
            # Use picsum.photos for realistic placeholder images
            img_w = comp.width
            img_h = comp.height
            seed = hash((comp.x, comp.y, img_w, img_h)) % 1000
            img_url = f"https://picsum.photos/seed/{seed}/{img_w}/{img_h}"
            return (f'<div {attrs}>'
                    f'<img src="{img_url}" style="width:100%;height:100%;'
                    f'object-fit:cover;border-radius:inherit;" loading="eager"/>'
                    f'</div>')
        elif class_name == "card":
            return f'<div {attrs}>{comp.text}</div>'
        elif class_name in ("label_text", "heading"):
            tag = "h1" if class_name == "heading" else "span"
            return f'<{tag} {attrs}>{comp.text}</{tag}>'
        elif class_name == "link":
            return f'<a {attrs} href="#">{comp.text}</a>'
        else:
            # Fallback
            return f'<div {attrs}>{comp.text}</div>'

    def _compute_styles(self, comp: PlacedComponent, theme: Theme) -> dict:
        """Compute clean CSS styles for a component."""
        base = {
            "position": "absolute",
            "left": f"{comp.x}px",
            "top": f"{comp.y}px",
            "width": f"{comp.width}px",
            "height": f"{comp.height}px",
        }
        css = comp.css.copy()
        # Override/merge
        base.update(css)

        # Ensure proper font styling for text elements
        class_name = comp.class_name
        if class_name in ("label_text", "heading"):
            base.setdefault("display", "flex")
            base.setdefault("align_items", "center")
            base.setdefault("overflow", "hidden")
        elif class_name == "text_input":
            base.setdefault("border", f"1px solid {theme.surface_border}")
            base.setdefault("border_radius", theme.border_radius)
            base.setdefault("padding", "0 10px")
            base.setdefault("font_size", "14px")
            base.setdefault("color", theme.text_color)
            base.setdefault("background", theme.bg_color)
        elif class_name == "dropdown":
            base.setdefault("border", f"1px solid {theme.surface_border}")
            base.setdefault("border_radius", theme.border_radius)
            base.setdefault("padding", "0 10px")
            base.setdefault("font_size", "14px")
            base.setdefault("color", theme.text_color)
            base.setdefault("background", theme.bg_color)
        elif class_name == "button":
            base.setdefault("border", "none")
            base.setdefault("border_radius", theme.border_radius)
            base.setdefault("cursor", "pointer")
            base.setdefault("font_size", "14px")
        elif class_name == "checkbox":
            base.setdefault("cursor", "pointer")
        elif class_name == "icon_button":
            base.setdefault("border", "none")
            base.setdefault("border_radius", "50%")
            base.setdefault("cursor", "pointer")
            base.setdefault("display", "flex")
            base.setdefault("align_items", "center")
            base.setdefault("justify_content", "center")
        elif class_name == "card":
            base.setdefault("border_radius", theme.border_radius)
            base.setdefault("background", theme.surface_color)
        elif class_name == "navigation_bar":
            base.setdefault("display", "flex")
            base.setdefault("align_items", "center")
            base.setdefault("background", theme.surface_color)
        elif class_name == "dialog":
            base.setdefault("border_radius", "12px")
            base.setdefault("background", theme.surface_color)
            base.setdefault("box_shadow", theme.shadow)

        return base

    def _extract_bboxes(self, components: List[PlacedComponent]) -> List[dict]:
        """
        Extract precise bounding boxes by querying the DOM via Playwright.

        Falls back to the placed positions if DOM measurement fails.
        """
        annotations = []

        # Query all elements
        elements = self._page.query_selector_all(".gui-el")

        # Match DOM elements to placements
        dom_idx = 0
        for comp in components:
            bbox = self._get_bbox_from_dom(elements, dom_idx, comp)
            if bbox:
                annotations.append(bbox)
            dom_idx += 1

        return annotations

    def _get_bbox_from_dom(self, elements, dom_idx: int, comp: PlacedComponent) -> Optional[dict]:
        """Get bounding box from a DOM element, with fallback to placement."""
        if dom_idx >= len(elements):
            # Fallback: use the placed position
            return {
                "x": comp.x,
                "y": comp.y,
                "w": comp.width,
                "h": comp.height,
                "class_name": comp.class_name,
            }

        try:
            # Get the bounding box from the DOM element
            box = self._page.evaluate("""
                (idx) => {
                    const el = document.querySelectorAll('.gui-el')[idx];
                    if (!el) return null;
                    const r = el.getBoundingClientRect();
                    return {
                        x: Math.round(r.left),
                        y: Math.round(r.top),
                        w: Math.round(r.width),
                        h: Math.round(r.height),
                    };
                }
            """, dom_idx)

            if box:
                return {
                    "x": box["x"],
                    "y": box["y"],
                    "w": max(1, box["w"]),
                    "h": max(1, box["h"]),
                    "class_name": comp.class_name,
                }
        except Exception:
            pass

        # Fallback to placement
        return {
            "x": comp.x,
            "y": comp.y,
            "w": comp.width,
            "h": comp.height,
            "class_name": comp.class_name,
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
