"""
Layout templates for synthetic GUI generation.

Each layout defines a structural arrangement of components that produces
realistic-looking UI screenshots. Layouts are procedural — they place
components using simple layout rules (grid, flex, column) with randomized
parameters.

Layouts:
  - dashboard: sidebar + navbar + card grid
  - form: single-column form with inputs and submit
  - list: list items with actions
  - grid: masonry-like image/content grid
  - auth: login/register form
  - settings: grouped settings sections
  - empty: minimal single element per image (for class balance)
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .components import (
    COMPONENTS,
    ComponentDef,
    get_basic_components,
    get_containers,
    random_size,
    random_text_for_component,
)
from .themes import Theme


@dataclass
class PlacedComponent:
    """A component placed in a layout with its position."""
    type_name: str
    class_name: str
    x: int
    y: int
    width: int
    height: int
    text: str
    css: Dict[str, str] = field(default_factory=dict)


@dataclass
class LayoutTemplate:
    """A layout template definition."""
    name: str
    description: str
    min_components: int
    max_components: int
    # Probability weight for selection
    weight: float = 1.0

    # Callback to generate placements
    generator: Optional[callable] = None


def _place_dashboard(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a dashboard: navbar + sidebar + stat cards + data area."""
    components = []
    spacing = theme.spacing

    # Navbar
    navbar_h = 48
    navbar = PlacedComponent(
        type_name="navigation_bar",
        class_name="navigation_bar",
        x=0, y=0,
        width=width, height=navbar_h,
        text=random.choice(["Dashboard", "Overview", "Home"]),
        css={"background": theme.surface_color, "color": theme.text_color,
             "padding": f"0 {spacing*2}px", "font_weight": "600",
             "display": "flex", "align_items": "center", "justify_content": "space-between"},
    )
    components.append(navbar)

    # Search bar in navbar
    search = PlacedComponent(
        type_name="text_input",
        class_name="text_input",
        x=width - 240, y=10,
        width=220, height=28,
        text="Search...",
        css={"background": theme.bg_color, "border": f"1px solid {theme.surface_border}",
             "border_radius": "6px", "font_size": "12px", "color": theme.text_color,
             "padding": "0 8px"},
    )
    components.append(search)

    # Sidebar
    sidebar_w = 180
    sidebar_h = height - navbar_h
    sidebar = PlacedComponent(
        type_name="card",
        class_name="card",
        x=0, y=navbar_h,
        width=sidebar_w, height=sidebar_h,
        text="",
        css={"background": theme.surface_color, "border_right": f"1px solid {theme.surface_border}",
             "padding": f"{spacing}px 0"},
    )
    components.append(sidebar)

    # Sidebar navigation links
    nav_items = ["Overview", "Analytics", "Users", "Settings", "Reports", "Help"]
    for i, item in enumerate(nav_items):
        is_active = (i == 0)
        link = PlacedComponent(
            type_name="link",
            class_name="link",
            x=spacing, y=navbar_h + spacing + i * 36,
            width=sidebar_w - spacing * 2, height=28,
            text=item,
            css={"font_size": "13px", "color": theme.primary_color if is_active else theme.text_color,
                 "font_weight": "600" if is_active else "400",
                 "background": theme.primary_color + "18" if is_active else "transparent",
                 "padding": f"0 {spacing}px", "display": "flex", "align_items": "center"},
        )
        components.append(link)

    # Main content area
    content_x = sidebar_w + spacing
    content_y = navbar_h + spacing
    content_w = width - sidebar_w - spacing * 2

    # 3 stat cards in a row
    card_w = (content_w - spacing * 2) // 3
    card_h = 100
    card_row_y = content_y

    stat_titles = ["Users", "Revenue", "Orders"]
    stat_subtitles = ["Total", "Monthly", "Active"]
    for i in range(3):
        card_x = content_x + i * (card_w + spacing)
        # Card is a pure container — no inline text (which would overlap
        # the absolute-positioned children below).
        card = PlacedComponent(
            type_name="card",
            class_name="card",
            x=card_x, y=card_row_y,
            width=card_w, height=card_h,
            text="",
            css={"border": f"1px solid {theme.surface_border}",
                 "border_radius": theme.border_radius, "box_shadow": theme.shadow,
                 "background": theme.surface_color},
        )
        components.append(card)

        # Big value (top of card)
        val = PlacedComponent(
            type_name="heading",
            class_name="heading",
            x=card_x, y=card_row_y + 18,
            width=card_w, height=32,
            text=str(random.randint(100, 9999)),
            css={"font_size": "24px", "font_weight": "bold", "color": theme.text_color,
                 "text_align": "center",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(val)

        # Title (e.g. "Revenue")
        title = PlacedComponent(
            type_name="label_text",
            class_name="label_text",
            x=card_x, y=card_row_y + 52,
            width=card_w, height=18,
            text=stat_titles[i],
            css={"font_size": "13px", "font_weight": "600", "color": theme.text_color,
                 "text_align": "center",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(title)

        # Subtitle (uppercase)
        lbl = PlacedComponent(
            type_name="label_text",
            class_name="label_text",
            x=card_x, y=card_row_y + 72,
            width=card_w, height=16,
            text=stat_subtitles[i],
            css={"font_size": "11px", "color": theme.secondary_color,
                 "text_transform": "uppercase", "text_align": "center",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(lbl)

    # Action area below cards
    action_y = card_row_y + card_h + spacing * 2

    # Action buttons — accumulate x across iterations so variable-width
    # buttons don't overlap.
    btn_labels = ["+ Add Item", "Export", "Refresh"]
    btn_x = content_x
    for i, lbl_text in enumerate(btn_labels):
        btn_w = len(lbl_text) * 8 + 32
        btn = PlacedComponent(
            type_name="button",
            class_name="button",
            x=btn_x, y=action_y,
            width=btn_w, height=36,
            text=lbl_text,
            css={"background": theme.primary_color if i == 0 else "transparent",
                 "color": "#ffffff" if i == 0 else theme.text_color,
                 "border": "none" if i == 0 else f"1px solid {theme.surface_border}",
                 "border_radius": theme.border_radius, "font_size": "13px",
                 "font_weight": "600", "cursor": "pointer",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(btn)
        btn_x += btn_w + 8

    # Progress bar (e.g., storage usage or task completion)
    prog_y = action_y + 44
    prog_label = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=content_x, y=prog_y,
        width=content_w, height=16,
        text="Storage Usage",
        css={"font_size": "12px", "color": theme.secondary_color},
    )
    components.append(prog_label)

    pct = random.randint(30, 85)
    prog_bar = PlacedComponent(
        type_name="progress_bar",
        class_name="progress_bar",
        x=content_x, y=prog_y + 20,
        width=content_w, height=8,
        text="",
        css={"background": theme.surface_border, "border_radius": "4px"},
    )
    components.append(prog_bar)

    # Toggle for notifications
    toggle_y = prog_y + 40
    toggle_lbl = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=content_x, y=toggle_y,
        width=content_w // 2, height=18,
        text="Enable Notifications",
        css={"font_size": "12px", "color": theme.text_color},
    )
    components.append(toggle_lbl)

    toggle = PlacedComponent(
        type_name="toggle_switch",
        class_name="toggle_switch",
        x=content_x + content_w - 60, y=toggle_y + 2,
        width=52, height=28,
        text="",
        css={"background": theme.primary_color, "border_radius": "14px",
             "box_shadow": "inset 0 1px 2px rgba(0,0,0,0.2)"},
    )
    components.append(toggle)

    return components


def _place_form(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a clean login form centered on screen."""
    components = []
    spacing = theme.spacing

    # Center the form card
    form_w = 360
    form_h = 320
    form_x = (width - form_w) // 2
    form_y = (height - form_h) // 2

    # Card container
    card = PlacedComponent(
        type_name="card",
        class_name="card",
        x=form_x, y=form_y,
        width=form_w, height=form_h,
        text="",
        css={"display": "flex", "flex_direction": "column",
             "align_items": "center", "padding": f"{spacing*3}px",
             "border": f"1px solid {theme.surface_border}"},
    )
    components.append(card)

    # Title
    title = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=form_x, y=form_y + spacing,
        width=form_w, height=32,
        text=random.choice(["Sign In", "Login", "Welcome Back"]),
        css={"font_size": "20px", "font_weight": "bold", "color": theme.text_color,
             "text_align": "center"},
    )
    components.append(title)

    # Email label + input
    label_y = form_y + 60
    lbl_email = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=form_x + spacing, y=label_y,
        width=form_w - spacing * 2, height=20,
        text="Email",
        css={"font_size": "13px", "color": theme.secondary_color},
    )
    components.append(lbl_email)

    inp_email = PlacedComponent(
        type_name="text_input",
        class_name="text_input",
        x=form_x + spacing, y=label_y + 24,
        width=form_w - spacing * 2, height=40,
        text="email@example.com",
        css={"font_size": "14px"},
    )
    components.append(inp_email)

    # Password label + input
    pwd_y = label_y + 80
    lbl_pwd = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=form_x + spacing, y=pwd_y,
        width=form_w - spacing * 2, height=20,
        text="Password",
        css={"font_size": "13px", "color": theme.secondary_color},
    )
    components.append(lbl_pwd)

    inp_pwd = PlacedComponent(
        type_name="text_input",
        class_name="text_input",
        x=form_x + spacing, y=pwd_y + 24,
        width=form_w - spacing * 2, height=40,
        text="••••••••",
        css={"font_size": "14px"},
    )
    components.append(inp_pwd)

    # Remember me checkbox + label
    chk_y = pwd_y + 80
    chk = PlacedComponent(
        type_name="checkbox",
        class_name="checkbox",
        x=form_x + spacing + 4, y=chk_y + 4,
        width=18, height=18,
        text="",
    )
    components.append(chk)

    chk_lbl = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=form_x + spacing + 28, y=chk_y,
        width=120, height=20,
        text="Remember me",
        css={"font_size": "13px", "color": theme.secondary_color},
    )
    components.append(chk_lbl)

    # Submit button
    btn_y = chk_y + 50
    btn = PlacedComponent(
        type_name="button",
        class_name="button",
        x=form_x + spacing, y=btn_y,
        width=form_w - spacing * 2, height=44,
        text="Sign In",
        css={"background": theme.primary_color, "color": "#ffffff",
             "font_weight": "600"},
    )
    components.append(btn)

    return components


def _place_list(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a list layout: list items with checkboxes, text, icons, and actions."""
    components = []
    spacing = theme.spacing

    # Container card
    card_x = spacing
    card_w = width - spacing * 2
    card_h = height - spacing * 2
    card = PlacedComponent(
        type_name="card",
        class_name="card",
        x=card_x, y=spacing,
        width=card_w, height=card_h,
        text="",
        css={"background": theme.surface_color, "border_radius": theme.border_radius,
             "box_shadow": theme.shadow, "padding": f"{spacing}px",
             "display": "flex", "flex_direction": "column"},
    )
    components.append(card)

    # List title + select all checkbox
    title = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=card_x + spacing, y=spacing + 8,
        width=card_w - spacing * 3, height=32,
        text=random.choice(["Items", "Tasks", "Messages", "Files", "Contacts"]),
        css={"font_size": "18px", "font_weight": "bold", "color": theme.text_color},
    )
    components.append(title)

    # Select all checkbox
    select_all = PlacedComponent(
        type_name="checkbox",
        class_name="checkbox",
        x=card_x + card_w - spacing * 2, y=spacing + 14,
        width=20, height=20,
        text="",
        css={"border": f"2px solid {theme.surface_border}", "border_radius": "3px"},
    )
    components.append(select_all)

    # List items
    num_items = random.randint(3, 6)
    item_y = spacing * 2 + 32
    item_h = random.randint(44, 64)

    item_names = ["Home", "Work", "Personal", "Shopping", "Urgent",
                  "Review", "Pending", "Completed", "Archive", "New",
                  "Important", "Draft", "Sent", "Inbox"]

    for i in range(num_items):
        item = PlacedComponent(
            type_name="card",  # each list item is a mini-card
            class_name="card",
            x=card_x + spacing * 2, y=item_y + i * (item_h + 4),
            width=card_w - spacing * 4, height=item_h,
            text=item_names[i],
            css={"background": f"{'rgba(79,70,229,0.08)' if i % 2 == 0 else 'transparent'}",
                 "border_radius": theme.border_radius,
                 "border_left": f"3px solid {theme.primary_color}",
                 "padding": f"0 {spacing}px", "display": "flex",
                 "align_items": "center", "gap": "12px"},
        )
        components.append(item)

        # Checkbox for each item
        chk_x = card_x + spacing * 3
        chk = PlacedComponent(
            type_name="checkbox",
            class_name="checkbox",
            x=chk_x, y=item_y + i * (item_h + 4) + (item_h - 20) // 2,
            width=20, height=20,
            text="",
            css={"border": f"2px solid {theme.surface_border}", "border_radius": "3px",
                 "background": theme.surface_color},
        )
        components.append(chk)

        # Text label (offset past checkbox with clear gap)
        txt_x = chk_x + 20 + spacing * 2
        txt = PlacedComponent(
            type_name="label_text",
            class_name="label_text",
            x=txt_x, y=item_y + i * (item_h + 4) + (item_h - 20) // 2,
            width=min(200, card_x + card_w - spacing * 5 - txt_x), height=20,
            text=item_names[i],
            css={"font_size": "14px", "font_weight": "500", "color": theme.text_color},
        )
        components.append(txt)

        # Action button (right side)
        action = PlacedComponent(
            type_name="icon_button",
            class_name="icon_button",
            x=card_x + card_w - spacing * 4, y=item_y + i * (item_h + 4) + (item_h - 32) // 2,
            width=32, height=32,
            text="",
            css={"background": "transparent", "color": theme.secondary_color,
                 "font_size": "16px", "display": "flex",
                 "align_items": "center", "justify_content": "center"},
        )
        components.append(action)

    return components


def _place_grid(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a masonry/grid layout: image cards with filters, actions, and pagination."""
    components = []
    spacing = theme.spacing

    # Reserve a fixed-height pagination band at the bottom of the viewport.
    pagination_band = 36 + spacing  # button height (28) + breathing room + top margin
    header_band = 36 + spacing  # header height + spacing below

    # Filter dropdown (top right) — narrower so it fits and so the
    # neighbouring sort dropdown has a real gap.
    filter_w = 130
    filter_x = width - spacing - filter_w
    sort_w = 100
    sort_gap = 16
    sort_x = filter_x - sort_gap - sort_w

    # Grid header
    header = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=spacing, y=spacing,
        width=sort_x - spacing * 2, height=36,
        text=random.choice(["Gallery", "Portfolio", "Products", "Images", "Collection"]),
        css={"font_size": "20px", "font_weight": "bold", "color": theme.text_color,
             "display": "flex", "align_items": "center"},
    )
    components.append(header)

    filter_dd = PlacedComponent(
        type_name="dropdown",
        class_name="dropdown",
        x=filter_x, y=spacing + 6,
        width=filter_w, height=32,
        text="Filter: All",
        css={"background": theme.surface_color,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": theme.border_radius,
             "color": theme.text_color, "padding": "0 8px", "font_size": "12px"},
    )
    components.append(filter_dd)

    sort_dd = PlacedComponent(
        type_name="dropdown",
        class_name="dropdown",
        x=sort_x, y=spacing + 6,
        width=sort_w, height=32,
        text="Sort by",
        css={"background": theme.surface_color,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": theme.border_radius,
             "color": theme.text_color, "padding": "0 8px", "font_size": "12px"},
    )
    components.append(sort_dd)

    # Grid of cards with image placeholders
    cols = random.randint(2, 4)
    rows = random.randint(2, 3)
    grid_x = spacing
    grid_y = spacing + header_band
    grid_w = width - spacing * 2
    grid_h = height - grid_y - pagination_band - spacing

    card_w = (grid_w - (cols - 1) * spacing) // cols
    card_h = (grid_h - (rows - 1) * spacing) // rows

    for r in range(rows):
        for c in range(cols):
            cx = grid_x + c * (card_w + spacing)
            cy = grid_y + r * (card_h + spacing)

            # Card container
            card = PlacedComponent(
                type_name="card",
                class_name="card",
                x=cx, y=cy,
                width=card_w, height=card_h,
                text="",
                css={"background": theme.surface_color,
                     "border_radius": theme.border_radius,
                     "box_shadow": theme.shadow,
                     "padding": f"{spacing}px",
                     "display": "flex", "flex_direction": "column"},
            )
            components.append(card)

            # Image placeholder (compact — only top portion of card)
            img_w = card_w - spacing * 2
            img_h = max(30, (card_h - spacing * 2) // 3)
            img_x = cx + spacing
            img_y = cy + spacing

            img = PlacedComponent(
                type_name="image_placeholder",
                class_name="image_placeholder",
                x=img_x, y=img_y,
                width=img_w, height=img_h,
                text="",
                css={"background": theme.bg_color,
                     "border_radius": f"{theme.border_radius}",
                     "display": "flex", "align_items": "center",
                     "justify_content": "center",
                     "color": theme.secondary_color, "font_size": "14px"},
            )
            components.append(img)

            # Title label below image
            label_y = img_y + img_h + 4
            label = PlacedComponent(
                type_name="label_text",
                class_name="label_text",
                x=img_x, y=label_y,
                width=img_w, height=16,
                text=random.choice(["Photo 1", "Image", "Item", "Product",
                                    "Design", "Artwork", "Cover", "Preview", "Thumbnail"]),
                css={"font_size": "12px", "color": theme.text_color,
                     "font_weight": "500"},
            )
            components.append(label)

            # Interactive controls below the label — pick 1-2 per card
            ctrl_y = label_y + 20
            available_h = (cy + card_h - spacing) - ctrl_y
            ctrl_pool = ["button", "checkbox", "toggle_switch", "slider", "link", "progress_bar"]
            n_controls = random.randint(1, min(2, max(1, available_h // 28)))
            chosen_controls = random.sample(ctrl_pool, min(n_controls, len(ctrl_pool)))

            for ci, ctrl_type in enumerate(chosen_controls):
                ctrl_cy = ctrl_y + ci * 28
                if ctrl_cy + 24 > cy + card_h - spacing:
                    break
                if ctrl_type == "button":
                    btn = PlacedComponent(
                        type_name="button", class_name="button",
                        x=img_x, y=ctrl_cy,
                        width=min(80, img_w), height=24,
                        text=random.choice(["Buy", "Add", "View", "Open", "Save", "Edit"]),
                        css={"background": theme.primary_color, "color": "#ffffff",
                             "border_radius": "4px", "font_size": "11px",
                             "display": "flex", "align_items": "center",
                             "justify_content": "center"},
                    )
                    components.append(btn)
                elif ctrl_type == "checkbox":
                    cb = PlacedComponent(
                        type_name="checkbox", class_name="checkbox",
                        x=img_x, y=ctrl_cy,
                        width=min(100, img_w), height=20,
                        text=random.choice(["Select", "Favorite", "Compare", "Notify"]),
                        css={"color": theme.text_color, "font_size": "11px"},
                    )
                    components.append(cb)
                elif ctrl_type == "toggle_switch":
                    tog = PlacedComponent(
                        type_name="toggle_switch", class_name="toggle_switch",
                        x=img_x, y=ctrl_cy,
                        width=36, height=20,
                        text="",
                        css={"background": theme.primary_color if random.random() > 0.5
                             else theme.secondary_color,
                             "border_radius": "10px"},
                    )
                    components.append(tog)
                elif ctrl_type == "slider":
                    sl = PlacedComponent(
                        type_name="slider", class_name="slider",
                        x=img_x, y=ctrl_cy,
                        width=min(100, img_w), height=20,
                        text="",
                        css={"accent_color": theme.primary_color},
                    )
                    components.append(sl)
                elif ctrl_type == "link":
                    lnk = PlacedComponent(
                        type_name="link", class_name="link",
                        x=img_x, y=ctrl_cy,
                        width=min(80, img_w), height=18,
                        text=random.choice(["Details", "More info", "Learn more", "View all"]),
                        css={"color": theme.primary_color, "font_size": "11px",
                             "text_decoration": "underline"},
                    )
                    components.append(lnk)
                elif ctrl_type == "progress_bar":
                    pb = PlacedComponent(
                        type_name="progress_bar", class_name="progress_bar",
                        x=img_x, y=ctrl_cy,
                        width=min(100, img_w), height=8,
                        text="",
                        css={"background": theme.surface_color,
                             "border_radius": "4px"},
                    )
                    components.append(pb)

            # Action button (favorite/heart icon) in top-right of card
            action_btn = PlacedComponent(
                type_name="icon_button",
                class_name="icon_button",
                x=cx + card_w - spacing * 2, y=cy + spacing,
                width=24, height=24,
                text="",
                css={"background": "transparent", "color": theme.danger_color,
                     "font_size": "14px", "display": "flex",
                     "align_items": "center", "justify_content": "center"},
            )
            components.append(action_btn)

    # Pagination bar inside the reserved band at the bottom
    page_y = height - pagination_band + (pagination_band - 28) // 2
    page_label = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=spacing, y=page_y,
        width=100, height=20,
        text="Page 1 of 5",
        css={"font_size": "12px", "color": theme.secondary_color},
    )
    components.append(page_label)

    # Page buttons
    for i in range(3):
        page_btn = PlacedComponent(
            type_name="button",
            class_name="button",
            x=spacing + 110 + i * 36, y=page_y,
            width=32, height=28,
            text=str(i + 1),
            css={"background": theme.primary_color if i == 0 else "transparent",
                 "color": "#ffffff" if i == 0 else theme.text_color,
                 "border": "none" if i == 0 else f"1px solid {theme.surface_border}",
                 "border_radius": "4px", "font_size": "12px",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(page_btn)

    # Next button
    next_btn = PlacedComponent(
        type_name="button",
        class_name="button",
        x=spacing + 110 + 3 * 36 + 8, y=page_y,
        width=50, height=28,
        text="Next →",
        css={"background": "transparent", "color": theme.text_color,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": "4px", "font_size": "12px",
             "display": "flex", "align_items": "center", "justify_content": "center"},
    )
    components.append(next_btn)

    return components


def _place_auth(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate an auth page: centered card with email, password, buttons.

    Layout strategy: lay children out vertically with a running cursor,
    then size the dialog to wrap the content. This keeps everything inside
    the card regardless of viewport size.
    """
    components = []
    spacing = theme.spacing
    pad = spacing * 2

    dialog_w = random.randint(320, 420)
    inner_w = dialog_w - pad * 2

    # First, build child components relative to (0, 0) of the dialog's
    # content origin. We'll shift them by (dialog_x, dialog_y) and set
    # dialog_h after measuring.
    children: List[PlacedComponent] = []
    cursor = pad  # local y inside the dialog

    # Logo
    logo_size = 64
    logo_x_local = (dialog_w - logo_size) // 2
    children.append(PlacedComponent(
        type_name="icon_button", class_name="icon_button",
        x=logo_x_local, y=cursor,
        width=logo_size, height=logo_size,
        text="⊕",
        css={"background": theme.primary_color, "color": "#ffffff",
             "border_radius": "50%", "display": "flex", "align_items": "center",
             "justify_content": "center", "font_size": "28px", "font_weight": "bold"},
    ))
    cursor += logo_size + spacing

    # Title
    title_h = 32
    children.append(PlacedComponent(
        type_name="heading", class_name="heading",
        x=pad, y=cursor,
        width=inner_w, height=title_h,
        text=random.choice(["Sign In", "Create Account", "Welcome Back"]),
        css={"font_size": "22px", "font_weight": "bold", "color": theme.text_color,
             "text_align": "center",
             "display": "flex", "align_items": "center", "justify_content": "center"},
    ))
    cursor += title_h + 4

    # Subtitle
    sub_h = 20
    children.append(PlacedComponent(
        type_name="label_text", class_name="label_text",
        x=pad, y=cursor,
        width=inner_w, height=sub_h,
        text=random.choice(["Enter your credentials", "Join us today", "Get started"]),
        css={"font_size": "13px", "color": theme.secondary_color,
             "text_align": "center",
             "display": "flex", "align_items": "center", "justify_content": "center"},
    ))
    cursor += sub_h + spacing + 4

    # Email input
    input_h = 44
    input_bg = theme.input_bg if theme.input_bg else theme.bg_color
    children.append(PlacedComponent(
        type_name="text_input", class_name="text_input",
        x=pad, y=cursor,
        width=inner_w, height=input_h,
        text="Email...",
        css={"background": input_bg,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": theme.border_radius,
             "color": theme.text_color, "padding": "0 14px", "font_size": "14px"},
    ))
    cursor += input_h + spacing

    # Password input
    children.append(PlacedComponent(
        type_name="password_input", class_name="text_input",
        x=pad, y=cursor,
        width=inner_w, height=input_h,
        text="Password...",
        css={"background": input_bg,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": theme.border_radius,
             "color": theme.text_color, "padding": "0 14px", "font_size": "14px"},
    ))
    cursor += input_h + spacing

    # Remember me row (checkbox + label)
    row_h = 24
    chk_size = 18
    children.append(PlacedComponent(
        type_name="checkbox", class_name="checkbox",
        x=pad, y=cursor + (row_h - chk_size) // 2,
        width=chk_size, height=chk_size,
        text="",
        css={"background": theme.surface_color,
             "border": f"2px solid {theme.surface_border}",
             "border_radius": "4px"},
    ))
    children.append(PlacedComponent(
        type_name="label_text", class_name="label_text",
        x=pad + chk_size + 8, y=cursor,
        width=inner_w - chk_size - 8, height=row_h,
        text="Remember me",
        css={"font_size": "13px", "color": theme.secondary_color,
             "display": "flex", "align_items": "center"},
    ))
    cursor += row_h + spacing

    # Sign in button
    btn_h = 48
    children.append(PlacedComponent(
        type_name="primary_button", class_name="button",
        x=pad, y=cursor,
        width=inner_w, height=btn_h,
        text=random.choice(["Sign In", "Continue", "Log In"]),
        css={"background": theme.primary_color, "color": "#ffffff", "border": "none",
             "border_radius": theme.border_radius, "font_size": "16px",
             "font_weight": "600", "cursor": "pointer",
             "display": "flex", "align_items": "center", "justify_content": "center"},
    ))
    cursor += btn_h + spacing

    # Forgot password link
    link_h = 20
    children.append(PlacedComponent(
        type_name="link", class_name="link",
        x=pad, y=cursor,
        width=inner_w, height=link_h,
        text="Forgot password?",
        css={"font_size": "13px", "color": theme.primary_color,
             "text_align": "center", "text_decoration": "underline",
             "display": "flex", "align_items": "center", "justify_content": "center"},
    ))
    cursor += link_h + pad  # bottom inner padding

    dialog_h = cursor
    dialog_x = (width - dialog_w) // 2
    dialog_y = max(spacing, (height - dialog_h) // 2)

    # Dialog container (drawn first so children paint on top)
    components.append(PlacedComponent(
        type_name="dialog", class_name="dialog",
        x=dialog_x, y=dialog_y,
        width=dialog_w, height=dialog_h,
        text="",
        css={"background": theme.surface_color, "border_radius": "20px",
             "box_shadow": theme.shadow},
    ))

    # Shift child positions into viewport coordinates
    for c in children:
        c.x += dialog_x
        c.y += dialog_y
        components.append(c)

    # Sign-up link just below the card (inside viewport)
    signup_y = dialog_y + dialog_h + spacing
    if signup_y + 20 <= height - spacing:
        components.append(PlacedComponent(
            type_name="link", class_name="link",
            x=dialog_x, y=signup_y,
            width=dialog_w, height=20,
            text="Don't have an account? Sign Up",
            css={"font_size": "13px", "color": theme.secondary_color,
                 "text_align": "center",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        ))

    return components


def _place_settings(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a settings page: grouped sections with toggles and inputs."""
    components = []
    spacing = theme.spacing

    # Container card
    card = PlacedComponent(
        type_name="card",
        class_name="card",
        x=spacing, y=spacing,
        width=width - spacing * 2, height=height - spacing * 2,
        text="",
        css={"background": theme.surface_color, "border_radius": theme.border_radius,
             "box_shadow": theme.shadow, "padding": f"{spacing * 2}px",
             "display": "flex", "flex_direction": "column"},
    )
    components.append(card)

    # Title
    title = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=spacing * 3, y=spacing + 8,
        width=width - spacing * 6, height=36,
        text=random.choice(["Settings", "Preferences", "Account Settings", "Configuration"]),
        css={"font_size": "22px", "font_weight": "bold", "color": theme.text_color},
    )
    components.append(title)

    # Setting groups
    group_y = spacing * 2 + 50
    setting_names = [
        ("Toggle", "toggle_switch"),
        ("Input", "text_input"),
        ("Dropdown", "dropdown"),
        ("Slider", "slider"),
        ("Checkbox", "checkbox"),
        ("Progress", "progress_bar"),
        ("Radio", "radio_button"),
    ]

    # Fit-in-viewport: each group costs ~30 + up to 2*50 + 2*spacing ≈ 154 px.
    # With ~520 px of usable vertical space we can fit ~3-4 groups safely.
    available_h = height - group_y - spacing * 2
    per_group_cost = 30 + 2 * 50 + spacing * 2
    max_groups = max(2, available_h // per_group_cost)
    num_groups = random.randint(2, min(7, max_groups))
    for gi in range(num_groups):
        grp_name, grp_type = setting_names[gi % len(setting_names)]

        # Group label
        grp_label = PlacedComponent(
            type_name="heading",
            class_name="heading",
            x=spacing * 3, y=group_y,
            width=width - spacing * 6, height=24,
            text=grp_name,
            css={"font_size": "14px", "font_weight": "600",
                 "color": theme.secondary_color, "text_transform": "uppercase"},
        )
        components.append(grp_label)

        # Setting items in this group
        num_items = random.randint(1, 2)
        for si in range(num_items):
            item_y = group_y + 30 + si * 50
            setting_label_w = int((width - spacing * 6) * 0.5)

            # Setting name
            sname = PlacedComponent(
                type_name="label_text",
                class_name="label_text",
                x=spacing * 3, y=item_y,
                width=setting_label_w, height=22,
                text=random.choice(["Notifications", "Dark Mode", "Auto-save",
                                     "Language", "Theme", "Sound", "Privacy",
                                     "Sync", "Backup", "Analytics"]),
                css={"font_size": "14px", "color": theme.text_color},
            )
            components.append(sname)

            # Control on the right — anchor by control width so the right
            # edge sits inside the card with consistent padding.
            ctrl_right_pad = spacing * 3
            if grp_type == "text_input":
                ctrl_w = 180
            elif grp_type == "dropdown":
                ctrl_w = 160
            elif grp_type == "slider":
                ctrl_w = 160
            elif grp_type == "progress_bar":
                ctrl_w = 160
            elif grp_type == "toggle_switch":
                ctrl_w = 52
            elif grp_type == "checkbox":
                ctrl_w = 24
            elif grp_type == "radio_button":
                ctrl_w = 24
            else:
                ctrl_w = 100
            ctrl_x = width - ctrl_right_pad - ctrl_w
            if grp_type == "toggle_switch":
                ctrl = PlacedComponent(
                    type_name="toggle_switch",
                    class_name="toggle_switch",
                    x=ctrl_x, y=item_y + 2,
                    width=52, height=28,
                    text="",
                    css={"background": theme.primary_color, "border_radius": "14px",
                         "display": "flex", "align_items": "center",
                         "padding": "2px", "box_shadow": "inset 0 1px 2px rgba(0,0,0,0.2)"},
                )
                components.append(ctrl)
                knob = PlacedComponent(
                    type_name="icon_button",
                    class_name="icon_button",
                    x=ctrl_x + 32, y=item_y + 4,
                    width=22, height=22,
                    text="",
                    css={"background": "#ffffff", "border_radius": "50%",
                         "box_shadow": "0 1px 3px rgba(0,0,0,0.3)"},
                )
                components.append(knob)
            elif grp_type == "text_input":
                ctrl = PlacedComponent(
                    type_name="text_input",
                    class_name="text_input",
                    x=ctrl_x, y=item_y,
                    width=180, height=36,
                    text="Default...",
                    css={"background": theme.input_bg if hasattr(theme, 'input_bg') and theme.input_bg else theme.bg_color,
                         "border": f"1px solid {theme.surface_border}",
                         "border_radius": theme.border_radius,
                         "color": theme.text_color, "padding": "0 10px", "font_size": "13px"},
                )
                components.append(ctrl)
            elif grp_type == "dropdown":
                ctrl = PlacedComponent(
                    type_name="dropdown",
                    class_name="dropdown",
                    x=ctrl_x, y=item_y,
                    width=160, height=36,
                    text="Select...",
                    css={"background": theme.surface_color,
                         "border": f"1px solid {theme.surface_border}",
                         "border_radius": theme.border_radius,
                         "color": theme.text_color, "padding": "0 10px", "font_size": "13px"},
                )
                components.append(ctrl)
            elif grp_type == "slider":
                ctrl = PlacedComponent(
                    type_name="slider",
                    class_name="slider",
                    x=ctrl_x, y=item_y + 10,
                    width=160, height=8,
                    text="",
                    css={"background": theme.surface_border, "border_radius": "4px",
                         "position": "relative"},
                )
                components.append(ctrl)
                knob = PlacedComponent(
                    type_name="icon_button",
                    class_name="icon_button",
                    x=ctrl_x + random.randint(20, 120), y=item_y + 4,
                    width=18, height=18,
                    text="",
                    css={"background": theme.primary_color, "border_radius": "50%"},
                )
                components.append(knob)
            elif grp_type == "checkbox":
                ctrl = PlacedComponent(
                    type_name="checkbox",
                    class_name="checkbox",
                    x=ctrl_x, y=item_y + 4,
                    width=24, height=24,
                    text="",
                    css={"background": theme.surface_color,
                         "border": f"2px solid {theme.surface_border}",
                         "border_radius": "4px"},
                )
                components.append(ctrl)
            elif grp_type == "progress_bar":
                # Progress label + bar
                prog_label = PlacedComponent(
                    type_name="label_text",
                    class_name="label_text",
                    x=ctrl_x, y=item_y,
                    width=160, height=16,
                    text=f"{random.randint(10, 95)}%",
                    css={"font_size": "11px", "color": theme.secondary_color,
                         "text_align": "right"},
                )
                components.append(prog_label)
                prog_bar = PlacedComponent(
                    type_name="progress_bar",
                    class_name="progress_bar",
                    x=ctrl_x, y=item_y + 20,
                    width=160, height=8,
                    text="",
                    css={"background": theme.surface_border, "border_radius": "4px"},
                )
                components.append(prog_bar)
            elif grp_type == "radio_button":
                # Radio group: 2-3 radio buttons in a row
                radio_count = random.randint(2, 3)
                radio_options = ["Default", "Compact", "Comfortable", "Custom"]
                for ri in range(radio_count):
                    radio = PlacedComponent(
                        type_name="radio_button",
                        class_name="radio_button",
                        x=ctrl_x - ri * 28, y=item_y + 4,
                        width=24, height=24,
                        text="",
                        css={"border": f"2px solid {theme.primary_color if ri == 0 else theme.surface_border}",
                             "border_radius": "50%", "background": theme.surface_color},
                    )
                    components.append(radio)
                    # Label next to each radio
                    r_lbl = PlacedComponent(
                        type_name="label_text",
                        class_name="label_text",
                        x=ctrl_x - ri * 28 - 24, y=item_y,
                        width=60, height=20,
                        text=radio_options[ri],
                        css={"font_size": "12px", "color": theme.text_color},
                    )
                    components.append(r_lbl)

        group_y += 30 + num_items * 50 + spacing * 2

    return components


def _place_toolbars(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a toolbar layout: top toolbar + action bar with buttons/icons."""
    components = []
    spacing = theme.spacing

    # Top toolbar
    toolbar_h = 40
    toolbar = PlacedComponent(
        type_name="navigation_bar",
        class_name="navigation_bar",
        x=0, y=0,
        width=width, height=toolbar_h,
        text="",
        css={"background": theme.surface_color, "color": theme.text_color,
             "border_radius": "0px", "display": "flex", "align_items": "center",
             "padding": f"0 {spacing}px", "border_bottom": f"1px solid {theme.surface_border}"},
    )
    components.append(toolbar)

    # Toolbar left: app title
    title = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=spacing, y=8,
        width=160, height=24,
        text=random.choice(["Invoice Manager", "Order System", "Customer Hub",
                            "Inventory Pro", "Report Builder", "Task Tracker"]),
        css={"font_size": "16px", "font_weight": "bold", "color": theme.text_color,
             "padding": "0 12px", "display": "flex", "align_items": "center"},
    )
    components.append(title)

    # Toolbar right: icon buttons
    icon_x = width - spacing * 3
    icon_names = ["search", "settings", "notification", "help"]
    for i, name in enumerate(icon_names):
        icon = PlacedComponent(
            type_name="icon_button",
            class_name="icon_button",
            x=icon_x - i * 40, y=8,
            width=24, height=24,
            text="",
            css={"background": "transparent", "color": theme.secondary_color,
                 "border_radius": "50%", "display": "flex",
                 "align_items": "center", "justify_content": "center",
                 "font_size": "14px", "cursor": "pointer"},
        )
        components.append(icon)

    # Secondary action bar (below toolbar)
    action_y = toolbar_h + spacing
    action_bar = PlacedComponent(
        type_name="card",
        class_name="card",
        x=spacing, y=action_y,
        width=width - spacing * 2, height=48,
        text="",
        css={"background": theme.surface_color, "border_radius": theme.border_radius,
             "box_shadow": theme.shadow, "display": "flex", "align_items": "center",
             "padding": f"0 {spacing}px"},
    )
    components.append(action_bar)

    # Action buttons on the bar
    action_btns = [
        ("+ New", "primary"),
        ("Export", "secondary"),
        ("Filter", "secondary"),
        ("Refresh", "secondary"),
    ]
    btn_x = spacing + 12
    for label, btn_type in action_btns:
        btn_w = len(label) * 9 + 32
        if btn_type == "primary":
            btn = PlacedComponent(
                type_name="button",
                class_name="button",
                x=btn_x, y=action_y + 6,
                width=btn_w, height=36,
                text=label,
                css={"background": theme.primary_color, "color": "#ffffff",
                     "border": "none", "border_radius": theme.border_radius,
                     "font_size": "13px", "font_weight": "600", "cursor": "pointer",
                     "padding": "0 16px", "display": "flex", "align_items": "center",
                     "justify_content": "center"},
            )
        else:
            btn = PlacedComponent(
                type_name="button",
                class_name="button",
                x=btn_x, y=action_y + 6,
                width=btn_w, height=36,
                text=label,
                css={"background": "transparent", "color": theme.text_color,
                     "border": f"1px solid {theme.surface_border}",
                     "border_radius": theme.border_radius,
                     "font_size": "13px", "cursor": "pointer",
                     "padding": "0 16px", "display": "flex", "align_items": "center",
                     "justify_content": "center"},
            )
        components.append(btn)
        btn_x += btn_w + 12

    # Status indicator
    status = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=width - spacing * 8, y=action_y + 10,
        width=80, height=28,
        text="Ready",
        css={"font_size": "12px", "color": theme.secondary_color,
             "border_radius": "12px", "padding": "4px 12px",
             "background": "rgba(34,197,94,0.1)", "display": "flex",
             "align_items": "center", "justify_content": "center"},
    )
    components.append(status)

    # Content area below (some form fields)
    content_y = action_y + 56 + spacing
    content_h = height - content_y - spacing

    # A small data table header
    table_h = min(200, content_h)
    table = PlacedComponent(
        type_name="card",
        class_name="card",
        x=spacing, y=content_y,
        width=width - spacing * 2, height=table_h,
        text="",
        css={"background": theme.surface_color, "border_radius": theme.border_radius,
             "box_shadow": theme.shadow, "display": "flex", "flex_direction": "column",
             "padding": f"{spacing}px"},
    )
    components.append(table)

    # Table header row
    header_y = content_y + 8
    headers = ["ID", "Name", "Status", "Date", "Amount"]
    hdr_x = spacing + 16
    for hdr in headers:
        hdr_w = 100
        h_label = PlacedComponent(
            type_name="heading",
            class_name="heading",
            x=hdr_x, y=header_y,
            width=hdr_w, height=20,
            text=hdr,
            css={"font_size": "11px", "font_weight": "600", "color": theme.secondary_color,
                 "text_transform": "uppercase", "letter_spacing": "0.5px"},
        )
        components.append(h_label)
        hdr_x += hdr_w + 20

    # Table rows (2-3 rows)
    for row in range(2 + random.randint(0, 1)):
        row_y = header_y + 28 + row * 28
        row_bg = "rgba(0,0,0,0.02)" if row % 2 == 0 else "transparent"
        row_card = PlacedComponent(
            type_name="card",
            class_name="card",
            x=spacing + 2, y=row_y,
            width=width - spacing * 2 - 4, height=26,
            text="",
            css={"background": row_bg, "border_radius": "4px", "padding": "0 8px",
                 "display": "flex", "align_items": "center"},
        )
        components.append(row_card)

        # Row data
        row_x = spacing + 16
        row_data = [f"#{1001 + row}", random.choice(["Order #A-234", "Invoice #INV-089",
               "Invoice #INV-112"]), random.choice(["Paid", "Pending", "Due"]),
               "2026-05-15", f"${random.randint(100, 5000)}.{random.randint(10,99)}"]
        for rd in row_data:
            rd_w = 100
            rd_label = PlacedComponent(
                type_name="label_text",
                class_name="label_text",
                x=row_x, y=row_y + 4,
                width=rd_w, height=18,
                text=rd,
                css={"font_size": "12px", "color": theme.text_color},
            )
            components.append(rd_label)
            row_x += rd_w + 20

    return components


def _place_tabs(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a tabbed interface: tabs + content panel."""
    components = []
    spacing = theme.spacing

    # Tab bar
    tab_bar_y = spacing
    tab_bar_h = 40
    tabs = ["Overview", "Details", "History", "Settings", "Reports"]
    active_tab = random.randint(0, min(2, len(tabs) - 1))

    # Tab container
    tab_container = PlacedComponent(
        type_name="card",
        class_name="card",
        x=spacing, y=tab_bar_y,
        width=width - spacing * 2, height=tab_bar_h,
        text="",
        css={"background": theme.surface_color, "border_radius": f"{theme.border_radius} {theme.border_radius} 0 0",
             "display": "flex", "align_items": "center",
             "padding": f"0 {spacing}px"},
    )
    components.append(tab_container)

    # Individual tabs
    tab_x = spacing + 8
    for i, tab_name in enumerate(tabs):
        tab_w = len(tab_name) * 9 + 32
        tab = PlacedComponent(
            type_name="button",
            class_name="button",
            x=tab_x, y=tab_bar_y + 4,
            width=tab_w, height=tab_bar_h - 4,
            text=tab_name,
            css={"background": theme.primary_color if i == active_tab else "transparent",
                 "color": "#ffffff" if i == active_tab else theme.secondary_color,
                 "border": f"1px solid {theme.surface_border}",
                 "border_bottom": "none",
                 "border_radius": f"{theme.border_radius} {theme.border_radius} 0 0",
                 "font_size": "13px", "font_weight": "600" if i == active_tab else "400",
                 "cursor": "pointer", "padding": "0 16px",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(tab)
        tab_x += tab_w + 4

    # Tab content area
    content_y = tab_bar_y + tab_bar_h + spacing
    content_h = height - content_y - spacing
    content_w = width - spacing * 2

    # Content card
    content_card = PlacedComponent(
        type_name="card",
        class_name="card",
        x=spacing, y=content_y,
        width=content_w, height=content_h,
        text="",
        css={"background": theme.surface_color, "border_radius": f"0 0 {theme.border_radius} {theme.border_radius}",
             "box_shadow": theme.shadow, "display": "flex", "flex_direction": "column",
             "padding": f"{spacing * 2}px"},
    )
    components.append(content_card)

    # Tab-specific content
    content_type = random.choice(["form", "table", "stats", "text"])

    if content_type == "form":
        # Form fields in tab content
        form_fields = [
            ("label_text", random.choice(["Full Name", "Email Address", "Phone Number", "Address", "Company"])),
            ("text_input", ""),
            ("label_text", random.choice(["Department", "Role", "Priority", "Category"])),
            ("dropdown", ""),
            ("label_text", "Notes"),
            ("textarea", ""),
        ]
        field_y = content_y + spacing * 2
        for i, (f_type, f_label) in enumerate(form_fields):
            if f_type == "label_text":
                lbl = PlacedComponent(
                    type_name="label_text",
                    class_name="label_text",
                    x=spacing * 3, y=field_y,
                    width=content_w - spacing * 6, height=20,
                    text=f_label,
                    css={"font_size": "13px", "font_weight": "600", "color": theme.text_color},
                )
                components.append(lbl)
                field_y += 24
            else:
                inp_w = content_w - spacing * 6
                inp_h = 36 if f_type != "textarea" else 80
                inp = PlacedComponent(
                    type_name=f_type,
                    class_name=COMPONENTS[f_type].class_name,
                    x=spacing * 3, y=field_y,
                    width=inp_w, height=inp_h,
                    text="Enter value..." if f_type != "textarea" else "",
                    css={"background": theme.input_bg if hasattr(theme, 'input_bg') and theme.input_bg else theme.bg_color,
                         "border": f"1px solid {theme.surface_border}",
                         "border_radius": theme.border_radius,
                         "color": theme.text_color, "padding": f"0 {spacing}px",
                         "font_size": "13px", "display": "flex", "align_items": "center"},
                )
                components.append(inp)
                field_y += inp_h + spacing

        # Submit button
        btn = PlacedComponent(
            type_name="button",
            class_name="button",
            x=spacing * 3, y=field_y + 8,
            width=120, height=38,
            text="Save",
            css={"background": theme.primary_color, "color": "#ffffff",
                 "border": "none", "border_radius": theme.border_radius,
                 "font_size": "14px", "font_weight": "600", "cursor": "pointer",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(btn)

    elif content_type == "table":
        # Simple data table
        table_data = [
            ("Metric", "Value", "Change", "Trend"),
            ("Revenue", "$12,450", "+12.3%", "Up"),
            ("Users", "1,234", "+5.1%", "Up"),
            ("Bounce Rate", "32%", "-2.4%", "Down"),
        ]
        tbl_y = content_y + spacing * 2
        for ri, row in enumerate(table_data):
            row_y = tbl_y + ri * 28
            row_bg = "rgba(0,0,0,0.02)" if ri > 0 and ri % 2 == 0 else "transparent"
            if ri == 0:
                row_card = PlacedComponent(
                    type_name="card",
                    class_name="card",
                    x=spacing * 2, y=row_y,
                    width=content_w - spacing * 4, height=24,
                    text="",
                    css={"background": f"{theme.surface_border}22", "border_radius": "4px",
                         "padding": "0 8px", "display": "flex", "align_items": "center"},
                )
                components.append(row_card)

            for ci, cell in enumerate(row):
                cell_w = [120, 100, 80, 60][ci]
                cell_label = PlacedComponent(
                    type_name="label_text" if ri > 0 else "heading",
                    class_name="label_text" if ri > 0 else "heading",
                    x=spacing * 2 + sum([120, 100, 80, 60][:ci]),
                    y=row_y + 4 if ri > 0 else row_y + 2,
                    width=cell_w, height=16 if ri > 0 else 20,
                    text=cell,
                    css={"font_size": "12px" if ri > 0 else "11px", "color": theme.text_color if ri > 0 else theme.secondary_color,
                         "font_weight": "600" if ri == 0 else "400"},
                )
                components.append(cell_label)

    elif content_type == "stats":
        # Stats cards in tab
        stat_names = ["Total", "Active", "New", "Pending"]
        stat_vals = ["1,234", "892", "156", "186"]
        stat_y = content_y + spacing * 2
        for i in range(4):
            stat_w = (content_w - spacing * 6) // 4
            stat_x = spacing * 3 + i * (stat_w + spacing)
            stat_card = PlacedComponent(
                type_name="card",
                class_name="card",
                x=stat_x, y=stat_y,
                width=stat_w, height=80,
                text="",
                css={"background": theme.surface_color, "border_radius": theme.border_radius,
                     "box_shadow": theme.shadow, "display": "flex",
                     "flex_direction": "column", "align_items": "center",
                     "justify_content": "center", "padding": f"{spacing}px"},
            )
            components.append(stat_card)
            val = PlacedComponent(
                type_name="heading",
                class_name="heading",
                x=stat_x, y=stat_y + 16,
                width=stat_w, height=28,
                text=stat_vals[i],
                css={"font_size": "22px", "font_weight": "bold", "color": theme.text_color,
                     "text_align": "center"},
            )
            components.append(val)
            lbl = PlacedComponent(
                type_name="label_text",
                class_name="label_text",
                x=stat_x, y=stat_y + 50,
                width=stat_w, height=18,
                text=stat_names[i],
                css={"font_size": "11px", "color": theme.secondary_color,
                     "text_transform": "uppercase", "text_align": "center"},
            )
            components.append(lbl)

    else:  # text content
        lorem_lines = [
            "This is the overview section of the dashboard. It provides a summary",
            "of the key metrics and recent activity across all managed resources.",
            "Users can navigate between different sections using the tabs above.",
            "Each tab contains relevant information for the selected context.",
        ]
        txt_y = content_y + spacing * 2
        for line in lorem_lines:
            lbl = PlacedComponent(
                type_name="label_text",
                class_name="label_text",
                x=spacing * 3, y=txt_y,
                width=content_w - spacing * 6, height=18,
                text=line,
                css={"font_size": "13px", "color": theme.text_color,
                     "line_height": "1.5"},
            )
            components.append(lbl)
            txt_y += 20

    return components


def _place_business_form(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a detailed business form with labeled fields, buttons, and sections."""
    components = []
    spacing = theme.spacing

    # Top toolbar
    toolbar_h = 40
    toolbar = PlacedComponent(
        type_name="navigation_bar",
        class_name="navigation_bar",
        x=0, y=0,
        width=width, height=toolbar_h,
        text="",
        css={"background": theme.surface_color, "color": theme.text_color,
             "border_radius": "0px", "display": "flex", "align_items": "center",
             "padding": f"0 {spacing}px", "border_bottom": f"1px solid {theme.surface_border}"},
    )
    components.append(toolbar)

    # Toolbar actions: breadcrumb (single line)
    breadcrumb = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=spacing, y=10,
        width=260, height=20,
        text="Home > Invoices > Create New",
        css={"font_size": "13px", "color": theme.secondary_color,
             "white_space": "nowrap", "overflow": "hidden",
             "display": "flex", "align_items": "center"},
    )
    components.append(breadcrumb)

    # Save/Cancel buttons in toolbar right. Stack from right edge so neither
    # overflows the viewport: Cancel at the rightmost, Save just left of it.
    btn_w = 60
    btn_h = 28
    right_pad = spacing
    toolbar_buttons = [("Save", True), ("Cancel", False)]
    for i, (lbl, is_primary) in enumerate(toolbar_buttons):
        # i=0 (Save) sits left of Cancel; i=1 (Cancel) hugs the right edge.
        btn_x = width - right_pad - btn_w - (len(toolbar_buttons) - 1 - i) * (btn_w + 8)
        btn = PlacedComponent(
            type_name="button",
            class_name="button",
            x=btn_x, y=(40 - btn_h) // 2,
            width=btn_w, height=btn_h,
            text=lbl,
            css={"background": theme.primary_color if is_primary else "transparent",
                 "color": "#ffffff" if is_primary else theme.text_color,
                 "border": "none" if is_primary else f"1px solid {theme.surface_border}",
                 "border_radius": theme.border_radius,
                 "font_size": "12px", "font_weight": "600", "cursor": "pointer",
                 "display": "flex", "align_items": "center",
                 "justify_content": "center"},
        )
        components.append(btn)

    # Main form area
    form_x = spacing
    form_y = toolbar_h + spacing
    form_w = width - spacing * 2
    # Leave room at the bottom for footer (50 px) + breathing space.
    footer_h = 50
    form_h = height - form_y - footer_h - spacing * 2

    # Form title
    title = PlacedComponent(
        type_name="heading",
        class_name="heading",
        x=form_x, y=form_y,
        width=form_w, height=36,
        text=random.choice(["Create Invoice", "New Order", "Registration Form",
                            "Purchase Request", "Service Ticket", "Contract Form"]),
        css={"font_size": "20px", "font_weight": "bold", "color": theme.text_color},
    )
    components.append(title)

    # Section tabs within form
    section_tabs = ["Information", "Details", "Review", "Submit"]
    active_section = 0
    tab_bar_y = form_y + 44
    tab_bar_h = 34

    tab_container = PlacedComponent(
        type_name="card",
        class_name="card",
        x=form_x, y=tab_bar_y,
        width=form_w, height=tab_bar_h,
        text="",
        css={"background": theme.surface_color, "display": "flex", "align_items": "center",
             "padding": f"0 {spacing}px"},
    )
    components.append(tab_container)

    tab_x = form_x + 8
    for i, st in enumerate(section_tabs):
        tab_w = len(st) * 9 + 28
        tab = PlacedComponent(
            type_name="button",
            class_name="button",
            x=tab_x, y=tab_bar_y + 4,
            width=tab_w, height=tab_bar_h - 4,
            text=st,
            css={"background": theme.primary_color if i == active_section else "transparent",
                 "color": "#ffffff" if i == active_section else theme.secondary_color,
                 "border": "none",
                 "border_radius": theme.border_radius,
                 "font_size": "12px", "font_weight": "600" if i == active_section else "400",
                 "cursor": "pointer", "padding": "0 12px",
                 "display": "flex", "align_items": "center", "justify_content": "center"},
        )
        components.append(tab)
        tab_x += tab_w + 4

    # Form body (between section tabs and the form's bottom)
    body_y = tab_bar_y + tab_bar_h + spacing
    body_h = (form_y + form_h) - body_y  # everything left inside the form area

    # Form fields in columns
    field_defs = [
        ("Customer Name", "text_input", "Enter customer name"),
        ("Customer Email", "text_input", "name@company.com"),
        ("Invoice Number", "text_input", "INV-2026-"),
        ("Order Date", "text_input", "2026-05-20"),
        ("Priority", "dropdown", "Select priority"),
        ("Department", "dropdown", "Select department"),
        ("Amount", "text_input", "$0.00"),
        ("Tax Rate", "text_input", "0.00%"),
        ("Terms", "dropdown", "Net 30"),
        ("Notes", "textarea", ""),
        ("CC Email", "text_input", ""),
        ("Attachment", "button", "+ Add File"),
    ]

    current_y = body_y
    cols = 2
    field_w = (form_w - spacing * (cols + 1)) // cols
    field_h = 36
    label_h = 20

    # Cap rows to what fits in body_h. Each row costs label + field + 2*spacing.
    row_cost = label_h + field_h + spacing * 2
    max_rows = max(1, body_h // row_cost)
    max_fields = max_rows * cols
    field_defs = field_defs[:max_fields]

    for fi, (fname, ftype, fplaceholder) in enumerate(field_defs):
        col = fi % cols
        row = fi // cols
        fx = form_x + spacing + col * (field_w + spacing)
        fy = current_y + row * (label_h + field_h + spacing + spacing)

        # Label
        lbl = PlacedComponent(
            type_name="label_text",
            class_name="label_text",
            x=fx, y=fy,
            width=field_w, height=label_h,
            text=fname,
            css={"font_size": "13px", "font_weight": "600", "color": theme.text_color},
        )
        components.append(lbl)

        # Input
        inp_h = field_h if ftype != "textarea" else 64
        inp = PlacedComponent(
            type_name=ftype,
            class_name=COMPONENTS[ftype].class_name,
            x=fx, y=fy + label_h + 4,
            width=field_w, height=inp_h,
            text=fplaceholder,
            css={"background": theme.input_bg if hasattr(theme, 'input_bg') and theme.input_bg else theme.bg_color,
                 "border": f"1px solid {theme.surface_border}",
                 "border_radius": theme.border_radius,
                 "color": theme.text_color, "padding": f"0 {spacing}px",
                 "font_size": "13px", "display": "flex", "align_items": "center",
                 "box_shadow": "0 1px 2px rgba(0,0,0,0.05)"},
        )
        components.append(inp)

    # Form footer buttons — anchored relative to viewport bottom so they
    # never get clipped, regardless of form_h.
    footer_y = height - footer_h - spacing
    footer_card = PlacedComponent(
        type_name="card",
        class_name="card",
        x=form_x, y=footer_y,
        width=form_w, height=footer_h,
        text="",
        css={"background": theme.surface_color, "display": "flex",
             "align_items": "center", "justify_content": "space-between",
             "padding": f"0 {spacing}px", "border_top": f"1px solid {theme.surface_border}"},
    )
    components.append(footer_card)

    # Footer buttons
    save_btn = PlacedComponent(
        type_name="button",
        class_name="button",
        x=width - spacing * 12 - 8, y=footer_y + 6,
        width=96, height=36,
        text="Save & Submit",
        css={"background": theme.primary_color, "color": "#ffffff",
             "border": "none", "border_radius": theme.border_radius,
             "font_size": "13px", "font_weight": "600", "cursor": "pointer",
             "padding": "0 16px", "display": "flex", "align_items": "center",
             "justify_content": "center"},
    )
    components.append(save_btn)

    cancel_btn = PlacedComponent(
        type_name="button",
        class_name="button",
        x=width - spacing * 12 - 8 - 108, y=footer_y + 6,
        width=96, height=36,
        text="Cancel",
        css={"background": "transparent", "color": theme.text_color,
             "border": f"1px solid {theme.surface_border}",
             "border_radius": theme.border_radius,
             "font_size": "13px", "cursor": "pointer",
             "padding": "0 16px", "display": "flex", "align_items": "center",
             "justify_content": "center"},
    )
    components.append(cancel_btn)

    # Status indicator
    status = PlacedComponent(
        type_name="label_text",
        class_name="label_text",
        x=form_x + 8, y=footer_y + 10,
        width=60, height=28,
        text="Draft",
        css={"font_size": "11px", "color": theme.secondary_color,
             "border_radius": "10px", "padding": "3px 10px",
             "background": "rgba(251,191,36,0.15)", "display": "flex",
             "align_items": "center", "justify_content": "center"},
    )
    components.append(status)

    return components


def _place_empty(theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate a minimal layout: single centered element for class balance.

    Ensures the element is always visible by using solid backgrounds that
    contrast with the page background, even for dark/glass themes.
    """
    components = []

    # Pick one random non-container component
    non_container = [n for n, c in COMPONENTS.items() if not c.is_container]
    picked = random.choice(non_container)
    comp_def = COMPONENTS[picked]

    w, h = random_size(comp_def)
    x = (width - w) // 2
    y = (height - h) // 2

    css = {
        "display": "flex", "align_items": "center", "justify_content": "center",
        "border_radius": theme.border_radius,
    }

    # Theme-specific overrides — always use SOLID backgrounds for visibility
    if picked in ("button", "primary_button"):
        css["background"] = theme.primary_color
        css["color"] = "#ffffff"
    elif picked in ("text_input", "password_input"):
        # For dark themes, use a solid surface color (not the bg)
        if theme.is_dark:
            css["background"] = theme.surface_color
            css["color"] = theme.text_color
            css["border"] = f"1px solid {theme.surface_border}"
        else:
            css["background"] = "#ffffff"
            css["color"] = theme.text_color
            css["border"] = f"1px solid {theme.surface_border}"
    elif picked == "toggle_switch":
        css["background"] = theme.primary_color
    elif picked == "checkbox":
        css["background"] = theme.surface_color
        css["border"] = f"2px solid {theme.surface_border}"
    elif picked == "dropdown":
        css["background"] = theme.surface_color
        css["color"] = theme.text_color
        css["border"] = f"1px solid {theme.surface_border}"
    elif picked == "slider":
        css["background"] = theme.surface_border
    elif picked in ("label_text", "heading", "link"):
        # Text-only elements — use a visible background pill
        css["background"] = theme.primary_color + "22"  # 13% opacity of primary
        css["color"] = theme.primary_color
        css["padding"] = "8px 16px"
    else:
        # Default: solid surface color with border
        css["background"] = theme.surface_color
        css["color"] = theme.text_color
        css["border"] = f"1px solid {theme.surface_border}"
        css["box_shadow"] = theme.shadow

    comp = PlacedComponent(
        type_name=picked,
        class_name=comp_def.class_name,
        x=x, y=y, width=w, height=h,
        text=random_text_for_component(comp_def),
        css=css,
    )
    components.append(comp)

    return components


# ── Layout Templates Registry ──────────────────────────────────────────────
# 10 layouts: 7 original + 3 previously unregistered (toolbars, tabs, business_form)
# Weights control selection frequency — higher = more scenes from that layout.
# Total weight ≈ 22 → each layout generates ~weight/22 of 600 scenes.

LAYOUT_TEMPLATES: Dict[str, LayoutTemplate] = {
    "dashboard": LayoutTemplate(
        name="dashboard",
        description="Navbar + 3 stat cards",
        min_components=8, max_components=18,
        weight=3.0,
        generator=_place_dashboard,
    ),
    "form": LayoutTemplate(
        name="form",
        description="Single-column form with inputs and submit",
        min_components=4, max_components=10,
        weight=3.0,
        generator=_place_form,
    ),
    "list": LayoutTemplate(
        name="list",
        description="List items with icons and actions",
        min_components=5, max_components=15,
        weight=2.0,
        generator=_place_list,
    ),
    "grid": LayoutTemplate(
        name="grid",
        description="Masonry-like image/content grid",
        min_components=6, max_components=20,
        weight=2.0,
        generator=_place_grid,
    ),
    "auth": LayoutTemplate(
        name="auth",
        description="Login/register centered card",
        min_components=6, max_components=10,
        weight=2.0,
        generator=_place_auth,
    ),
    "settings": LayoutTemplate(
        name="settings",
        description="Grouped settings with toggles and inputs",
        min_components=6, max_components=18,
        weight=2.0,
        generator=_place_settings,
    ),
    "empty": LayoutTemplate(
        name="empty",
        description="Minimal single element (class balancing)",
        min_components=1, max_components=1,
        weight=1.0,
        generator=_place_empty,
    ),
    # ── Previously unregistered layouts ──────────────────────────────────
    "toolbars": LayoutTemplate(
        name="toolbars",
        description="Top toolbar + action bar + data table",
        min_components=10, max_components=25,
        weight=2.0,
        generator=_place_toolbars,
    ),
    "tabs": LayoutTemplate(
        name="tabs",
        description="Tabbed interface with content panel",
        min_components=8, max_components=20,
        weight=2.0,
        generator=_place_tabs,
    ),
    "business_form": LayoutTemplate(
        name="business_form",
        description="Multi-section business form with tabs and footer",
        min_components=12, max_components=30,
        weight=2.0,
        generator=_place_business_form,
    ),
}


def get_layout(name: str) -> Optional[LayoutTemplate]:
    """Get a layout template by name."""
    return LAYOUT_TEMPLATES.get(name)


def get_all_layout_names() -> List[str]:
    """Get all available layout names."""
    return list(LAYOUT_TEMPLATES.keys())


def get_weighted_layouts() -> List[str]:
    """Get layout names weighted for random selection."""
    return [n for n in LAYOUT_TEMPLATES for _ in range(int(LAYOUT_TEMPLATES[n].weight * 3))]


def generate_layout(layout_name: str, theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate component placements for a layout."""
    layout = get_layout(layout_name)
    if layout is None or layout.generator is None:
        return []
    return layout.generator(theme, width, height)
