"""
Browser-native GUI scene generator.

Instead of manually computing pixel positions in Python, this generator:
1. Builds semantic HTML with CSS flexbox/grid layouts
2. Lets the browser do the layout (natural reflow)
3. Extracts bounding boxes via getBoundingClientRect() after render

This produces more realistic GUI screenshots because:
- Elements reflow naturally (no pixel-perfect manual placement)
- CSS frameworks handle spacing, alignment, overflow
- Composite elements (cards, dialogs) properly contain their children
- Text wraps and overflows naturally

Usage:
    from src.generator.browser_generator import BrowserGenerator

    gen = BrowserGenerator(output_dir="datasets/gui/images/train")
    result = gen.generate_scene(seed=42)
    # result.image_path, result.annotations
"""

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .themes import get_theme, get_all_theme_names, Theme


# ── Class ID Mapping ──────────────────────────────────────────────────────────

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


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class Annotation:
    class_name: str
    class_id: int
    x: float
    y: float
    width: float
    height: float


@dataclass
class GenerateResult:
    image_path: str
    annotations: List[Annotation]
    theme_name: str
    layout_name: str


# ── Contextual Text Pools ─────────────────────────────────────────────────────

# Each "app context" has coherent text that makes sense together
APP_CONTEXTS = {
    "email": {
        "app_name": "Mail",
        "sidebar": ["Inbox", "Sent", "Drafts", "Trash", "Starred", "Archive", "Spam"],
        "headings": ["Inbox", "Compose", "Mail Settings"],
        "items": [
            ("Weekly team standup notes", "from Sarah Chen · 10:32 AM"),
            ("Invoice #4821 — Payment received", "from Stripe · Yesterday"),
            ("Re: Design review feedback", "from Mike Torres · 2 days ago"),
            ("Your flight confirmation", "from United Airlines · Mar 15"),
            ("Project deadline reminder", "from Jira · 3 days ago"),
            ("New comment on PR #287", "from GitHub · 4h ago"),
            ("Lunch plans tomorrow?", "from Alex Kim · 11:05 AM"),
            ("Q2 budget report attached", "from Finance Team · Mon"),
        ],
        "actions": ["Compose", "Reply", "Forward", "Archive", "Delete"],
        "search": "Search mail...",
    },
    "tasks": {
        "app_name": "Tasks",
        "sidebar": ["My Tasks", "Today", "This Week", "Projects", "Completed", "Labels"],
        "headings": ["My Tasks", "Today", "Project Tasks"],
        "items": [
            ("Fix login page responsive layout", "Due today · High priority"),
            ("Write unit tests for auth module", "Due tomorrow · Medium"),
            ("Review pull request #312", "Due today · 2 comments"),
            ("Update API documentation", "Due Friday · Low priority"),
            ("Deploy staging build v2.4", "Due Wed · Blocked"),
            ("Design onboarding flow mockups", "Due next week · In progress"),
            ("Optimize database queries", "No due date · Medium"),
            ("Set up CI/CD pipeline", "Due Thu · Assigned to you"),
        ],
        "actions": ["Add Task", "Mark Complete", "Set Priority", "Assign"],
        "search": "Search tasks...",
    },
    "files": {
        "app_name": "Files",
        "sidebar": ["Recent", "Documents", "Images", "Downloads", "Shared", "Trash"],
        "headings": ["Documents", "Recent Files", "Shared with me"],
        "items": [
            ("Q2-Report-Final.pdf", "2.4 MB · Modified 2h ago"),
            ("design-mockups-v3.fig", "18 MB · Modified yesterday"),
            ("meeting-notes-0315.md", "12 KB · Modified 3 days ago"),
            ("profile-photo.jpg", "3.1 MB · Modified last week"),
            ("project-roadmap.xlsx", "856 KB · Modified Mon"),
            ("presentation-draft.pptx", "5.2 MB · Modified today"),
        ],
        "actions": ["Upload", "New Folder", "Share", "Download"],
        "search": "Search files...",
    },
    "chat": {
        "app_name": "Messages",
        "sidebar": ["General", "Design Team", "Engineering", "Random", "Direct Messages"],
        "headings": ["General", "Design Team", "Engineering"],
        "items": [
            ("Has anyone tested the new build?", "Sarah · 2 min ago"),
            ("The deploy went well, no issues", "Mike · 5 min ago"),
            ("Can someone review my PR?", "Alex · 15 min ago"),
            ("Meeting moved to 3pm", "Jordan · 1h ago"),
            ("Shared a file: wireframes.fig", "Lisa · 2h ago"),
            ("Nice work on the landing page!", "Sam · 3h ago"),
        ],
        "actions": ["Send", "Attach", "Emoji", "Call"],
        "search": "Search messages...",
    },
    "shop": {
        "app_name": "Store",
        "sidebar": ["All Products", "Electronics", "Clothing", "Home", "Sale", "Wishlist"],
        "headings": ["Popular Products", "New Arrivals", "On Sale"],
        "products": [
            ("Wireless Headphones", "$79.99", "4.5★ · 230 reviews"),
            ("Mechanical Keyboard", "$129.00", "4.8★ · 89 reviews"),
            ("USB-C Hub Adapter", "$34.99", "4.2★ · 156 reviews"),
            ("Standing Desk Mat", "$49.00", "4.6★ · 42 reviews"),
            ("LED Desk Lamp", "$28.99", "4.4★ · 318 reviews"),
            ("Webcam HD 1080p", "$59.99", "4.3★ · 67 reviews"),
            ("Monitor Stand", "$39.00", "4.7★ · 91 reviews"),
            ("Laptop Sleeve 14\"", "$24.99", "4.1★ · 203 reviews"),
        ],
        "actions": ["Add to Cart", "Buy Now", "Save"],
        "search": "Search products...",
    },
    "analytics": {
        "app_name": "Analytics",
        "sidebar": ["Overview", "Traffic", "Conversions", "Revenue", "Users", "Reports"],
        "headings": ["Dashboard", "Overview", "Analytics"],
        "metrics": [
            ("Total Users", "12,847", "+14.2%"),
            ("Page Views", "48,293", "+8.7%"),
            ("Revenue", "$34,521", "+22.1%"),
            ("Bounce Rate", "32.4%", "-3.1%"),
            ("Avg. Session", "4m 32s", "+0.8%"),
            ("Conversions", "1,284", "+18.5%"),
        ],
        "actions": ["Export", "Share", "Filter", "Date Range"],
        "search": "Search reports...",
    },
    "settings_app": {
        "app_name": "System Preferences",
        "sidebar": ["General", "Appearance", "Notifications", "Privacy", "Display", "Sound", "Network", "Bluetooth"],
        "sections": {
            "General": [
                ("Appearance", "radio", "Light|Dark|Auto"),
                ("Accent color", "dropdown", "Blue"),
                ("Sidebar icon size", "radio", "Small|Medium|Large"),
                ("Allow Handoff", "toggle", None),
                ("Ask to keep changes when closing", "checkbox", None),
            ],
            "Notifications": [
                ("Show previews", "dropdown", "When Unlocked"),
                ("Notification sound", "toggle", None),
                ("Badge app icon", "checkbox", None),
                ("Show in Notification Center", "toggle", None),
                ("Group notifications", "dropdown", "Automatic"),
            ],
            "Display": [
                ("Brightness", "slider", None),
                ("True Tone", "toggle", None),
                ("Night Shift", "toggle", None),
                ("Auto-adjust brightness", "checkbox", None),
                ("Resolution", "dropdown", "Default"),
            ],
            "Sound": [
                ("Output volume", "slider", None),
                ("Alert volume", "slider", None),
                ("Play sound on startup", "checkbox", None),
                ("Show volume in menu bar", "toggle", None),
                ("Output device", "radio", "Speakers|Headphones|External"),
            ],
            "Privacy": [
                ("Location Services", "toggle", None),
                ("Analytics & Improvements", "radio", "Share|Don't Share"),
                ("Apple Advertising", "checkbox", None),
                ("App tracking", "toggle", None),
            ],
        },
    },
    "profile": {
        "app_name": "Account",
        "headings": ["Edit Profile", "Account Settings", "My Profile"],
        "fields": [
            ("Full Name", "text", "Jane Cooper"),
            ("Email", "email", "jane@example.com"),
            ("Phone", "tel", "+1 (555) 012-3456"),
            ("Username", "text", "@janecooper"),
            ("Website", "text", "https://jane.dev"),
            ("Location", "text", "San Francisco, CA"),
        ],
        "bio_placeholder": "Tell us about yourself...",
        "actions": ["Save Changes", "Cancel"],
    },
    "login": {
        "headings": ["Sign In", "Welcome Back", "Log In"],
        "fields": [
            ("Email address", "email", "you@company.com"),
            ("Password", "password", "••••••••"),
        ],
        "remember": "Remember me",
        "submit": ["Sign In", "Log In", "Continue"],
        "link": ["Forgot password?", "Create an account", "Sign up instead"],
        "alt_text": "Or continue with",
        "radio_group": ("Account type", ["Personal", "Business", "Enterprise"]),
    },
    "signup": {
        "headings": ["Create Account", "Get Started", "Sign Up"],
        "fields": [
            ("Full name", "text", "Jane Cooper"),
            ("Email address", "email", "you@company.com"),
            ("Password", "password", "••••••••"),
            ("Confirm password", "password", "••••••••"),
        ],
        "terms": "I agree to the Terms of Service and Privacy Policy",
        "submit": ["Create Account", "Get Started", "Sign Up"],
        "link": ["Already have an account? Sign in", "Terms of Service", "Privacy Policy"],
    },
}


def _pick_context(category: str = None) -> dict:
    """Pick a random app context, optionally from a specific category."""
    if category:
        return APP_CONTEXTS[category]
    return random.choice(list(APP_CONTEXTS.values()))


# ── Sidebar HTML ──────────────────────────────────────────────────────────────

def _build_sidebar(ctx: dict, theme: Theme) -> str:
    """Build a sidebar navigation panel."""
    all_items = ctx.get("sidebar", [])
    # Show 4-6 sidebar items (realistic for visible nav)
    n = min(random.randint(4, 6), len(all_items))
    items = random.sample(all_items, k=n)
    active_idx = random.randint(0, len(items) - 1)
    items_html = ""
    for i, item in enumerate(items):
        active = ' class="active"' if i == active_idx else ""
        items_html += f'<a href="#"{active} data-gui="link">{item}</a>\n'

    return f'''
    <aside class="sidebar" data-gui="navigation_bar">
        <div class="sidebar-brand" data-gui="heading">{ctx.get("app_name", "App")}</div>
        <nav class="sidebar-nav">{items_html}</nav>
    </aside>'''


# ── Layout Templates ──────────────────────────────────────────────────────────

def _layout_email(theme: Theme) -> str:
    """Email/inbox app with sidebar and message list."""
    ctx = APP_CONTEXTS["email"]
    items = random.sample(ctx["items"], k=random.randint(4, min(7, len(ctx["items"]))))
    items_html = ""
    for title, meta in items:
        items_html += f'''
        <div class="list-item" data-gui="card">
            <input type="checkbox" data-gui="checkbox">
            <div class="item-content">
                <span class="item-title" data-gui="label_text">{title}</span>
                <span class="item-subtitle">{meta}</span>
            </div>
            <button class="icon-btn" data-gui="icon_button">⋮</button>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <button class="btn-primary" data-gui="button">{ctx["actions"][0]}</button>
                    <button class="icon-btn" data-gui="icon_button">⚙</button>
                </div>
            </div>
            <div class="search-bar">
                <input type="text" data-gui="text_input" placeholder="{ctx["search"]}">
                <select data-gui="dropdown"><option>All Mail</option></select>
            </div>
            <div class="list-items">{items_html}</div>
        </main>
    </div>'''


def _layout_tasks(theme: Theme) -> str:
    """Task manager with sidebar, task list, and controls."""
    ctx = APP_CONTEXTS["tasks"]
    items = random.sample(ctx["items"], k=random.randint(4, min(7, len(ctx["items"]))))
    items_html = ""
    for title, meta in items:
        checked = " checked" if random.random() > 0.7 else ""
        items_html += f'''
        <div class="list-item" data-gui="card">
            <input type="checkbox" data-gui="checkbox"{checked}>
            <div class="item-content">
                <span class="item-title" data-gui="label_text">{title}</span>
                <span class="item-subtitle">{meta}</span>
            </div>
            <button class="icon-btn" data-gui="icon_button">⋮</button>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <button class="btn-primary" data-gui="button">+ Add Task</button>
                    <select data-gui="dropdown"><option>Sort by: Due Date</option></select>
                </div>
            </div>
            <div class="search-bar">
                <input type="text" data-gui="text_input" placeholder="{ctx["search"]}">
            </div>
            <div class="list-items">{items_html}</div>
            <div class="list-footer">
                <span data-gui="label_text">{len(items)} tasks · {random.randint(1,3)} completed</span>
                <a href="#" data-gui="link">Show completed</a>
                <div class="toggle" data-gui="toggle_switch" title="Compact view"></div>
            </div>
        </main>
    </div>'''


def _layout_dashboard(theme: Theme) -> str:
    """Analytics dashboard with sidebar, metrics, and progress bars."""
    ctx = APP_CONTEXTS["analytics"]
    metrics = random.sample(ctx["metrics"], k=random.randint(3, min(6, len(ctx["metrics"]))))

    cards_html = ""
    for name, value, change in metrics:
        positive = change.startswith("+")
        color = "#34c759" if positive else "#ff3b30"
        cards_html += f'''
        <div class="stat-card" data-gui="card">
            <span class="stat-label" data-gui="label_text">{name}</span>
            <span class="stat-value" data-gui="heading">{value}</span>
            <span class="stat-change" style="color:{color}">{change}</span>
            <div class="stat-bar" data-gui="progress_bar"></div>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <select data-gui="dropdown"><option>Last 30 days</option></select>
                    <button class="btn" data-gui="button">Export</button>
                </div>
            </div>
            <div class="stats-grid">{cards_html}</div>
            <div class="chart-placeholder" data-gui="card">
                <span data-gui="label_text">Traffic over time</span>
                <div class="chart-area" data-gui="image_placeholder"></div>
                <div style="display:flex;align-items:center;gap:8px;margin-top:8px">
                    <span data-gui="label_text">Zoom</span>
                    <input type="range" data-gui="slider" min="0" max="100" value="50">
                </div>
            </div>
        </main>
    </div>'''


def _layout_settings(theme: Theme) -> str:
    """System/app settings with sidebar and toggles/dropdowns/sliders."""
    ctx = APP_CONTEXTS["settings_app"]
    section_names = random.sample(list(ctx["sections"].keys()), k=random.randint(2, 3))

    sections_html = ""
    for sec_name in section_names:
        items = ctx["sections"][sec_name]
        items_html = ""
        for label, control_type, default_val in items:
            if control_type == "toggle":
                items_html += f'''
                <div class="setting-row">
                    <label data-gui="label_text">{label}</label>
                    <div class="toggle" data-gui="toggle_switch"></div>
                </div>'''
            elif control_type == "dropdown":
                items_html += f'''
                <div class="setting-row">
                    <label data-gui="label_text">{label}</label>
                    <select data-gui="dropdown"><option>{default_val or "Default"}</option></select>
                </div>'''
            elif control_type == "slider":
                items_html += f'''
                <div class="setting-row">
                    <label data-gui="label_text">{label}</label>
                    <input type="range" data-gui="slider" min="0" max="100" value="{random.randint(30,80)}">
                </div>'''
            elif control_type == "radio":
                options = (default_val or "A|B").split("|")
                radios = "".join(
                    f'<label class="radio-label"><input type="radio" data-gui="radio_button" name="{label}"{" checked" if j == 0 else ""}> {opt}</label>'
                    for j, opt in enumerate(options)
                )
                items_html += f'''
                <div class="setting-row">
                    <label data-gui="label_text">{label}</label>
                    <div class="radio-group">{radios}</div>
                </div>'''
            elif control_type == "checkbox":
                items_html += f'''
                <div class="setting-row">
                    <input type="checkbox" data-gui="checkbox"{"checked" if random.random() > 0.5 else ""}>
                    <label data-gui="label_text">{label}</label>
                </div>'''

        sections_html += f'''
        <div class="settings-section" data-gui="card">
            <h2 data-gui="heading">{sec_name}</h2>
            {items_html}
        </div>'''

    sidebar_items = ctx["sidebar"]
    active_idx = sidebar_items.index(section_names[0]) if section_names[0] in sidebar_items else 0

    return f'''
    <div class="page app-page">
        <aside class="sidebar" data-gui="navigation_bar">
            <div class="sidebar-brand" data-gui="heading">{ctx["app_name"]}</div>
            <nav class="sidebar-nav">
                {"".join(f'<a href="#"{"class=active" if i == active_idx else ""} data-gui="link">{s}</a>' for i, s in enumerate(sidebar_items))}
            </nav>
        </aside>
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{section_names[0]}</h1>
            </div>
            {sections_html}
            <div class="actions">
                <button class="btn-primary" data-gui="button">Save Changes</button>
                <button class="btn-secondary" data-gui="button">Reset</button>
            </div>
        </main>
    </div>'''


def _layout_shop(theme: Theme) -> str:
    """E-commerce product grid with sidebar categories."""
    ctx = APP_CONTEXTS["shop"]
    products = random.sample(ctx["products"], k=random.randint(4, min(6, len(ctx["products"]))))

    cards_html = ""
    for name, price, rating in products:
        cards_html += f'''
        <div class="grid-card" data-gui="card">
            <div class="grid-img" data-gui="image_placeholder"></div>
            <span class="grid-title" data-gui="label_text">{name}</span>
            <span class="grid-price" data-gui="label_text">{price}</span>
            <span class="grid-rating">{rating}</span>
            <div class="grid-actions">
                <button class="btn-sm" data-gui="button">Add to Cart</button>
                <button class="icon-btn" data-gui="icon_button">♡</button>
            </div>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <select data-gui="dropdown"><option>Sort by: Popular</option></select>
                    <select data-gui="dropdown"><option>Price: Any</option></select>
                </div>
            </div>
            <div class="search-bar">
                <input type="text" data-gui="text_input" placeholder="{ctx["search"]}">
            </div>
            <div class="content-grid">{cards_html}</div>
        </main>
    </div>'''


def _layout_login(theme: Theme) -> str:
    """Login form — centered card, realistic fields."""
    ctx = random.choice([APP_CONTEXTS["login"], APP_CONTEXTS["signup"]])
    heading = random.choice(ctx["headings"])
    fields_html = ""
    for label, ftype, placeholder in ctx["fields"]:
        fields_html += f'''
        <div class="field">
            <label data-gui="label_text">{label}</label>
            <input type="{ftype}" data-gui="text_input" placeholder="{placeholder}">
        </div>'''

    check_html = ""
    if "remember" in ctx:
        check_html = f'''
        <div class="check-row">
            <input type="checkbox" data-gui="checkbox">
            <label data-gui="label_text">{ctx["remember"]}</label>
        </div>'''
    elif "terms" in ctx:
        check_html = f'''
        <div class="check-row">
            <input type="checkbox" data-gui="checkbox">
            <label data-gui="label_text">{ctx["terms"]}</label>
        </div>'''

    # Optional radio group (e.g., account type)
    radio_html = ""
    if "radio_group" in ctx and random.random() > 0.4:
        rg_label, rg_options = ctx["radio_group"]
        radios = "".join(
            f'<label class="radio-label"><input type="radio" data-gui="radio_button" name="acct"{" checked" if j == 0 else ""}> {opt}</label>'
            for j, opt in enumerate(rg_options)
        )
        radio_html = f'''<div class="field">
            <label data-gui="label_text">{rg_label}</label>
            <div class="radio-group">{radios}</div>
        </div>'''

    submit = random.choice(ctx["submit"])
    link = random.choice(ctx["link"])

    return f'''
    <div class="page form-page">
        <div class="form-card" data-gui="card">
            <h1 data-gui="heading">{heading}</h1>
            {fields_html}
            {radio_html}
            {check_html}
            <button class="btn-primary" data-gui="button">{submit}</button>
            <a href="#" data-gui="link">{link}</a>
        </div>
    </div>'''


def _layout_profile(theme: Theme) -> str:
    """Profile/account edit form with sidebar."""
    ctx = APP_CONTEXTS["profile"]
    fields = random.sample(ctx["fields"], k=random.randint(3, min(5, len(ctx["fields"]))))
    fields_html = ""
    for label, ftype, placeholder in fields:
        fields_html += f'''
        <div class="field">
            <label data-gui="label_text">{label}</label>
            <input type="{ftype}" data-gui="text_input" placeholder="{placeholder}">
        </div>'''

    return f'''
    <div class="page app-page">
        <aside class="sidebar" data-gui="navigation_bar">
            <div class="sidebar-brand" data-gui="heading">{ctx["app_name"]}</div>
            <nav class="sidebar-nav">
                <a href="#" class="active" data-gui="link">Profile</a>
                <a href="#" data-gui="link">Security</a>
                <a href="#" data-gui="link">Billing</a>
                <a href="#" data-gui="link">Notifications</a>
            </nav>
        </aside>
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
            </div>
            <div class="profile-form" data-gui="card">
                <div class="avatar-row">
                    <div class="avatar" data-gui="image_placeholder"></div>
                    <button class="btn" data-gui="button">Change Photo</button>
                </div>
                {fields_html}
                <div class="field">
                    <label data-gui="label_text">Bio</label>
                    <textarea data-gui="textarea" rows="3" placeholder="{ctx["bio_placeholder"]}"></textarea>
                </div>
                <div class="actions">
                    <button class="btn-primary" data-gui="button">Save Changes</button>
                    <button class="btn-secondary" data-gui="button">Cancel</button>
                </div>
            </div>
        </main>
    </div>'''


def _layout_chat(theme: Theme) -> str:
    """Chat/messaging app with sidebar channels and message list."""
    ctx = APP_CONTEXTS["chat"]
    messages = random.sample(ctx["items"], k=random.randint(4, min(6, len(ctx["items"]))))
    msgs_html = ""
    for text, meta in messages:
        msgs_html += f'''
        <div class="chat-msg">
            <div class="chat-avatar" data-gui="image_placeholder"></div>
            <div class="chat-body">
                <span class="chat-meta" data-gui="label_text">{meta}</span>
                <p class="chat-text">{text}</p>
            </div>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content chat-main">
            <div class="toolbar">
                <h1 data-gui="heading"># {random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <button class="icon-btn" data-gui="icon_button">📌</button>
                    <button class="icon-btn" data-gui="icon_button">⚙</button>
                </div>
            </div>
            <div class="chat-messages">{msgs_html}</div>
            <div class="chat-input-bar">
                <textarea data-gui="textarea" placeholder="Type a message..." rows="2"></textarea>
                <button class="icon-btn" data-gui="icon_button">📎</button>
                <button class="btn-primary" data-gui="button">Send</button>
            </div>
        </main>
    </div>'''


def _layout_dialog(theme: Theme) -> str:
    """Modal dialog over a dimmed app background."""
    dialog_types = [
        {
            "title": "Delete Project?",
            "body": "This will permanently delete \"My Project\" and all its files. This action cannot be undone.",
            "confirm": "Delete",
            "cancel": "Cancel",
        },
        {
            "title": "Unsaved Changes",
            "body": "You have unsaved changes. Do you want to save before leaving?",
            "confirm": "Save",
            "cancel": "Don't Save",
        },
        {
            "title": "Share Document",
            "body": "Enter an email address to share this document with.",
            "confirm": "Share",
            "cancel": "Cancel",
            "input": True,
        },
        {
            "title": "Export Data",
            "body": "Choose a format for your data export.",
            "confirm": "Export",
            "cancel": "Cancel",
            "dropdown": True,
        },
        {
            "title": "Report Issue",
            "body": "Describe the problem you encountered.",
            "confirm": "Submit",
            "cancel": "Cancel",
            "textarea": True,
        },
        {
            "title": "Rename File",
            "body": "Enter a new name for this file.",
            "confirm": "Rename",
            "cancel": "Cancel",
            "input": True,
        },
        {
            "title": "Leave Feedback",
            "body": "How would you rate your experience?",
            "confirm": "Send",
            "cancel": "Skip",
            "radio": ["Excellent", "Good", "Fair", "Poor"],
        },
    ]
    dlg = random.choice(dialog_types)

    extra_html = ""
    if dlg.get("input"):
        extra_html = '<input type="email" data-gui="text_input" placeholder="colleague@company.com">'
    elif dlg.get("dropdown"):
        extra_html = '<select data-gui="dropdown"><option>CSV</option></select>'
    elif dlg.get("textarea"):
        extra_html = '<textarea data-gui="textarea" placeholder="Describe the issue..." rows="3"></textarea>'
    elif dlg.get("radio"):
        radios = "".join(
            f'<label class="radio-label"><input type="radio" data-gui="radio_button" name="rating"{" checked" if j == 0 else ""}> {opt}</label>'
            for j, opt in enumerate(dlg["radio"])
        )
        extra_html = f'<div class="radio-group">{radios}</div>'

    return f'''
    <div class="page dialog-page">
        <div class="backdrop"></div>
        <div class="modal" data-gui="dialog">
            <h2 data-gui="heading">{dlg["title"]}</h2>
            <p data-gui="label_text">{dlg["body"]}</p>
            {extra_html}
            <div class="modal-actions">
                <button class="btn-secondary" data-gui="button">{dlg["cancel"]}</button>
                <button class="btn-primary" data-gui="button">{dlg["confirm"]}</button>
            </div>
        </div>
    </div>'''


def _dialog_overlay() -> str:
    """Generate a dialog overlay to composite on top of another layout."""
    overlays = [
        ("Save Changes?", "You have unsaved changes.", "Save", "Discard"),
        ("Confirm Action", "Are you sure you want to proceed?", "OK", "Cancel"),
        ("Session Expired", "Please log in again to continue.", "Log In", "Close"),
        ("Update Available", "A new version is ready to install.", "Update", "Later"),
    ]
    title, body, confirm, cancel = random.choice(overlays)
    return f'''
    <div class="backdrop" style="position:fixed;inset:0;background:rgba(0,0,0,0.4);z-index:1000;"></div>
    <div class="modal" data-gui="dialog" style="position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);z-index:1001;min-width:300px;">
        <h2 data-gui="heading">{title}</h2>
        <p data-gui="label_text">{body}</p>
        <div class="modal-actions">
            <button class="btn-secondary" data-gui="button">{cancel}</button>
            <button class="btn-primary" data-gui="button">{confirm}</button>
        </div>
    </div>'''


def _layout_files(theme: Theme) -> str:
    """File manager with sidebar and file list."""
    ctx = APP_CONTEXTS["files"]
    items = random.sample(ctx["items"], k=random.randint(4, min(6, len(ctx["items"]))))
    items_html = ""
    for name, meta in items:
        items_html += f'''
        <div class="list-item" data-gui="card">
            <input type="checkbox" data-gui="checkbox">
            <div class="item-content">
                <span class="item-title" data-gui="label_text">{name}</span>
                <span class="item-subtitle">{meta}</span>
            </div>
            <button class="icon-btn" data-gui="icon_button">↓</button>
            <button class="icon-btn" data-gui="icon_button">⋮</button>
        </div>'''

    return f'''
    <div class="page app-page">
        {_build_sidebar(ctx, theme)}
        <main class="main-content">
            <div class="toolbar">
                <h1 data-gui="heading">{random.choice(ctx["headings"])}</h1>
                <div class="toolbar-actions">
                    <button class="btn-primary" data-gui="button">Upload</button>
                    <button class="btn" data-gui="button">New Folder</button>
                </div>
            </div>
            <div class="search-bar">
                <input type="text" data-gui="text_input" placeholder="{ctx["search"]}">
                <select data-gui="dropdown"><option>All Files</option></select>
            </div>
            <div class="list-items">{items_html}</div>
            <div class="storage-bar">
                <div class="progress-track" data-gui="progress_bar"></div>
                <span data-gui="label_text">{random.randint(30,80)}% of 15 GB used</span>
            </div>
        </main>
    </div>'''


def _layout_compose(theme: Theme) -> str:
    """Email/message compose view with textarea and formatting toolbar."""
    compose_types = [
        {"heading": "New Message", "to_label": "To", "subject_label": "Subject",
         "placeholder": "Write your message...", "send": "Send", "save": "Save Draft"},
        {"heading": "New Post", "to_label": "Category", "subject_label": "Title",
         "placeholder": "Write your post content...", "send": "Publish", "save": "Save Draft"},
        {"heading": "New Note", "to_label": "Notebook", "subject_label": "Title",
         "placeholder": "Start writing...", "send": "Save", "save": "Discard"},
    ]
    ctx = random.choice(compose_types)
    return f'''
    <div class="page form-page">
        <div class="form-card" data-gui="card" style="width:500px">
            <h1 data-gui="heading">{ctx["heading"]}</h1>
            <div class="field">
                <label data-gui="label_text">{ctx["to_label"]}</label>
                <input type="text" data-gui="text_input" placeholder="recipient@example.com">
            </div>
            <div class="field">
                <label data-gui="label_text">{ctx["subject_label"]}</label>
                <input type="text" data-gui="text_input" placeholder="Enter subject...">
            </div>
            <div style="display:flex;gap:4px;margin-bottom:8px">
                <button class="icon-btn" data-gui="icon_button">B</button>
                <button class="icon-btn" data-gui="icon_button">I</button>
                <button class="icon-btn" data-gui="icon_button">U</button>
                <button class="icon-btn" data-gui="icon_button">🔗</button>
            </div>
            <textarea data-gui="textarea" rows="6" placeholder="{ctx["placeholder"]}"></textarea>
            <div class="actions">
                <button class="btn-primary" data-gui="button">{ctx["send"]}</button>
                <button class="btn-secondary" data-gui="button">{ctx["save"]}</button>
            </div>
        </div>
    </div>'''


def _layout_survey(theme: Theme) -> str:
    """Survey/feedback form with radio groups, sliders, and textareas."""
    questions = [
        ("Overall satisfaction", "radio", ["Very Satisfied", "Satisfied", "Neutral", "Dissatisfied"]),
        ("How likely to recommend?", "slider", None),
        ("Ease of use", "radio", ["Excellent", "Good", "Average", "Poor"]),
        ("Performance rating", "slider", None),
        ("Feature quality", "radio", ["Outstanding", "Good", "Fair", "Needs Work"]),
        ("Additional comments", "textarea", None),
    ]
    selected = random.sample(questions, k=random.randint(3, 5))
    fields_html = ""
    for label, qtype, options in selected:
        if qtype == "radio":
            radios = "".join(
                f'<label class="radio-label"><input type="radio" data-gui="radio_button" name="{label}"{" checked" if j == 0 else ""}> {opt}</label>'
                for j, opt in enumerate(options)
            )
            fields_html += f'''
            <div class="field">
                <label data-gui="label_text">{label}</label>
                <div class="radio-group" style="flex-direction:column;align-items:flex-start">{radios}</div>
            </div>'''
        elif qtype == "slider":
            fields_html += f'''
            <div class="field">
                <label data-gui="label_text">{label}</label>
                <div style="display:flex;align-items:center;gap:8px">
                    <span>1</span>
                    <input type="range" data-gui="slider" min="1" max="10" value="{random.randint(3,8)}">
                    <span>10</span>
                </div>
            </div>'''
        elif qtype == "textarea":
            fields_html += f'''
            <div class="field">
                <label data-gui="label_text">{label}</label>
                <textarea data-gui="textarea" rows="3" placeholder="Your thoughts..."></textarea>
            </div>'''

    return f'''
    <div class="page form-page">
        <div class="form-card" data-gui="card" style="width:480px">
            <h1 data-gui="heading">{random.choice(["Feedback", "Survey", "Rate Your Experience"])}</h1>
            <p data-gui="label_text">Help us improve by answering a few questions.</p>
            {fields_html}
            <div class="actions">
                <button class="btn-primary" data-gui="button">Submit</button>
                <button class="btn-secondary" data-gui="button">Skip</button>
            </div>
        </div>
    </div>'''


LAYOUTS = {
    "email": (_layout_email, 3),
    "tasks": (_layout_tasks, 3),
    "dashboard": (_layout_dashboard, 3),
    "settings": (_layout_settings, 4),
    "shop": (_layout_shop, 2),
    "login": (_layout_login, 2),
    "profile": (_layout_profile, 2),
    "chat": (_layout_chat, 2),
    "dialog": (_layout_dialog, 3),
    "files": (_layout_files, 2),
    "compose": (_layout_compose, 2),
    "survey": (_layout_survey, 3),
}


# ── CSS Styles ────────────────────────────────────────────────────────────────

def _build_css(theme: Theme) -> str:
    """Generate CSS for the layouts using the theme with randomized variation."""
    glass_extra = ""
    if theme.is_glass:
        glass_extra = """
        .sidebar, .stat-card, .settings-section, .list-item, .grid-card, .modal,
        .profile-form, .chart-placeholder, .form-card {
            backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
            background: rgba(255,255,255,0.08) !important;
            border: 1px solid rgba(255,255,255,0.15);
        }"""

    # Randomize visual parameters for variety
    base_font = random.choice([13, 14, 15])
    label_font = random.choice([11, 12, 13])
    input_padding_v = random.randint(7, 12)
    input_padding_h = random.randint(10, 16)
    input_radius = random.randint(4, 8)
    btn_padding_v = random.randint(8, 14)
    btn_padding_h = random.randint(14, 24)
    btn_radius = random.randint(4, 10)
    card_padding = random.randint(12, 24)
    checkbox_size = random.randint(16, 24)
    gap_size = random.randint(8, 16)

    return f"""
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    html, body {{ width: 800px; height: 600px; overflow: hidden;
        background: {theme.bg_color}; color: {theme.text_color};
        font-family: {theme.font_family}; font-size: {base_font}px; }}

    .page {{ width: 100%; height: 100%; display: flex; flex-direction: column; gap: {gap_size}px; }}

    /* App layout: sidebar + main */
    .app-page {{ flex-direction: row; gap: 0; }}
    .sidebar {{ width: {random.randint(180, 220)}px; background: {theme.surface_color};
        border-right: 1px solid {theme.surface_border}; display: flex; flex-direction: column;
        padding: {card_padding - 4}px 0; flex-shrink: 0; }}
    .sidebar-brand {{ font-weight: 700; font-size: 15px; padding: 4px {card_padding}px 12px; }}
    .sidebar-nav {{ display: flex; flex-direction: column; gap: 2px; padding: 0 8px; }}
    .sidebar-nav a {{ display: block; padding: 6px 12px; border-radius: 6px;
        color: {theme.text_color}; text-decoration: none; font-size: {base_font - 1}px; }}
    .sidebar-nav a.active {{ background: {theme.primary_color}; color: #fff; }}
    .sidebar-nav a:not(.active):hover {{ background: {theme.bg_color}; }}
    .main-content {{ flex: 1; display: flex; flex-direction: column; gap: {gap_size}px;
        padding: {card_padding}px; overflow: hidden; }}
    .toolbar {{ display: flex; align-items: center; justify-content: space-between; }}
    .toolbar h1 {{ font-size: 18px; font-weight: 600; }}
    .toolbar-actions {{ display: flex; align-items: center; gap: 8px; }}

    /* Form (centered, no sidebar) */
    .form-page {{ align-items: center; justify-content: center; padding: {theme.spacing}px; }}
    .form-card {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding + 8}px; width: {random.randint(340, 400)}px; display: flex; flex-direction: column; gap: {gap_size}px;
        box-shadow: {theme.shadow}; }}
    .field {{ display: flex; flex-direction: column; gap: 4px; }}
    .field label {{ font-size: {label_font}px; color: {theme.secondary_color}; }}
    .field input, .field textarea {{ background: {theme.bg_color}; border: 1px solid {theme.surface_border};
        border-radius: {input_radius}px; padding: {input_padding_v}px {input_padding_h}px; color: {theme.text_color}; font-size: {base_font}px; }}
    .check-row {{ display: flex; align-items: center; gap: 8px; }}
    .check-row input[type="checkbox"] {{ width: {checkbox_size}px; height: {checkbox_size}px; }}

    /* Buttons */
    .btn-primary {{ background: {theme.primary_color}; color: #fff; border: none;
        border-radius: {btn_radius}px; padding: {btn_padding_v}px {btn_padding_h}px; font-size: {base_font}px; font-weight: 500; cursor: pointer; }}
    .btn-secondary {{ background: transparent; color: {theme.text_color};
        border: 1px solid {theme.surface_border}; border-radius: {btn_radius}px; padding: {btn_padding_v}px {btn_padding_h}px; font-size: {base_font}px; }}
    .btn {{ background: {theme.surface_color}; color: {theme.text_color};
        border: 1px solid {theme.surface_border}; border-radius: {btn_radius}px; padding: {btn_padding_v - 2}px {btn_padding_h - 2}px; font-size: {base_font - 1}px; }}
    .btn-sm {{ background: {theme.primary_color}; color: #fff; border: none;
        border-radius: {btn_radius - 2}px; padding: 4px 10px; font-size: 11px; }}
    .icon-btn {{ background: transparent; border: none; color: {theme.secondary_color};
        font-size: 18px; cursor: pointer; width: 32px; height: 32px;
        display: flex; align-items: center; justify-content: center; }}

    /* Stat cards + charts */
    .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: {gap_size}px; }}
    .stat-card {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding}px; display: flex; flex-direction: column; gap: 6px;
        border: 1px solid {theme.surface_border}; }}
    .stat-label {{ font-size: {label_font}px; color: {theme.secondary_color}; }}
    .stat-value {{ font-size: 22px; font-weight: 700; }}
    .stat-change {{ font-size: {label_font}px; }}
    .stat-bar {{ height: 4px; background: {theme.bg_color}; border-radius: 2px; position: relative; }}
    .stat-bar::after {{ content: ''; position: absolute; left: 0; top: 0; height: 100%;
        width: {random.randint(20,90)}%; background: {theme.primary_color}; border-radius: 2px; }}
    .chart-placeholder {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding}px; flex: 1; display: flex; flex-direction: column; gap: 8px;
        border: 1px solid {theme.surface_border}; }}
    .chart-area {{ flex: 1; background: {theme.bg_color}; border-radius: 4px; min-height: 80px; }}
    .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}

    /* Settings */
    .settings-section {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding}px; display: flex; flex-direction: column; gap: {gap_size}px;
        border: 1px solid {theme.surface_border}; }}
    .setting-row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 4px 0; }}
    .toggle {{ width: 40px; height: 22px; border-radius: 11px; background: {theme.primary_color};
        position: relative; flex-shrink: 0; }}
    .toggle::after {{ content: ''; position: absolute; top: 2px; left: 20px;
        width: 18px; height: 18px; border-radius: 50%; background: white; }}
    select {{ background: {theme.surface_color}; border: 1px solid {theme.surface_border};
        border-radius: {input_radius}px; padding: {input_padding_v - 2}px {input_padding_h - 2}px;
        color: {theme.text_color}; font-size: {base_font - 1}px; min-width: 120px; }}
    input[type="range"] {{ width: 120px; accent-color: {theme.primary_color}; }}
    input[type="checkbox"] {{ appearance: none; width: {checkbox_size}px; height: {checkbox_size}px;
        border: 2px solid {theme.surface_border}; border-radius: 3px;
        accent-color: {theme.primary_color}; flex-shrink: 0; background: {theme.surface_color}; }}
    input[type="checkbox"]:checked {{ background: {theme.primary_color}; border-color: {theme.primary_color}; }}
    input[type="radio"] {{ appearance: none; width: {checkbox_size}px; height: {checkbox_size}px;
        border: 2px solid {theme.surface_border}; border-radius: 50%;
        accent-color: {theme.primary_color}; flex-shrink: 0; background: {theme.surface_color}; }}
    input[type="radio"]:checked {{ border-color: {theme.primary_color};
        background: radial-gradient(circle, {theme.primary_color} 40%, {theme.surface_color} 45%); }}
    .radio-group {{ display: flex; gap: 12px; align-items: center; }}
    .radio-label {{ display: flex; align-items: center; gap: 4px; font-size: {base_font - 1}px;
        color: {theme.text_color}; cursor: pointer; }}

    /* List */
    .search-bar {{ display: flex; gap: 8px; }}
    .search-bar input {{ flex: 1; background: {theme.surface_color}; border: 1px solid {theme.surface_border};
        border-radius: {input_radius}px; padding: {input_padding_v}px {input_padding_h}px; color: {theme.text_color}; }}
    .list-items {{ display: flex; flex-direction: column; gap: 4px; flex: 1; overflow: hidden; }}
    .list-item {{ display: flex; align-items: center; gap: 12px; padding: 10px 12px;
        background: {theme.surface_color}; border-radius: {theme.border_radius};
        border: 1px solid {theme.surface_border}; }}
    .item-content {{ flex: 1; display: flex; flex-direction: column; gap: 2px; }}
    .item-title {{ font-size: {base_font - 1}px; font-weight: 500; }}
    .item-subtitle {{ font-size: {label_font}px; color: {theme.secondary_color}; }}
    .list-footer {{ display: flex; align-items: center; justify-content: space-between; padding-top: 4px; }}

    /* Grid */
    .content-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
        gap: {gap_size}px; flex: 1; overflow: hidden; }}
    .grid-card {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: 8px; display: flex; flex-direction: column; gap: 6px;
        border: 1px solid {theme.surface_border}; }}
    .grid-img {{ width: 100%; aspect-ratio: 4/3; background: {theme.bg_color}; border-radius: 4px; }}
    .grid-title {{ font-size: {base_font - 2}px; font-weight: 500; }}
    .grid-price {{ font-size: {base_font}px; font-weight: 700; }}
    .grid-rating {{ font-size: {label_font}px; color: {theme.secondary_color}; }}
    .grid-actions {{ display: flex; align-items: center; gap: 4px; }}

    /* Chat */
    .chat-main {{ justify-content: stretch; }}
    .chat-messages {{ flex: 1; display: flex; flex-direction: column; gap: 12px; overflow: hidden; }}
    .chat-msg {{ display: flex; gap: 10px; }}
    .chat-avatar {{ width: 32px; height: 32px; border-radius: 50%; background: {theme.primary_color}; flex-shrink: 0; }}
    .chat-body {{ display: flex; flex-direction: column; gap: 2px; }}
    .chat-meta {{ font-size: {label_font}px; color: {theme.secondary_color}; font-weight: 500; }}
    .chat-text {{ font-size: {base_font}px; }}
    .chat-input-bar {{ display: flex; align-items: center; gap: 8px; padding-top: 8px;
        border-top: 1px solid {theme.surface_border}; }}
    .chat-input-bar input {{ flex: 1; background: {theme.surface_color}; border: 1px solid {theme.surface_border};
        border-radius: {input_radius}px; padding: {input_padding_v}px {input_padding_h}px; color: {theme.text_color}; }}

    /* Profile */
    .profile-form {{ background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding}px; display: flex; flex-direction: column; gap: {gap_size}px;
        border: 1px solid {theme.surface_border}; }}
    .avatar-row {{ display: flex; align-items: center; gap: 16px; }}
    .avatar {{ width: 64px; height: 64px; border-radius: 50%; background: {theme.primary_color}; flex-shrink: 0; }}

    /* Storage bar */
    .storage-bar {{ display: flex; align-items: center; gap: 10px; padding-top: 4px; }}
    .progress-track {{ height: 8px; background: {theme.bg_color}; border-radius: 4px;
        position: relative; flex: 1; }}
    .progress-track::after {{ content: ''; position: absolute; left: 0; top: 0; height: 100%;
        width: {random.randint(30,80)}%; background: {theme.primary_color}; border-radius: 4px; }}

    /* Dialog */
    .dialog-page {{ position: relative; padding: 0; }}
    .backdrop {{ position: absolute; inset: 0; background: rgba(0,0,0,0.5); }}
    .modal {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
        background: {theme.surface_color}; border-radius: {theme.border_radius};
        padding: {card_padding + 4}px; min-width: 340px; display: flex; flex-direction: column; gap: {gap_size}px;
        box-shadow: {theme.shadow}; z-index: 10; }}
    .modal-actions {{ display: flex; gap: 8px; justify-content: flex-end; }}

    /* Links */
    a {{ color: {theme.primary_color}; font-size: {base_font - 1}px; }}

    {glass_extra}
    """


# ── Generator ─────────────────────────────────────────────────────────────────

class BrowserGenerator:
    """Generates GUI scenes using browser-native layouts."""

    def __init__(self, output_dir: str = "datasets/gui/images/train",
                 image_size: tuple = (800, 600)):
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self._page_count = 0
        self._playwright = None
        self._browser = None
        self._page = None

    def start(self):
        """Start headless browser."""
        from playwright.sync_api import sync_playwright
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
        )
        self._page = self._browser.new_page(
            viewport={"width": self.image_size[0], "height": self.image_size[1]}
        )

    def stop(self):
        """Close browser."""
        if self._page:
            self._page.close()
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def generate_scene(self, theme_name: Optional[str] = None,
                       layout_name: Optional[str] = None) -> GenerateResult:
        """Generate a single scene with browser-native layout."""
        if not self._browser:
            self.start()

        self._page_count += 1

        # Pick theme
        if theme_name is None:
            theme_name = random.choice(get_all_theme_names())
        theme = get_theme(theme_name)

        # Pick layout
        if layout_name is None:
            weighted = []
            for name, (fn, weight) in LAYOUTS.items():
                weighted.extend([name] * weight)
            layout_name = random.choice(weighted)

        layout_fn, _ = LAYOUTS[layout_name]
        body_html = layout_fn(theme)

        # 15% chance to overlay a dialog on non-dialog layouts
        if layout_name != "dialog" and random.random() < 0.15:
            body_html += _dialog_overlay()

        css = _build_css(theme)

        # Full HTML document
        html = f"""<!DOCTYPE html>
<html><head><style>{css}</style></head>
<body>{body_html}</body></html>"""

        # Render in-memory (no temp file, no network wait)
        self._page.set_content(html, wait_until="domcontentloaded")

        # Screenshot
        self.output_dir.mkdir(parents=True, exist_ok=True)
        img_name = f"scene_{self._page_count:06d}.png"
        image_path = str(self.output_dir / img_name)
        self._page.screenshot(path=image_path, full_page=False)

        # Extract bounding boxes from all data-gui elements
        annotations = self._extract_bboxes()

        return GenerateResult(
            image_path=image_path,
            annotations=annotations,
            theme_name=theme_name,
            layout_name=layout_name,
        )

    def _extract_bboxes(self) -> List[Annotation]:
        """Extract bounding boxes from all elements with data-gui attribute."""
        bboxes = self._page.evaluate("""() => {
            const elements = document.querySelectorAll('[data-gui]');
            const results = [];
            const vw = window.innerWidth;
            const vh = window.innerHeight;
            for (const el of elements) {
                const rect = el.getBoundingClientRect();
                // Skip elements outside viewport or too small
                if (rect.width < 4 || rect.height < 4) continue;
                if (rect.right < 0 || rect.bottom < 0) continue;
                if (rect.left > vw || rect.top > vh) continue;
                // Clip to viewport
                const x = Math.max(0, rect.left);
                const y = Math.max(0, rect.top);
                const w = Math.min(rect.right, vw) - x;
                const h = Math.min(rect.bottom, vh) - y;
                if (w < 4 || h < 4) continue;
                results.push({
                    class_name: el.getAttribute('data-gui'),
                    x: x, y: y, width: w, height: h
                });
            }
            return results;
        }""")

        annotations = []
        for bbox in bboxes:
            class_name = bbox["class_name"]
            class_id = CLASS_ID_MAP.get(class_name)
            if class_id is None:
                continue
            annotations.append(Annotation(
                class_name=class_name,
                class_id=class_id,
                x=bbox["x"],
                y=bbox["y"],
                width=bbox["width"],
                height=bbox["height"],
            ))

        return annotations
