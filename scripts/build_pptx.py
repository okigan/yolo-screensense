"""Generate native editable PPTX from slide content."""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import os

# Dark theme colors
BG_COLOR = RGBColor(0x1A, 0x1A, 0x2E)
TITLE_COLOR = RGBColor(0xE9, 0x45, 0x60)
SUBTITLE_COLOR = RGBColor(0x53, 0xD8, 0xFB)
HEADING_COLOR = RGBColor(0xF8, 0xC5, 0x55)
TEXT_COLOR = RGBColor(0xEA, 0xEA, 0xEA)
ACCENT_COLOR = RGBColor(0x53, 0xD8, 0xFB)
TABLE_HEADER_BG = RGBColor(0x0F, 0x34, 0x60)
TABLE_CELL_BG = RGBColor(0x16, 0x21, 0x3E)

DOCS_DIR = os.path.join(os.path.dirname(__file__), '..', 'docs')


def set_slide_bg(slide, color=BG_COLOR):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_subtitle(slide, title, subtitle, notes=None):
    set_slide_bg(slide)
    tf = slide.shapes.title.text_frame
    tf.text = title
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.color.rgb = TITLE_COLOR
            r.font.size = Pt(40)
            r.font.bold = True

    if slide.placeholders[1]:
        tf2 = slide.placeholders[1].text_frame
        tf2.text = subtitle
        for p in tf2.paragraphs:
            for r in p.runs:
                r.font.color.rgb = SUBTITLE_COLOR
                r.font.size = Pt(20)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def add_content_slide(prs, title, bullets, subtitle=None, notes=None):
    layout = prs.slide_layouts[1]  # Title and Content
    slide = prs.slides.add_slide(layout)
    set_slide_bg(slide)

    # Title
    tf = slide.shapes.title.text_frame
    tf.text = title
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.color.rgb = SUBTITLE_COLOR
            r.font.size = Pt(28)
            r.font.bold = True

    # Content
    body = slide.placeholders[1].text_frame
    body.clear()

    if subtitle:
        p = body.paragraphs[0]
        p.text = subtitle
        p.font.color.rgb = HEADING_COLOR
        p.font.size = Pt(22)
        p.font.bold = True
        p.space_after = Pt(12)

    for i, bullet in enumerate(bullets):
        if i == 0 and subtitle:
            p = body.add_paragraph()
        elif i == 0 and not subtitle:
            p = body.paragraphs[0]
        else:
            p = body.add_paragraph()
        p.text = bullet
        p.font.color.rgb = TEXT_COLOR
        p.font.size = Pt(16)
        p.space_after = Pt(6)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes

    return slide


def add_table_slide(prs, title, headers, rows, subtitle=None, notes=None):
    layout = prs.slide_layouts[5]  # Blank
    slide = prs.slides.add_slide(layout)
    set_slide_bg(slide)

    # Title
    left = Inches(0.5)
    top = Inches(0.3)
    txBox = slide.shapes.add_textbox(left, top, Inches(9), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.color.rgb = SUBTITLE_COLOR
    p.font.size = Pt(28)
    p.font.bold = True

    # Subtitle
    y_offset = Inches(1.0)
    if subtitle:
        txBox2 = slide.shapes.add_textbox(left, y_offset, Inches(9), Inches(0.6))
        tf2 = txBox2.text_frame
        p2 = tf2.paragraphs[0]
        p2.text = subtitle
        p2.font.color.rgb = HEADING_COLOR
        p2.font.size = Pt(20)
        p2.font.bold = True
        y_offset = Inches(1.6)

    # Table
    cols = len(headers)
    table_rows = len(rows) + 1
    tbl = slide.shapes.add_table(
        table_rows, cols, left, y_offset, Inches(9), Inches(0.4 * table_rows)
    ).table

    # Header
    for i, h in enumerate(headers):
        cell = tbl.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = TABLE_HEADER_BG
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.color.rgb = ACCENT_COLOR
                r.font.size = Pt(14)
                r.font.bold = True

    # Data
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = TABLE_CELL_BG
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.color.rgb = TEXT_COLOR
                    r.font.size = Pt(13)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes

    return slide


def add_image_slide(prs, title, image_path, bullets=None, notes=None):
    layout = prs.slide_layouts[5]  # Blank
    slide = prs.slides.add_slide(layout)
    set_slide_bg(slide)

    # Title
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.color.rgb = SUBTITLE_COLOR
    p.font.size = Pt(28)
    p.font.bold = True

    # Image — preserve aspect ratio, fit within available area
    img_path = os.path.join(DOCS_DIR, image_path)
    if os.path.exists(img_path):
        from PIL import Image as PILImage
        with PILImage.open(img_path) as im:
            img_w, img_h = im.size
        max_w = Inches(8)
        max_h = Inches(4)
        aspect = img_w / img_h
        # Fit within max_w x max_h preserving aspect ratio
        if img_w / img_h > max_w / max_h:
            w = max_w
            h = int(max_w / aspect)
        else:
            h = max_h
            w = int(max_h * aspect)
        left = Inches(0.5) + (Inches(9) - w) // 2  # center horizontally
        slide.shapes.add_picture(img_path, left, Inches(1.2), w, h)

    # Bullets below image
    if bullets:
        txBox2 = slide.shapes.add_textbox(Inches(0.5), Inches(5.5), Inches(9), Inches(2))
        tf2 = txBox2.text_frame
        for i, b in enumerate(bullets):
            p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
            p.text = b
            p.font.color.rgb = TEXT_COLOR
            p.font.size = Pt(14)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes

    return slide


def build():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    # --- Slide 1: Title ---
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    set_slide_bg(slide)
    add_title_subtitle(
        slide,
        "ScreenSense",
        "Real-Time GUI Element Detection\nfor Computer Use Automation\n\n"
        "YOLO26 MLX Build Challenge — Enterprise Track",
        notes="Hi, I'm presenting ScreenSense — a real-time GUI element detection "
              "framework built with YOLO26 MLX for the Enterprise track."
    )

    # --- Slide 2: The Problem ---
    add_content_slide(prs,
        "The Problem",
        [
            "Computer Use Agents (Claude, GPT-4V) need to identify clickable elements",
            "UI Testing Automation requires element localization without DOM access",
            "Accessibility Auditing needs real-time control identification",
            "RPA (Robotic Process Automation) breaks when selectors change",
            "",
            "Current approaches rely on DOM/accessibility trees — unavailable in many contexts.",
            "Cloud-based vision APIs add latency and privacy risk.",
            "",
            "What if we could just look at the screen — locally, in real-time, on-device?",
        ],
        subtitle="Machines Need Eyes for GUIs",
        notes="The problem we're solving is straightforward. Every computer use agent needs "
              "to find buttons, checkboxes, text inputs on screen. Today they use DOM selectors "
              "or accessibility APIs — but those break constantly. What if we could just look at "
              "the screen like a human does?"
    )

    # --- Slide 3: The Solution ---
    add_image_slide(prs,
        "The Solution: On-Device GUI Element Detection",
        "diagrams/solution.png",
        bullets=[
            "Runs 100% on-device — no cloud, no latency, no privacy concerns",
            "Works on any application — no DOM access required",
            "17 GUI element classes covering all standard controls",
        ],
        notes="Our solution is ScreenSense — a YOLO26 medium model fine-tuned for GUI "
              "element detection. 84 megabytes, runs locally, detects 17 GUI element types."
    )

    # --- Slide 4: Element Classes ---
    add_table_slide(prs,
        "Supported Element Classes",
        ["Basic Controls", "Composite Components"],
        [
            ["button", "label_text"],
            ["text_input", "heading"],
            ["textarea", "link"],
            ["checkbox", "image_placeholder"],
            ["radio_button", "icon_button"],
            ["dropdown", "progress_bar"],
            ["slider", "card"],
            ["toggle_switch", "dialog"],
            ["", "navigation_bar"],
        ],
        subtitle="17 GUI Element Types",
        notes="We detect 17 element types — buttons, text inputs, checkboxes, radio buttons, "
              "dropdowns, sliders, toggles, headings, labels, links, cards, dialogs, and nav bars."
    )

    # --- Slide 5: Synthetic Data Pipeline ---
    add_image_slide(prs,
        "Synthetic Data Pipeline",
        "diagrams/pipeline.png",
        bullets=[
            "Zero manual annotation — labels extracted from DOM after render",
            "8 visual themes — light, dark, glass, macOS variants",
            "6+ layout types — email, tasks, dashboard, settings, accounts, feedback",
            "2000 train + 200 val scenes generated in ~10 minutes",
        ],
        notes="We don't manually label anything. We render HTML in headless Chromium, "
              "then extract pixel-perfect bounding boxes using getBoundingClientRect."
    )

    # --- Slide 6: Training ---
    add_table_slide(prs,
        "Training on Apple Silicon",
        ["Parameter", "Value"],
        [
            ["Architecture", "YOLO26-Medium"],
            ["Parameters", "22M"],
            ["Training images", "2,000 synthetic"],
            ["Validation images", "200 synthetic"],
            ["Image size", "640×640"],
            ["Batch size", "8 (effective 64 via grad accum)"],
            ["Optimizer", "AdamW"],
            ["Hardware", "Apple M1 Max, 64GB"],
            ["Training time", "~7.5 hours (100 epochs)"],
        ],
        subtitle="From Scratch to Production in Hours",
        notes="Training runs entirely on a single MacBook Pro with M1 Max. "
              "No cloud GPUs, no CUDA — just one laptop and MLX."
    )

    # --- Slide 7: Results ---
    add_table_slide(prs,
        "Model Card — Results",
        ["Metric", "Value"],
        [
            ["mAP50", "0.903"],
            ["mAP50-95", "0.556"],
            ["Precision", "0.834"],
            ["Recall", "0.947"],
            ["Model size", "84 MB"],
            ["Inference", "~288ms/frame"],
            ["Classes", "17"],
        ],
        subtitle="Final Model Performance",
        notes="90.3% mAP at IoU 0.5, 83% precision, 95% recall. "
              "Runs at 3.5 FPS on M1 Max."
    )

    # --- Slide 8: Live Demo ---
    add_image_slide(prs,
        "Live Demo: Real-Time Detection",
        "diagrams/live_demo.png",
        bullets=[
            "Interactive region selection (drag to resize)",
            "Adjustable confidence threshold (up/down keys)",
            "Works on any window — email, browser, IDE, settings",
            "~3.5 FPS on M1 Max for live detection",
        ],
        notes="The model detects checkboxes, buttons, text labels in real-time. "
              "No special integration needed — it just looks at pixels."
    )

    # --- Slide 9: Enterprise Use Cases ---
    add_table_slide(prs,
        "Enterprise Use Cases",
        ["Use Case", "How ScreenSense Helps"],
        [
            ["UI Test Automation", "Visual regression — detect if buttons moved"],
            ["Computer Use Agents", "Provide grounding for LLM-based automation"],
            ["Accessibility Audit", "Verify all controls are visible & properly sized"],
            ["RPA Resilience", "Selector-free element location survives redesigns"],
            ["App Analytics", "Heatmap which controls users interact with"],
            ["Cross-Platform QA", "Same model works on macOS, Windows, web"],
        ],
        subtitle="Where This Solves Business Problems",
        notes="For enterprise, this solves visual regression, computer use grounding, "
              "accessibility auditing, and cross-platform QA."
    )

    # --- Slide 10: Easy Adaptation ---
    add_image_slide(prs,
        "Easy Adaptation",
        "diagrams/adaptation.png",
        bullets=[
            "Custom enterprise UI frameworks (Salesforce, SAP, etc.)",
            "Mobile app interfaces",
            "Game UIs / non-standard controls",
            "Industry-specific dashboards (SCADA, medical, etc.)",
            "Zero manual labeling for new domains",
        ],
        notes="Define your classes, create HTML templates, generate synthetic data "
              "in 10 minutes, train in 7.5 hours. No manual labeling ever."
    )

    # --- Slide 11: Architecture ---
    add_image_slide(prs,
        "Architecture Summary",
        "diagrams/architecture.png",
        bullets=[
            "Generator: Playwright + semantic HTML → pixel-perfect labels",
            "Trainer: MLX on Metal GPU, gradient accumulation, ModelEMA",
            "Predictor: Real-time screen capture with live visualization",
            "Full stack — all open source, all on-device",
        ],
        notes="Three components: Generator, Trainer, Predictor. Everything runs "
              "on a single MacBook."
    )

    # --- Slide 12: Why YOLO26 MLX ---
    add_table_slide(prs,
        "Why YOLO26 MLX",
        ["Feature", "Why It Matters"],
        [
            ["MLX native", "No PyTorch→CoreML conversion, direct Metal GPU"],
            ["Unified memory", "No CPU↔GPU copies on Apple Silicon"],
            ["Multiple scales", "nano→xlarge, pick speed vs accuracy"],
            ["Real-time capable", "288ms for medium, ~50ms for nano"],
            ["Open weights", "Full control, no API dependencies"],
        ],
        subtitle="The Right Model for On-Device GUI Detection",
        notes="YOLO26 MLX is native to Apple Silicon — no conversion layers, "
              "unified memory, multiple scales, fully open source."
    )

    # --- Slide 13: Summary ---
    add_content_slide(prs,
        "Summary & Next Steps",
        [
            "✓ End-to-end framework for GUI element detection",
            "✓ Synthetic data pipeline — zero manual labeling",
            "✓ YOLO26-Medium trained on 17 GUI element classes",
            "✓ Real-time live demo at ~3.5 FPS",
            "✓ 90.3% mAP50, 83.4% precision, 94.7% recall",
            "✓ 100% on-device, Apple Silicon native",
            "",
            "Next: Computer use agent integration, mobile UI, CoreML export",
        ],
        subtitle="What We Built",
        notes="We built a complete framework for GUI element detection using YOLO26 MLX. "
              "Zero manual labeling, trains in hours, runs in real-time. Thank you."
    )

    # --- Slide 14: Closing ---
    add_content_slide(prs,
        "ScreenSense",
        [
            "GitHub: github.com/okigan/yolo-screensense",
            "Hardware: Apple M1 Max, 64GB",
            "Model: YOLO26-Medium (84MB)",
            "",
            "#YOLOMLX",
        ],
        notes="Everything is open source and runs entirely on-device."
    )

    out_path = os.path.join(DOCS_DIR, 'slides.pptx')
    prs.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    build()
