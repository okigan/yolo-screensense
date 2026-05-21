#!/usr/bin/env python3
"""Live screen capture GUI element detection demo.

Captures a screenshot (or a region), runs the trained YOLO26 model,
and displays the annotated result with detected GUI elements.

Usage:
    # Full screen capture
    python scripts/demo_screen_capture.py

    # Capture a specific window/region interactively (macOS)
    python scripts/demo_screen_capture.py --interactive

    # Run on an existing image file
    python scripts/demo_screen_capture.py --source screenshot.png

    # Adjust confidence threshold
    python scripts/demo_screen_capture.py --conf 0.3

    # Save output without displaying
    python scripts/demo_screen_capture.py --save --no-show
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Class colors — visually distinct per category
CLASS_COLORS = {
    "button":            (79, 70, 229),   # indigo
    "text_input":        (16, 185, 129),  # emerald
    "textarea":          (20, 184, 166),  # teal
    "checkbox":          (245, 158, 11),  # amber
    "radio_button":      (236, 72, 153),  # pink
    "dropdown":          (139, 92, 246),  # violet
    "slider":            (6, 182, 212),   # cyan
    "toggle_switch":     (34, 197, 94),   # green
    "label_text":        (148, 163, 184), # slate
    "heading":           (251, 146, 60),  # orange
    "link":              (56, 189, 248),  # sky
    "image_placeholder": (163, 163, 163), # gray
    "icon_button":       (244, 63, 94),   # rose
    "progress_bar":      (168, 85, 247),  # purple
    "card":              (100, 116, 139), # slate-dark
    "dialog":            (234, 179, 8),   # yellow
    "navigation_bar":    (14, 165, 233),  # blue
}


def capture_screen(interactive: bool = False) -> Image.Image:
    """Capture a screenshot using macOS screencapture."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name

    if sys.platform != "darwin":
        raise RuntimeError("Screen capture is currently macOS-only. Use --source to provide an image.")

    cmd = ["screencapture", "-x"]  # -x = no sound
    if interactive:
        cmd.append("-i")  # interactive selection
    cmd.append(tmp_path)

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0 or not Path(tmp_path).exists():
        raise RuntimeError("Screen capture failed or was cancelled.")

    img = Image.open(tmp_path).convert("RGB")
    Path(tmp_path).unlink(missing_ok=True)
    return img


def draw_detections(image: Image.Image, results, class_names: dict) -> Image.Image:
    """Draw bounding boxes and labels on the image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    # Try to load a nicer font, fall back to default
    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 13)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
        except (IOError, OSError):
            font = ImageFont.load_default()

    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        boxes_xyxy = np.array(r.boxes.xyxy)
        confs = np.array(r.boxes.conf)
        classes = np.array(r.boxes.cls).astype(int)

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            conf = float(confs[i])
            cls_id = int(classes[i])
            cls_name = class_names.get(cls_id, f"class_{cls_id}")

            color = CLASS_COLORS.get(cls_name, (200, 200, 200))

            # Draw box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            # Draw label background + text
            label = f"{cls_name} {conf:.0%}"
            bbox = font.getbbox(label)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            label_y = max(0, y1 - th - 6)
            draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 4], fill=color)
            draw.text((x1 + 4, label_y + 1), label, fill=(255, 255, 255), font=font)

    return annotated


def main():
    parser = argparse.ArgumentParser(description="GUI element detection demo via screen capture")
    parser.add_argument("--source", type=str, help="Path to image file (skip screen capture)")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive region selection (macOS)")
    parser.add_argument("--model", type=str, default="runs/train/gui/gui_nano/best.safetensors",
                        help="Path to trained model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--save", action="store_true", help="Save annotated image")
    parser.add_argument("--output", type=str, default="results/demo_output.png",
                        help="Output path for saved image")
    parser.add_argument("--no-show", action="store_true", help="Don't open the result image")
    args = parser.parse_args()

    # 1. Get the image
    if args.source:
        print(f"Loading image: {args.source}")
        image = Image.open(args.source).convert("RGB")
    else:
        mode = "interactive region" if args.interactive else "full screen"
        print(f"Capturing {mode}...")
        image = capture_screen(interactive=args.interactive)

    print(f"  Image size: {image.size[0]}x{image.size[1]}")

    # 2. Load model
    print(f"Loading model: {args.model}")
    from yolo26mlx import YOLO
    model = YOLO(args.model)

    # 3. Run inference
    print(f"Running inference (conf={args.conf}, imgsz={args.imgsz})...")
    t0 = time.perf_counter()
    results = model.predict(source=np.array(image), conf=args.conf, imgsz=args.imgsz)
    dt = time.perf_counter() - t0

    # 4. Count detections
    total = sum(len(r.boxes) for r in results if r.boxes is not None)
    print(f"  Detected {total} GUI elements in {dt*1000:.0f}ms")

    # Get class names from model or config
    class_names = getattr(model, "names", None)
    if not class_names or all(str(k) == str(v) or str(v).startswith("class") for k, v in class_names.items()):
        import yaml
        with open("configs/gui_classes.yaml") as f:
            cfg = yaml.safe_load(f)
        class_names = cfg.get("names", {})
        # Patch into results so draw_detections uses them
        for r in results:
            r.names = class_names

    # Print summary
    if total > 0:
        from collections import Counter
        counts = Counter()
        for r in results:
            if r.boxes is not None:
                for cls_id in np.array(r.boxes.cls).astype(int):
                    counts[class_names.get(int(cls_id), f"class_{cls_id}")] += 1
        print("\n  Element counts:")
        for name, count in counts.most_common():
            print(f"    {name:20s} {count}")

    # 5. Draw and output
    annotated = draw_detections(image, results, class_names)

    if args.save or args.no_show:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(str(out_path))
        print(f"\n  Saved: {out_path}")

    if not args.no_show:
        # Save to temp and open with Preview (macOS) or default viewer
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            annotated.save(f.name)
            if sys.platform == "darwin":
                subprocess.run(["open", f.name], check=False)
            else:
                print(f"  Result saved to: {f.name}")


if __name__ == "__main__":
    main()
