#!/usr/bin/env python3
"""Live GUI element detection demo with continuous screen capture.

Captures a region of the desktop continuously and displays detection
results in a pygame window with bounding box overlays.

Usage:
    # Default: capture a 800x600 region from top-left corner
    python scripts/demo_live.py

    # Specify capture region: x, y, width, height
    python scripts/demo_live.py --region 100 100 1024 768

    # Adjust confidence and refresh rate
    python scripts/demo_live.py --conf 0.2 --fps 2

    # Use a different model
    python scripts/demo_live.py --model runs/train/gui/gui_nano/best.safetensors

Controls (in the display window):
    q / ESC     — Quit
    +/-         — Increase/decrease confidence threshold
    Arrow keys  — Move capture region (50px steps)
    [ / ]       — Shrink/grow capture region (50px steps)
    r           — Reset region to default
    Space       — Pause/resume capture
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFont

# Class colors (RGB)
CLASS_COLORS = {
    "button":            (79, 70, 229),
    "text_input":        (16, 185, 129),
    "textarea":          (20, 184, 166),
    "checkbox":          (245, 158, 11),
    "radio_button":      (236, 72, 153),
    "dropdown":          (139, 92, 246),
    "slider":            (6, 182, 212),
    "toggle_switch":     (34, 197, 94),
    "label_text":        (148, 163, 184),
    "heading":           (251, 146, 60),
    "link":              (56, 189, 248),
    "image_placeholder": (163, 163, 163),
    "icon_button":       (244, 63, 94),
    "progress_bar":      (168, 85, 247),
    "card":              (100, 116, 139),
    "dialog":            (234, 179, 8),
    "navigation_bar":    (14, 165, 233),
}


def capture_region(x: int, y: int, w: int, h: int) -> np.ndarray | None:
    """Capture a screen region using macOS screencapture."""
    if sys.platform != "darwin":
        raise RuntimeError("Live capture requires macOS.")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name

    cmd = ["screencapture", "-x", "-R", f"{x},{y},{w},{h}", tmp_path]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0 or not Path(tmp_path).exists():
        return None

    img = Image.open(tmp_path).convert("RGB")
    Path(tmp_path).unlink(missing_ok=True)
    return np.array(img)


def draw_detections(image: np.ndarray, results, class_names: dict, conf_thresh: float) -> tuple[Image.Image, int]:
    """Draw bounding boxes and labels. Returns (annotated PIL image, count)."""
    pil_img = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 12)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 12)
        except (IOError, OSError):
            font = ImageFont.load_default()

    count = 0
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        boxes_xyxy = np.array(r.boxes.xyxy)
        confs = np.array(r.boxes.conf)
        classes = np.array(r.boxes.cls).astype(int)

        for i in range(len(boxes_xyxy)):
            conf = float(confs[i])
            if conf < conf_thresh:
                continue

            x1, y1, x2, y2 = map(int, boxes_xyxy[i])
            cls_id = int(classes[i])
            cls_name = class_names.get(cls_id, f"class_{cls_id}")
            color = CLASS_COLORS.get(cls_name, (200, 200, 200))

            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            label = f"{cls_name} {conf:.0%}"
            bbox = font.getbbox(label)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            label_y = max(0, y1 - th - 6)
            draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 4], fill=color)
            draw.text((x1 + 4, label_y + 1), label, fill=(255, 255, 255), font=font)
            count += 1

    return pil_img, count


def load_class_names():
    """Load class names from config."""
    import yaml
    with open("configs/gui_classes.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("names", {})


def pil_to_pygame(pil_img: Image.Image) -> pygame.Surface:
    """Convert PIL Image to pygame Surface."""
    raw = pil_img.tobytes()
    return pygame.image.fromstring(raw, pil_img.size, "RGB")


def main():
    parser = argparse.ArgumentParser(description="Live GUI element detection with screen capture")
    parser.add_argument("--region", type=int, nargs=4, default=[0, 0, 800, 600],
                        metavar=("X", "Y", "W", "H"),
                        help="Capture region: x y width height (default: 0 0 800 600)")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model weights (default: auto-detect best available)")
    parser.add_argument("--size", type=str, default=None, choices=["n", "s", "m", "l", "x"],
                        help="Model size to use (default: largest available)")
    parser.add_argument("--conf", type=float, default=0.25, help="Initial confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Target captures per second (default: 2)")
    args = parser.parse_args()

    # State
    region = list(args.region)
    conf_thresh = args.conf
    paused = False
    default_region = list(args.region)

    # Resolve model path
    if args.model is None:
        from pathlib import Path
        size_names = {"x": "xlarge", "l": "large", "m": "medium", "s": "small", "n": "nano"}
        if args.size:
            # Use specified size
            model_path = f"runs/train/gui/gui_{size_names[args.size]}/best.safetensors"
        else:
            # Auto-detect: use largest available trained model
            model_path = None
            for sz, name in size_names.items():
                candidate = Path(f"runs/train/gui/gui_{name}/best.safetensors")
                if candidate.exists():
                    model_path = str(candidate)
                    break
            if model_path is None:
                model_path = "runs/train/gui/gui_nano/best.safetensors"
        args.model = model_path

    # Load model
    print(f"Loading model: {args.model}")
    from yolo26mlx import YOLO
    model = YOLO(args.model)
    class_names = load_class_names()
    print("Model loaded. Starting live capture...")
    print(f"  Region: x={region[0]}, y={region[1]}, w={region[2]}, h={region[3]}")
    print(f"  Confidence: {conf_thresh:.0%}")
    print(f"  Target FPS: {args.fps}")
    print("\nControls: q/ESC=quit, +/-=conf, arrows=move, [/]=resize, space=pause, r=reset")

    # Init pygame
    pygame.init()
    screen = pygame.display.set_mode((region[2], region[3]), pygame.RESIZABLE)
    pygame.display.set_caption("GUI Element Detection — Live")
    clock = pygame.time.Clock()

    # Status font
    status_font = pygame.font.SysFont("Menlo", 13)

    running = True
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    conf_thresh = min(0.95, conf_thresh + 0.05)
                elif event.key == pygame.K_MINUS:
                    conf_thresh = max(0.05, conf_thresh - 0.05)
                elif event.key == pygame.K_LEFT:
                    region[0] = max(0, region[0] - 50)
                elif event.key == pygame.K_RIGHT:
                    region[0] += 50
                elif event.key == pygame.K_UP:
                    region[1] = max(0, region[1] - 50)
                elif event.key == pygame.K_DOWN:
                    region[1] += 50
                elif event.key == pygame.K_LEFTBRACKET:
                    region[2] = max(200, region[2] - 50)
                    region[3] = max(150, region[3] - 50)
                    screen = pygame.display.set_mode((region[2], region[3]), pygame.RESIZABLE)
                elif event.key == pygame.K_RIGHTBRACKET:
                    region[2] += 50
                    region[3] += 50
                    screen = pygame.display.set_mode((region[2], region[3]), pygame.RESIZABLE)
                elif event.key == pygame.K_r:
                    region[:] = default_region
                    screen = pygame.display.set_mode((region[2], region[3]), pygame.RESIZABLE)

        if paused:
            clock.tick(10)
            continue

        t0 = time.perf_counter()

        # Capture
        frame = capture_region(*region)
        if frame is None:
            clock.tick(args.fps)
            continue

        # Inference — use low conf for model NMS, filter in draw_detections
        results = model.predict(source=frame, conf=0.001, imgsz=args.imgsz)

        # Draw
        annotated, count = draw_detections(frame, results, class_names, conf_thresh)
        dt = time.perf_counter() - t0

        # Render to pygame
        surface = pil_to_pygame(annotated)
        screen.blit(surface, (0, 0))

        # Status bar
        status = (f"Region:({region[0]},{region[1]}) {region[2]}x{region[3]}  "
                  f"Conf:{conf_thresh:.0%}  Det:{count}  {dt*1000:.0f}ms  "
                  f"{'PAUSED' if paused else 'LIVE'}")
        status_surf = status_font.render(status, True, (200, 200, 200), (0, 0, 0))
        screen.blit(status_surf, (4, region[3] - 20))

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()
    print("\nDone.")


if __name__ == "__main__":
    main()
