#!/usr/bin/env python3
"""
Standalone augmentation script (legacy utility).

Applies configurable augmentations to existing base images and generates
annotated variants.

NOTE: The recommended approach is now **training-time augmentation** via
`configs/train_nano.yaml`. Baked-in augmented variants are discouraged
because:
  - COCO JSON gets out of sync when augmentation changes dimensions
  - Infinite variety is limited to what you pre-generated
  - Regenerating for different configs means regenerating everything

Use this script only for one-off re-augmentation of existing base images.

Usage:
    # Augment all scenes in a directory
    python scripts/augment_images.py datasets/gui/images/train --augment 3 --output datasets/gui/images/augmented

    # Augment a specific image
    python scripts/augment_images.py datasets/gui/images/train/scene_000001.png --augment 5

    # Use custom augmentation pipeline parameters
    python scripts/augment_images.py datasets/gui/images/train --augment 2 --perspective --noise --blur

Options:
    --augment N          Number of augmentation variants per base image (default: 3)
    --output DIR         Output directory (default: same as input)
    --perspective        Enable perspective distortion
    --crop               Enable random crop + resize
    --noise              Enable Gaussian noise
    --jpeg               Enable JPEG compression
    --brightness         Enable brightness jitter
    --contrast           Enable contrast jitter
    --blur               Enable motion blur
    --quantization       Enable color quantization
    --letterbox          Enable letterbox padding
    --all-aug            Enable all augmentations (default)
    --seed SEED          Random seed for reproducibility
    --verbose            Print progress details
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.augment.pipeline import (
    AugmentationPipeline,
    AugmentationConfig,
)


def find_base_images(directory: Path) -> List[Path]:
    """Find base images (non-augmented) in a directory."""
    base_images = []
    for img_path in sorted(directory.glob("*.png")):
        # Skip augmented variants (named *_aug*.png)
        if "_aug" not in img_path.stem:
            base_images.append(img_path)
    return base_images


def yolo_to_abs(
    yolo_annotations: List[Tuple[int, float, float, float, float]],
    img_width: int,
    img_height: int,
) -> List[dict]:
    """
    Convert YOLO-format normalized coordinates to absolute pixel coordinates.

    YOLO format: (class_id, x_center, y_center, width, height) all normalized [0,1]
    Returns: list of {x, y, w, h} in absolute pixels
    """
    abs_annots = []
    for cls_id, cx, cy, bw, bh in yolo_annotations:
        x = int((cx - bw / 2) * img_width)
        y = int((cy - bh / 2) * img_height)
        w = max(1, int(bw * img_width))
        h = max(1, int(bh * img_height))
        abs_annots.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
        })
    return abs_annots


def abs_to_yolo(
    abs_annots: List[dict],
    img_width: int,
    img_height: int,
) -> List[Tuple[int, float, float, float, float]]:
    """
    Convert absolute pixel coordinates back to YOLO normalized format.

    Returns: list of (class_id, x_center, y_center, width, height)
    """
    yolo_annots = []
    for ann in abs_annots:
        cx = (ann["x"] + ann["w"] / 2) / img_width
        cy = (ann["y"] + ann["h"] / 2) / img_height
        bw = ann["w"] / img_width
        bh = ann["h"] / img_height
        yolo_annots.append((0, cx, cy, bw, bh))
    return yolo_annots


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply augmentations to synthetic GUI images"
    )
    parser.add_argument(
        "input",
        help="Input directory or single image file",
    )
    parser.add_argument(
        "--augment", "-n",
        type=int,
        default=3,
        help="Number of augmentation variants per base image (default: 3)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory (default: same as input)",
    )
    parser.add_argument(
        "--perspective", action="store_true", default=None,
        help="Enable perspective distortion",
    )
    parser.add_argument(
        "--crop", action="store_true", default=None,
        help="Enable random crop + resize",
    )
    parser.add_argument(
        "--noise", action="store_true", default=None,
        help="Enable Gaussian noise",
    )
    parser.add_argument(
        "--jpeg", action="store_true", default=None,
        help="Enable JPEG compression",
    )
    parser.add_argument(
        "--brightness", action="store_true", default=None,
        help="Enable brightness jitter",
    )
    parser.add_argument(
        "--contrast", action="store_true", default=None,
        help="Enable contrast jitter",
    )
    parser.add_argument(
        "--blur", action="store_true", default=None,
        help="Enable motion blur",
    )
    parser.add_argument(
        "--quantization", action="store_true", default=None,
        help="Enable color quantization",
    )
    parser.add_argument(
        "--letterbox", action="store_true", default=None,
        help="Enable letterbox padding",
    )
    parser.add_argument(
        "--all-aug", action="store_true", default=None,
        help="Enable all augmentations (default if no individual flags)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output",
    )
    args = parser.parse_args()
    return args


def build_augment_config(args) -> AugmentationConfig:
    """Build AugmentationConfig from CLI flags."""
    # If specific flags are set, build config from those
    specific_flags = [
        args.perspective, args.crop, args.noise, args.jpeg,
        args.brightness, args.contrast, args.blur,
        args.quantization, args.letterbox,
    ]

    config = AugmentationConfig()
    if any(specific_flags):
        config.apply_perspective = args.perspective
        config.apply_crop_resize = args.crop
        config.apply_noise = args.noise
        config.apply_jpeg = args.jpeg
        config.apply_brightness = args.brightness
        config.apply_contrast = args.contrast
        config.apply_blur = args.blur
        config.apply_quantization = args.quantization
        config.apply_letterbox = args.letterbox
    # else: default config has all augmentations enabled

    return config


def main():
    args = parse_args()
    random.seed(args.seed)

    input_path = Path(args.input)
    output_dir = Path(args.output) if args.output else input_path.parent

    if input_path.is_file():
        base_images = [input_path]
        if output_dir == input_path.parent:
            output_dir = input_path.parent / "augmented"
    elif input_path.is_dir():
        base_images = find_base_images(input_path)
        if not base_images:
            print(f"ERROR: No base images found in {input_path}")
            sys.exit(1)
    else:
        print(f"ERROR: {input_path} not found")
        sys.exit(1)

    if args.verbose:
        print(f"Found {len(base_images)} base images")

    # Build augmentation config
    aug_config = build_augment_config(args)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Augmenting {len(base_images)} images")
    print(f"  Variants per image: {args.augment}")
    print(f"  Output: {output_dir}")
    print(f"  Config: perspective={aug_config.apply_perspective}, "
          f"crop={aug_config.apply_crop_resize}, noise={aug_config.apply_noise}, "
          f"jpeg={aug_config.apply_jpeg}, brightness={aug_config.apply_brightness}, "
          f"contrast={aug_config.apply_contrast}, blur={aug_config.apply_blur}, "
          f"quantization={aug_config.apply_quantization}, letterbox={aug_config.apply_letterbox}")
    print()

    start_time = time.time()
    total_created = 0
    failures = 0

    for img_idx, base_img in enumerate(base_images):
        # Load image to get dimensions
        img = Image.open(str(base_img)).convert("RGB")
        img_width, img_height = img.size

        # Read YOLO annotations from matching label file
        label_file = base_img.parent / (base_img.stem + ".txt")
        if not label_file.exists():
            if args.verbose:
                print(f"  [{img_idx+1}/{len(base_images)}] SKIP {base_img.name} (no label)")
            continue

        yolo_annotations = []
        with open(label_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = [float(x) for x in parts[1:]]
                    yolo_annotations.append((cls_id, cx, cy, bw, bh))

        if not yolo_annotations:
            if args.verbose:
                print(f"  [{img_idx+1}/{len(base_images)}] SKIP {base_img.name} (empty labels)")
            continue

        # Convert YOLO format to absolute pixel coordinates for augmentation
        abs_annotations = yolo_to_abs(yolo_annotations, img_width, img_height)

        # Generate augmentation variants
        for aug_i in range(args.augment):
            aug_seed = args.seed + img_idx * 100 + aug_i
            aug_name = f"{base_img.stem}_aug{aug_i+1}.png"
            aug_path = output_dir / aug_name

            try:
                pipeline = AugmentationPipeline(aug_config)
                aug_image, aug_abs_annots = pipeline.augment(
                    image=img,
                    annotations=abs_annotations,
                    seed=aug_seed,
                )

                # Save augmented image
                aug_image.save(str(aug_path), "PNG")

                # Convert back to YOLO format and save label
                aug_yolo_annots = abs_to_yolo(aug_abs_annots, img_width, img_height)

                aug_label = output_dir / (aug_name.rsplit(".", 1)[0] + ".txt")
                with open(aug_label, "w") as f:
                    for cls_id, cx, cy, bw, bh in aug_yolo_annots:
                        f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

                total_created += 1

                if args.verbose:
                    print(f"  [{img_idx+1}/{len(base_images)}] "
                          f"{base_img.name} -> {aug_name} ({len(aug_abs_annots)} bboxes)")

            except Exception as e:
                failures += 1
                if args.verbose:
                    print(f"  [{img_idx+1}/{len(base_images)}] FAIL {base_img.name}: {e}")
                continue

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Augmentation complete!")
    print(f"  Images created:    {total_created}")
    print(f"  Failures:          {failures}")
    print(f"  Time elapsed:      {elapsed:.1f}s")
    if total_created > 0:
        print(f"  Rate:              {total_created/elapsed:.1f} images/sec")
    print()


if __name__ == "__main__":
    main()
