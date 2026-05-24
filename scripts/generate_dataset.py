#!/usr/bin/env python3
"""
Generate synthetic GUI dataset for YOLO26 training.

Usage:
    python scripts/generate_dataset.py --num 5000 --output datasets/gui/images/train
    python scripts/generate_dataset.py --num 1000 --theme dark_flat --output datasets/gui/images/val
    python scripts/generate_dataset.py --num 500 --theme light_glass --augment 3 --output datasets/gui/images/train

Options:
    --num N          Number of scenes to generate (default: 1000)
    --theme NAME     Specific theme (light_flat, dark_flat, light_glass, dark_glass)
                     or "all" for random themes (default: all)
    --augment N      Number of augmentation variants per base scene (default: 0;
                     set >0 to bake in variants — not recommended; use
                     training-time augmentations instead)
    --output DIR     Output directory for images
    --labels-dir DIR Output directory for YOLO label files
    --coco-json      Save COCO JSON at the end
    --image-size W H Image size (default: 800 600)
    --seed SEED      Random seed for reproducibility
    --verbose        Print progress details
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generator.browser_generator import BrowserGenerator, CLASS_ID_MAP
from src.generator.themes import get_all_theme_names
from src.augment.pipeline import AugmentationPipeline, AugmentationConfig
from src.converter.coco import COCOConverter


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic GUI dataset")
    parser.add_argument("--num", type=int, default=1000, help="Number of scenes to generate")
    parser.add_argument("--theme", type=str, default="all",
                        help="Theme: light_flat, dark_flat, light_glass, dark_glass, or 'all'")
    parser.add_argument("--augment", type=int, default=0,
                        help="Number of augmentation variants per base scene (default: 0; "
                             "not recommended — use training-time augments in train_nano.yaml)")
    parser.add_argument("--output", type=str, default="datasets/gui/images/train",
                        help="Output directory for images")
    parser.add_argument("--labels-dir", type=str, default="datasets/gui/labels",
                        help="Output directory for YOLO labels")
    parser.add_argument("--coco-json", action="store_true", help="Save COCO JSON")
    parser.add_argument("--image-size", type=int, nargs=2, default=[800, 600],
                        help="Image size (width height)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    width, height = args.image_size
    output_dir = Path(args.output)
    # output is like datasets/gui/images/train → dataset root is datasets/gui
    dataset_root = output_dir.parent.parent
    labels_dir = dataset_root / "labels"

    # Determine themes to use
    if args.theme == "all":
        themes = get_all_theme_names()
    else:
        themes = [args.theme]

    print(f"Generating {args.num} synthetic GUI scenes")
    print(f"  Image size: {width}x{height}")
    print(f"  Themes: {themes}")
    print(f"  Augmentation variants: {args.augment} (baked into dataset)")
    print(f"  Training-time augments: see configs/train_nano.yaml")
    print(f"  Output: {output_dir}")
    print()

    start_time = time.time()

    # Setup
    generator = BrowserGenerator(
        output_dir=str(output_dir),
        image_size=(width, height),
    )
    generator.start()

    converter = COCOConverter(output_dir=str(dataset_root))

    # Generate scenes
    for i in range(args.num):
        theme = random.choice(themes) if len(themes) > 1 else themes[0]

        try:
            result = generator.generate_scene(theme_name=theme)
            image_path = result.image_path

            # Convert annotations to COCO-compatible dicts
            annotations = [
                {"x": a.x, "y": a.y, "w": a.width, "h": a.height,
                 "class_name": a.class_name, "class_id": a.class_id}
                for a in result.annotations
            ]

            if args.verbose:
                print(f"  [{i+1}/{args.num}] {Path(image_path).name} | "
                      f"{len(annotations)} elements | theme={theme} | layout={result.layout_name}")

            converter.add_entry(image_path, annotations, width=width, height=height)

            # Optional: bake in augmentation variants (discouraged — prefer
            # training-time augmentations in train_nano.yaml)
            if args.augment > 0:
                augment_config = AugmentationConfig()
                augment_pipeline = AugmentationPipeline(augment_config)
                for aug_i in range(args.augment):
                    aug_seed = args.seed + i * 100 + aug_i
                    aug_output_path, aug_annots, aug_w, aug_h = \
                        augment_pipeline.augment_and_save(
                            image_path=image_path,
                            annotations=annotations,
                            output_dir=str(output_dir),
                            output_name=f"{Path(image_path).stem}_aug{aug_i+1}.png",
                            seed=aug_seed,
                        )
                    converter.add_entry(aug_output_path, aug_annots, width=aug_w, height=aug_h)

        except Exception as e:
            print(f"  WARNING: Failed to generate scene {i+1}: {e}", file=sys.stderr)
            continue

    generator.stop()

    # Save COCO JSON
    if args.coco_json:
        coco_path, class_path = converter.finalize()
        print(f"\nCOCO JSON saved: {coco_path}")
        print(f"Class map saved:  {class_path}")

    # Print summary from converter's internal state
    elapsed = time.time() - start_time
    total_images = converter._image_id
    total_annotations = converter._annotation_id

    # Compute class distribution from saved label files
    class_counts = {}
    for label_file in (labels_dir / "train").glob("*.txt"):
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    class_counts[cid] = class_counts.get(cid, 0) + 1
    if (labels_dir / "val").exists():
        for label_file in (labels_dir / "val").glob("*.txt"):
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        cid = int(parts[0])
                        class_counts[cid] = class_counts.get(cid, 0) + 1

    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"  Total images:     {total_images}")
    print(f"  Total annotations: {total_annotations}")
    print(f"  Time elapsed:     {elapsed:.1f}s")
    if elapsed > 0:
        print(f"  Rate:             {total_images/elapsed:.1f} images/sec")
    print()

    # Class distribution
    print("Class distribution:")
    name_map = {v: k for k, v in CLASS_ID_MAP.items()}
    for cid in sorted(class_counts.keys()):
        count = class_counts[cid]
        pct = count / total_annotations * 100 if total_annotations > 0 else 0
        bar = "█" * int(pct / 2)
        label = name_map.get(cid, f"class{cid}")
        print(f"  {label:20s} {count:6d} ({pct:5.1f}%) {bar}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
