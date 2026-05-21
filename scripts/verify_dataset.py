#!/usr/bin/env python3
"""
Verify synthetic GUI dataset integrity.

Checks:
  1. All images referenced in COCO JSON exist on disk
  2. All YOLO .txt annotation files exist
  3. Image dimensions match COCO metadata
  4. Bounding boxes are within image bounds
  5. Class IDs are valid (within 0..nc-1)
  6. No duplicate image IDs
  7. No duplicate annotation IDs
  8. Class distribution summary

Usage:
    python scripts/verify_dataset.py datasets/gui
    python scripts/verify_dataset.py datasets/gui --verbose
    python scripts/verify_dataset.py datasets/gui --strict
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image


def verify_dataset(
    dataset_root: str,
    verbose: bool = False,
    strict: bool = False,
) -> bool:
    """Verify dataset integrity. Returns True if all checks pass."""
    root = Path(dataset_root)
    coco_path = root / "_annotations.coco.json"
    labels_dir = root / "labels"
    images_dir = root / "images"

    errors = []
    warnings = []
    passed = 0

    # ── Check 1: Required files exist ──────────────────────────────────────
    print("Checking required files...")
    for fpath, name in [
        (coco_path, "_annotations.coco.json"),
        (labels_dir / "train", "labels/train/"),
        (images_dir / "train", "images/train/"),
    ]:
        if fpath.exists():
            passed += 1
            if verbose:
                print(f"  ✓ {name}")
        else:
            errors.append(f"Missing: {fpath}")
            print(f"  ✗ {name} — MISSING")

    # ── Check 2: COCO JSON structure ───────────────────────────────────────
    if not coco_path.exists():
        print(f"\n[FAIL] Cannot continue — {coco_path} missing")
        return False

    with open(coco_path) as f:
        coco = json.load(f)

    print("\nChecking COCO JSON structure...")
    required_keys = ["images", "annotations", "categories"]
    for key in required_keys:
        if key in coco and isinstance(coco[key], list):
            passed += 1
            if verbose:
                print(f"  ✓ '{key}' present ({len(coco[key])} items)")
        else:
            errors.append(f"COCO missing or invalid: '{key}'")
            print(f"  ✗ '{key}' — MISSING or INVALID")

    # ── Check 3: Image IDs unique ──────────────────────────────────────────
    print("\nChecking image ID uniqueness...")
    image_ids = [img["id"] for img in coco["images"]]
    if len(image_ids) == len(set(image_ids)):
        passed += 1
        if verbose:
            print(f"  ✓ {len(image_ids)} unique image IDs")
    else:
        dupes = len(image_ids) - len(set(image_ids))
        errors.append(f"{dupes} duplicate image IDs")
        print(f"  ✗ {dupes} duplicate image IDs")

    # ── Check 4: Annotation IDs unique ─────────────────────────────────────
    print("\nChecking annotation ID uniqueness...")
    ann_ids = [ann["id"] for ann in coco["annotations"]]
    if len(ann_ids) == len(set(ann_ids)):
        passed += 1
        if verbose:
            print(f"  ✓ {len(ann_ids)} unique annotation IDs")
    else:
        dupes = len(ann_ids) - len(set(ann_ids))
        errors.append(f"{dupes} duplicate annotation IDs")
        print(f"  ✗ {dupes} duplicate annotation IDs")

    # ── Check 5: All images exist on disk ──────────────────────────────────
    print("\nChecking images exist on disk...")
    missing_images = []
    for img in coco["images"]:
        img_path = images_dir / "train" / img["file_name"]
        if not img_path.exists():
            missing_images.append(img["file_name"])
        else:
            passed += 1

    if missing_images:
        errors.append(f"{len(missing_images)} missing images on disk")
        print(f"  ✗ {len(missing_images)} missing images:")
        for fn in missing_images[:10]:
            print(f"      - {fn}")
        if len(missing_images) > 10:
            print(f"      ... and {len(missing_images) - 10} more")
    else:
        if verbose:
            print(f"  ✓ All {len(coco['images'])} images present")

    # ── Check 6: All label files exist ─────────────────────────────────────
    print("\nChecking label files...")
    base_names = {img["file_name"].rsplit(".", 1)[0] for img in coco["images"]}
    label_files = list((labels_dir / "train").glob("*.txt"))
    label_base_names = {lf.stem for lf in label_files}

    missing_labels = base_names - label_base_names
    extra_labels = label_base_names - base_names

    if not missing_labels and not extra_labels:
        passed += 1
        if verbose:
            print(f"  ✓ {len(label_files)} label files match images")
    else:
        if missing_labels:
            errors.append(f"{len(missing_labels)} missing label files")
            print(f"  ✗ {len(missing_labels)} missing labels")
        if extra_labels:
            warnings.append(f"{len(extra_labels)} extra label files")
            print(f"  ⚠ {len(extra_labels)} extra labels (not in COCO JSON)")

    # ── Check 7: Image dimensions match COCO metadata ──────────────────────
    print("\nChecking image dimensions...")
    dim_mismatches = 0
    for img in coco["images"]:
        img_path = images_dir / "train" / img["file_name"]
        if img_path.exists():
            with Image.open(img_path) as pil_img:
                if pil_img.width != img["width"] or pil_img.height != img["height"]:
                    dim_mismatches += 1
                    errors.append(
                        f"Dim mismatch: {img['file_name']} "
                        f"COCO={img['width']}x{img['height']} "
                        f"actual={pil_img.width}x{pil_img.height}"
                    )

    if dim_mismatches == 0:
        passed += 1
        if verbose:
            print(f"  ✓ All dimensions match")
    else:
        print(f"  ✗ {dim_mismatches} dimension mismatches")

    # ── Check 8: Bounding boxes within image bounds ────────────────────────
    print("\nChecking bounding boxes...")
    invalid_bboxes = 0
    for ann in coco["annotations"]:
        img = next((i for i in coco["images"] if i["id"] == ann["image_id"]), None)
        if img:
            x, y, w, h = ann["bbox"]
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                invalid_bboxes += 1
                errors.append(
                    f"Invalid bbox: image_id={ann['image_id']} "
                    f"bbox={ann['bbox']}"
                )
            elif strict and (x + w > img["width"] or y + h > img["height"]):
                invalid_bboxes += 1
                errors.append(
                    f"Bbox outside bounds: image_id={ann['image_id']} "
                    f"bbox={ann['bbox']} "
                    f"size={img['width']}x{img['height']}"
                )

    if invalid_bboxes == 0:
        passed += 1
        if verbose:
            print(f"  ✓ All bboxes valid")
    else:
        print(f"  ✗ {invalid_bboxes} invalid bboxes")

    # ── Check 9: Class IDs valid ───────────────────────────────────────────
    print("\nChecking class IDs...")
    category_ids = {c["id"] for c in coco["categories"]}
    ann_class_ids = {ann["category_id"] for ann in coco["annotations"]}
    invalid_classes = ann_class_ids - category_ids

    if not invalid_classes:
        passed += 1
        if verbose:
            print(f"  ✓ All {len(ann_class_ids)} class IDs valid")
    else:
        errors.append(f"{len(invalid_classes)} invalid class IDs: {invalid_classes}")
        print(f"  ✗ {len(invalid_classes)} invalid class IDs")

    # ── Check 10: Class distribution ───────────────────────────────────────
    print("\nClass distribution:")
    class_counts: Dict[int, int] = {}
    for ann in coco["annotations"]:
        cid = ann["category_id"]
        class_counts[cid] = class_counts.get(cid, 0) + 1

    total_anns = len(coco["annotations"])
    name_map = {c["id"]: c["name"] for c in coco["categories"]}

    for cid in sorted(class_counts.keys()):
        count = class_counts[cid]
        pct = count / total_anns * 100
        bar = "█" * max(1, int(pct / 3))
        name = name_map.get(cid, f"class{cid}")
        print(f"  {name:20s} {count:6d} ({pct:5.1f}%) {bar}")

    # Check for very rare classes (< 0.5% of annotations)
    rare = [(name_map.get(cid, str(cid)), count) for cid, count in class_counts.items()
            if count / total_anns < 0.005]
    if rare:
        warnings.append(f"{len(rare)} rare classes (<0.5%): {rare}")
        for name, count in rare:
            print(f"  ⚠ {name:20s} only {count} instance(s)")

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Passed:   {passed}")
    print(f"  Warnings: {len(warnings)}")
    print(f"  Errors:   {len(errors)}")

    if warnings:
        print(f"\nWarnings:")
        for w in warnings:
            print(f"  ⚠ {w}")

    if errors:
        print(f"\nErrors:")
        for e in errors:
            print(f"  ✗ {e}")
        print(f"\n[FAIL] {len(errors)} errors found")
        return False

    print(f"\n[PASS] Dataset verified — {total_anns} annotations, {len(coco['images'])} images")
    return True


def main():
    parser = argparse.ArgumentParser(description="Verify synthetic GUI dataset")
    parser.add_argument("dataset_root", help="Path to dataset root (e.g. datasets/gui)")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--strict", action="store_true", help="Strict bbox bound checking")
    args = parser.parse_args()

    success = verify_dataset(args.dataset_root, verbose=args.verbose, strict=args.strict)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
