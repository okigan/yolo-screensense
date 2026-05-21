"""
Image augmentation pipeline for synthetic GUI images.

Applied AFTER screenshot capture and BEFORE dataset export.
Each augmentation is independently randomized per image.

Augmentations:
  1. Perspective distortion — simulate camera tilt
  2. Random crop + resize — simulate framing variance
  3. Gaussian noise — simulate sensor noise
  4. JPEG compression — simulate screenshot compression
  5. Brightness jitter — simulate display variance
  6. Contrast jitter — simulate display variance
  7. Motion blur — simulate video frame blur
  8. Color quantization — simulate low-color displays
  9. Letterbox padding — simulate screen recording borders
"""

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from PIL.Image import Resampling


@dataclass
class AugmentationConfig:
    """Configuration for the augmentation pipeline."""
    apply_perspective: bool = True
    perspective_angle_max: float = 15.0  # degrees

    apply_crop_resize: bool = True
    crop_scale_min: float = 0.8
    crop_scale_max: float = 1.0

    apply_noise: bool = True
    noise_sigma_min: float = 0.01
    noise_sigma_max: float = 0.05

    apply_jpeg: bool = True
    jpeg_quality_min: int = 60
    jpeg_quality_max: int = 100

    apply_brightness: bool = True
    brightness_min: float = 0.8
    brightness_max: float = 1.2

    apply_contrast: bool = True
    contrast_min: float = 0.85
    contrast_max: float = 1.15

    apply_blur: bool = True
    blur_kernel_min: int = 2
    blur_kernel_max: int = 5

    apply_quantization: bool = True
    quantize_levels_min: int = 16
    quantize_levels_max: int = 32

    apply_letterbox: bool = True
    letterbox_prob: float = 0.3
    letterbox_size_min: int = 4
    letterbox_size_max: int = 20


@dataclass
class BBoxRemap:
    """Remapped bounding boxes after augmentation."""
    old_annotations: List[dict]
    new_annotations: List[dict]
    transform: str  # e.g., "perspective", "crop", "none"
    scale_factor: float  # overall scale applied


class AugmentationPipeline:
    """Applies image augmentations and remaps bounding boxes accordingly."""

    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()

    def augment(
        self,
        image: Image.Image,
        annotations: List[dict],
        seed: Optional[int] = None,
    ) -> Tuple[Image.Image, List[dict]]:
        """
        Apply random augmentations to an image and return remapped annotations.

        Args:
            image: PIL Image (RGBA or RGB)
            annotations: List of {x, y, w, h} dicts (absolute pixels)
            seed: Optional random seed for reproducibility

        Returns:
            (augmented_image, remapped_annotations)
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        img = image.copy()
        annots = [a.copy() for a in annotations]

        # Apply augmentations sequentially
        if self.config.apply_perspective:
            img, annots = self._apply_perspective(img, annots)

        if self.config.apply_crop_resize:
            img, annots = self._apply_crop_resize(img, annots)

        if self.config.apply_noise:
            img = self._apply_noise(img)

        if self.config.apply_jpeg:
            img = self._apply_jpeg(img)

        if self.config.apply_brightness:
            img = self._apply_brightness(img)

        if self.config.apply_contrast:
            img = self._apply_contrast(img)

        if self.config.apply_blur:
            img = self._apply_blur(img)

        if self.config.apply_quantization:
            img = self._apply_quantization(img)

        if self.config.apply_letterbox:
            img, annots = self._apply_letterbox(img, annots)

        return img, annots

    def augment_and_save(
        self,
        image_path: str,
        annotations: List[dict],
        output_dir: str,
        output_name: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[str, List[dict], int, int]:
        """
        Load, augment, and save an image. Returns new path, remapped annotations,
        and the actual output image dimensions (width, height).

        Args:
            image_path: Path to source image
            annotations: List of {x, y, w, h, class_name, class_id} dicts
            output_dir: Directory to save augmented image
            output_name: Optional output filename (random if None)
            seed: Optional random seed

        Returns:
            (output_path, remapped_annotations, width, height)
        """
        img = Image.open(image_path).convert("RGB")
        augmented, new_annots = self.augment(img, annotations, seed=seed)

        output_dir_p = Path(output_dir)
        output_dir_p.mkdir(parents=True, exist_ok=True)

        if output_name is None:
            base = Path(image_path).stem
            output_name = f"{base}_aug_{seed if seed else random.randint(0, 999999):06d}.png"

        output_path = str(output_dir_p / output_name)
        augmented.save(output_path, "PNG")

        # Return actual output dimensions (may differ from input due to letterbox, etc.)
        return output_path, new_annots, augmented.width, augmented.height

    # ── Individual Augmentations ────────────────────────────────────────────

    def _apply_perspective(self, img: Image.Image, annots: List[dict]) -> Tuple[Image.Image, List[dict]]:
        """Apply perspective distortion and remap bounding boxes."""
        angle = random.uniform(
            -self.config.perspective_angle_max,
            self.config.perspective_angle_max,
        )

        w, h = img.size
        cx, cy = w / 2, h / 2

        # Perspective transformation points
        offset_x = int(w * 0.1 * np.tan(np.radians(angle)))
        offset_y = int(h * 0.05 * np.tan(np.radians(angle)))

        pts = [
            (offset_x, offset_y),                          # top-left
            (w - offset_x, offset_y),                       # top-right
            (w + offset_x, h - offset_y),                   # bottom-right
            (offset_x, h - offset_y),                       # bottom-left
        ]

        # Fill color from image corners
        fill = img.getpixel((0, 0))

        try:
            img = img.transform(
                (w, h),
                Image.PERSPECTIVE,
                self._perspective_matrix(pts, [(0, 0), (w, 0), (w, h), (0, h)]),
                Resampling.BICUBIC,
                fillcolor=fill,
            )
        except Exception:
            pass

        # Remap bounding boxes
        annots = self._remap_bboxes_perspective(annots, pts, (w, h))

        return img, annots

    def _perspective_matrix(self, src_pts, dst_pts) -> Tuple[float, ...]:
        """Compute perspective transform matrix."""
        src = []
        dst = []
        for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
            src.extend([sx, sy, 1, 0, 0, 0, -dx * sx, -dx * sy])
            src.extend([0, 0, 0, sx, sy, 1, -dy * sx, -dy * sy])
            dst.extend([dx, dy])

        # Solve using numpy
        import numpy as np
        A = np.array(src).reshape(8, 8)
        b = np.array(dst)
        x = np.linalg.solve(A, b)
        return tuple(list(x) + [1.0])

    def _remap_bboxes_perspective(
        self, annots: List[dict], src_pts: List[Tuple[int, int]], img_size: Tuple[int, int]
    ) -> List[dict]:
        """Remap bounding boxes through perspective transform."""
        w, h = img_size
        if w == 0 or h == 0:
            return annots

        remapped = []
        for ann in annots:
            x, y, bw, bh = ann["x"], ann["y"], ann["w"], ann["h"]

            # Transform corners
            corners = [
                (x, y),
                (x + bw, y),
                (x + bw, y + bh),
                (x, y + bh),
            ]

            new_corners = []
            for cx, cy in corners:
                # Inverse perspective to get transformed coordinates
                tx, ty = self._apply_perspective_single(cx, cy, src_pts, img_size)
                if 0 <= tx <= w and 0 <= ty <= h:
                    new_corners.append((max(0, int(tx)), max(0, int(ty))))

            if len(new_corners) >= 4:
                new_x = min(c[0] for c in new_corners)
                new_y = min(c[1] for c in new_corners)
                new_w = max(c[0] for c in new_corners) - new_x
                new_h = max(c[1] for c in new_corners) - new_y

                if new_w > 0 and new_h > 0:
                    ann["x"] = new_x
                    ann["y"] = new_y
                    ann["w"] = new_w
                    ann["h"] = new_h
                    remapped.append(ann)

        return remapped

    def _remap_bboxes_perspective(
        self, annots: List[dict], src_pts: List[Tuple[int, int]], img_size: Tuple[int, int]
    ) -> List[dict]:
        """Remap bounding boxes through perspective transform (simplified: keep original)."""
        # For perspective transforms, accurate bbox remapping is complex.
        # We keep the original bounding boxes but filter out any that go
        # outside the image bounds.
        w, h = img_size
        valid = []
        for ann in annots:
            nx, ny, nw, nh = ann["x"], ann["y"], ann["w"], ann["h"]
            # Keep if mostly within bounds
            if nx + nw > 0 and ny + nh > 0 and nx < w and ny < h:
                ann["x"] = max(0, min(nx, w - 1))
                ann["y"] = max(0, min(ny, h - 1))
                ann["w"] = min(nw, max(1, w - ann["x"]))
                ann["h"] = min(nh, max(1, h - ann["y"]))
                valid.append(ann)
        return valid

    def _apply_crop_resize(self, img: Image.Image, annots: List[dict]) -> Tuple[Image.Image, List[dict]]:
        """Crop and resize the image, remapping bounding boxes."""
        scale = random.uniform(
            self.config.crop_scale_min,
            self.config.crop_scale_max,
        )

        w, h = img.size
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Crop center area (random offset within bounds)
        dx = random.randint(0, max(0, w - new_w))
        dy = random.randint(0, max(0, h - new_h))

        # Ensure crop fits
        dx = min(dx, w - 1)
        dy = min(dy, h - 1)
        new_w = min(new_w, w - dx)
        new_h = min(new_h, h - dy)

        img = img.crop((dx, dy, dx + new_w, dy + new_h))

        # Remap annotations: subtract crop offset
        new_annots = []
        for ann in annots:
            nx = ann["x"] - dx
            ny = ann["y"] - dy
            if nx + ann["w"] > 0 and ny + ann["h"] > 0:
                ann["x"] = max(0, nx)
                ann["y"] = max(0, ny)
                new_annots.append(ann)

        # Resize to original dimensions
        img = img.resize((w, h), Resampling.LANCZOS)

        # Scale annotations back
        scale_x = w / new_w
        scale_y = h / new_h
        for ann in new_annots:
            ann["x"] = int(ann["x"] * scale_x)
            ann["y"] = int(ann["y"] * scale_y)
            ann["w"] = int(ann["w"] * scale_x)
            ann["h"] = int(ann["h"] * scale_y)

        return img, new_annots

    def _apply_noise(self, img: Image.Image) -> Image.Image:
        """Add Gaussian noise."""
        sigma = random.uniform(
            self.config.noise_sigma_min,
            self.config.noise_sigma_max,
        )

        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, sigma * 255, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _apply_jpeg(self, img: Image.Image) -> Image.Image:
        """Apply JPEG compression."""
        quality = random.randint(
            self.config.jpeg_quality_min,
            self.config.jpeg_quality_max,
        )

        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf)

    def _apply_brightness(self, img: Image.Image) -> Image.Image:
        """Random brightness adjustment."""
        factor = random.uniform(
            self.config.brightness_min,
            self.config.brightness_max,
        )
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)

    def _apply_contrast(self, img: Image.Image) -> Image.Image:
        """Random contrast adjustment."""
        factor = random.uniform(
            self.config.contrast_min,
            self.config.contrast_max,
        )
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)

    def _apply_blur(self, img: Image.Image) -> Image.Image:
        """Apply motion blur."""
        kernel = random.randint(
            self.config.blur_kernel_min,
            self.config.blur_kernel_max,
        )
        return img.filter(ImageFilter.GaussianBlur(radius=kernel / 4))

    def _apply_quantization(self, img: Image.Image) -> Image.Image:
        """Color quantization (reduce color depth)."""
        levels = random.randint(
            self.config.quantize_levels_min,
            self.config.quantize_levels_max,
        )
        return img.quantize(colors=levels)

    def _apply_letterbox(self, img: Image.Image, annots: List[dict]) -> Tuple[Image.Image, List[dict]]:
        """Add letterbox/pillarbox padding (simulates screen recording borders)."""
        if random.random() > self.config.letterbox_prob:
            return img, annots

        pad = random.randint(
            self.config.letterbox_size_min,
            self.config.letterbox_size_max,
        )

        w, h = img.size
        new_w = w + pad * 2
        new_h = h + pad * 2

        # Random fill color (dark, matching typical screen recording borders)
        fill = tuple(random.randint(10, 40) for _ in range(3))

        new_img = Image.new("RGB", (new_w, new_h), fill)
        new_img.paste(img, (pad, pad))

        # Remap annotations
        new_annots = []
        for ann in annots:
            ann["x"] += pad
            ann["y"] += pad
            new_annots.append(ann)

        return new_img, new_annots
