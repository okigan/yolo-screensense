# DESIGN — Synthetic GUI Dataset & YOLO26 Training Pipeline

## Architecture Overview

```
┌─────────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  React / Vue App    │    │  Headless Chrome  │    │  BBox Extractor  │
│  (generated on fly) │───▶│  (Playwright)     │───▶│  (getBoundingRC) │
└─────────────────────┘    └──────────────────┘    └────────┬─────────┘
                                                            │
                                                            ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  COCO Dataset (base scenes only — no baked-in augments)                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                      │
│  │ images/     │  │ labels/     │  │ gui_classes.yaml                    │
│  │  train/     │  │  train/     │  │  (class map)                        │
│  │  val/       │  │  val/       │  └─────────────┘                      │
│  └─────────────┘  └─────────────┘                                      │
└──────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  yolo-mlx Training (already built)                                       │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │  yolo train data=gui_dataset.yaml                                │    │
│  │  → uses yolo26n.npz (converted from .pt)                         │    │
│  │  → applies training-time augmentations (train_nano.yaml)          │    │
│  │  → infinite variety each epoch                                    │    │
│  │  → outputs results/yolo26_gui_mlx.json                           │    │
│  └──────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────────┘
```

## Component 1: Synthetic UI Generator

### Framework: React & Vue via Playwright

Each generated scene is a complete HTML page rendered headlessly.

**Scene composition:**
- Pick a **layout template** (dashboard, form, list, grid, single-page, multi-section)
- Pick **components** to place from the component pool
- Pick a **theme** (light/dark × flat/glassmorphism)
- Apply **randomized styling** (colors, sizes, border-radius, shadows)
- Render in headless Chrome → screenshot + DOM tree

**Component pool (20+ types):**

| ID | Class | Description |
|----|-------|-------------|
| `btn` | `button` | Standard button |
| `btn-primary` | `primary-button` | Highlighted action button |
| `btn-icon` | `icon-button` | Button with icon only |
| `input-text` | `text-input` | Single-line text input |
| `input-password` | `password-input` | Password field (masked) |
| `textarea` | `textarea` | Multi-line text area |
| `label` | `label` | Text label / heading |
| `heading` | `heading` | H1-H3 heading |
| `link` | `link` | Hyperlink text |
| `image-placeholder` | `image-placeholder` | Image placeholder box |
| `checkbox` | `checkbox` | Checkbox control |
| `radio` | `radio-button` | Radio button group |
| `dropdown` | `dropdown` | Select/dropdown menu |
| `slider` | `slider` | Range slider |
| `toggle` | `toggle-switch` | On/off toggle |
| `progress` | `progress-bar` | Loading/progress bar |
| `card` | `card` | Content card container |
| `dialog` | `dialog` | Modal dialog overlay |
| `navbar` | `navigation-bar` | Top navigation bar |
| `sidebar` | `sidebar` | Side panel |
| `tab` | `tab` | Tab header |
| `tabs-container` | `tabs` | Tab content area |
| `tooltip` | `tooltip` | Hover tooltip |
| `breadcrumb` | `breadcrumb` | Breadcrumb trail |
| `notification` | `notification` | Toast/banner |
| `alert` | `alert` | Warning/error alert |
| `table` | `table` | Data table header |
| `avatar` | `avatar` | User avatar circle |
| `divider` | `divider` | Horizontal/vertical line |
| `spinner` | `spinner` | Loading indicator |

**Layout templates:**
- `dashboard`: sidebar + navbar + card grid
- `form`: single-column form with inputs + submit
- `list`: list items with actions
- `grid`: masonry-like image/content grid
- `auth`: login/register form
- `settings`: grouped settings sections
- `empty`: minimal single element per image

**Themes:**
- `light-flat`: white bg, subtle shadows, vibrant accents
- `dark-flat`: dark bg, flat colors, high contrast
- `light-glass`: white bg, frosted glass panels, blur effects
- `dark-glass`: dark bg, translucent panels, neon accents

### Generation Pipeline

```python
generate_scene()
  ├→ pick_layout_template()          # weighted random
  ├→ pick_theme()                    # uniform random
  ├→ pick_component_pool(theme)      # theme-appropriate components
  ├→ compose_html(layout, components, theme)  # build HTML/CSS
  ├→ render_in_playwright(html)      # headless Chrome
  ├→ extract_bboxes_from_dom()       # getBoundingClientRect()
  └→ return (image_path, bboxes, classes)
```

## Component 2: Training-Time Augmentation

Augmentations are applied **during training** (not at data generation time).
This provides infinite variety — the model never sees the same augmented
version of an image twice.

**Augmentation config** in `configs/train_nano.yaml`:

| Augmentation | Params | Purpose |
|--------------|--------|---------|
| HSV color jitter | H±0.015, S×0.7, V×0.4 | Simulate display calibration variance |
| Random rotation | ±5° | Simulate camera/screen angle |
| Random shear | ±2° | Simulate perspective |
| Perspective transform | 0.01 | Simulate camera tilt |
| Random crop + scale | 0.5–1.5× | Simulate framing variance |
| Horizontal flip | 50% | Augment left/right symmetric elements |
| Mosaic | 100% | Composite training images |
| Vertical flip | 0% | **Disabled** — invalidates GUI semantics |

Legacy augmentation pipeline (`src/augment/pipeline.py`) is kept as a
standalone utility (`scripts/augment_images.py`) for one-off re-augmentation.

**Why training-time over baked-in:**
- No COCO JSON dimension mismatches
- Infinite variety per epoch
- Configurable without regenerating the dataset
- Smaller dataset on disk

## Component 3: COCO Converter

Converts synthetic annotations to COCO format for yolo-mlx compatibility.

**COCO fields:**
- `images`: {id, file_name, width, height}
- `annotations`: {id, image_id, category_id, bbox: [x,y,w,h], area, segmentation, iscrowd}
- `categories`: {id, name, supercategory}

**Label format (YOLO-style .txt files, one per image):**
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized to [0, 1].

## Component 4: Dataset Layout

```
datasets/gui/
├── gui_classes.yaml        # COCO-style class definitions
├── images/
│   ├── train/              # 500 base images (PNG, 800×600)
│   │   ├── scene_00000.png
│   │   ├── scene_00001.png
│   │   └── ...
│   └── val/                # 100 base images
│       ├── scene_00000.png
│       └── ...
└── _annotations.coco.json  # Full COCO JSON (for evaluation)
```

**Dataset split strategy:**
- 80% train (500), 20% val (100)
- Split at **scene level** (not image level) to prevent data leakage
- Each scene generates **1 base image only** (no baked-in augmented variants)
- Training-time augmentations provide infinite variety via `train_nano.yaml`

## Component 5: YOLO26 Training

Uses the existing `yolo-mlx` training pipeline.

**Training config (`configs/train_gui_nano.yaml`):**
- Data: `datasets/gui/gui_classes.yaml`
- Model: `models/yolo26n.npz`
- Epochs: 50 (increase if mAP is low)
- Batch: 32 (nano model fits in memory)
- Img size: 640
- LR: auto-calculated from batch/nc
- Optimizer: AdamW (short run)

## Directory Structure

```
gui-yolo/
├── docs/
│   ├── GOAL.md              # This project's objective & success criteria
│   ├── DESIGN.md            # This file — architecture & components
│   └── TODO.md              # Task tracking & progress
├── src/
│   ├── __init__.py
│   ├── generator/
│   │   ├── __init__.py      # Main scene generator
│   │   ├── layouts.py       # Layout template definitions
│   │   ├── components.py    # Component pool & styling
│   │   ├── themes.py        # Theme color palettes & styles
│   │   └── playwright_renderer.py  # Headless browser rendering + bbox capture
│   ├── augment/
│   │   ├── __init__.py
│   │   └── pipeline.py      # Augmentation pipeline (legacy utility)
│   └── converter/
│       ├── __init__.py
│       └── coco.py          # COCO format converter
├── configs/
│   ├── gui_classes.yaml     # GUI class definitions (COCO format)
│   └── train_nano.yaml      # YOLO26 Nano training config + augments
├── scripts/
│   ├── generate_dataset.py  # Main data generation script (base scenes only)
│   ├── augment_images.py    # Legacy augmentation script (one-off use)
│   ├── train_gui_mlx.py     # Python training launcher
│   ├── train_nano.sh        # Training wrapper script
│   └── verify_dataset.py    # Dataset integrity verifier
├── datasets/                # Generated dataset (base scenes only)
├── models/                  # yolo26n.npz (copied from yolo-mlx)
├── results/                 # Training results & charts
├── requirements.txt         # Python dependencies
├── package.json             # Playwright node deps
└── README.md
```

## Technology Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| UI generation | React + Vue | Popular frameworks, distinct visual patterns |
| Rendering | Playwright (Chromium) | Headless, full DOM access, screenshot support |
| BBox extraction | `element.getBoundingClientRect()` | Native, precise |
| Image augmentation | Albumentations / PIL | Rich augmentation library |
| Dataset format | COCO + YOLO .txt | Compatible with yolo-mlx |
| Training | yolo-mlx (Python) | Already built |
| Model | YOLO26 Nano | Fast, starts small |

## Key Design Decisions

1. **COCO format** — directly compatible with yolo-mlx training scripts; can also evaluate with `pycocotools`
2. **YOLO .txt labels** — standard for YOLO training; one file per image
3. **640×640 images** — standard YOLO input size; matches yolo-mlx defaults
4. **Playwright over Puppeteer** — better element handle management, more reliable for React/Vue SPA rendering
5. **Augmentation separate from generation** — allows generating base scenes once, then applying many augmentation variants
6. **Start with nano** — quick iteration; scale to s/m if mAP targets aren't met
