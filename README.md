# gui-yolo — Synthetic GUI Dataset Generator for YOLO26 MLX

Generate thousands of synthetic GUI screenshots with precise bounding box annotations, then train YOLO26 Nano models using the MLX framework on Apple Silicon.

## Quick Start

### 1. Setup

```bash
cd gui-yolo

# Create venv and install dependencies
uv sync
source .venv/bin/activate

# Install Playwright browsers
playwright install chromium
```

### 2. Generate Dataset

```bash
# Generate 5000 scenes with 2 augmentation variants each
cd ../gui-yolo
python scripts/generate_dataset.py --num 5000 --augment 2 --coco-json --output datasets/gui/images/train --labels-dir datasets/gui/labels --verbose

# Generate validation set (different theme)
python scripts/generate_dataset.py --num 1000 --theme dark_glass --augment 2 --coco-json --output datasets/gui/images/val --labels-dir datasets/gui/labels
```

### 3. Train YOLO26 Nano

```bash
# Ensure yolo26n.npz exists in yolo-mlx/models/
cp ../yolo-mlx/models/yolo26n.npz models/

# Run training
bash scripts/train_nano.sh --epochs 50 --batch 32
```

### 4. Evaluate

```bash
python ../yolo-mlx/scripts/evaluate_coco_val.py \
    --data configs/gui_classes.yaml \
    --model models/yolo26n_gui.npz \
    --output results/yolo26_gui_evaluation.json
```

## Dataset Format

```
datasets/gui/
├── images/
│   ├── train/          # 15,000 images (5000 base × 3 variants)
│   │   ├── scene_000001.png
│   │   ├── scene_000001_aug1.png
│   │   └── ...
│   └── val/            # 3,000 images
├── labels/
│   ├── train/          # YOLO .txt files
│   │   ├── scene_000001.txt
│   │   └── ...
│   └── val/
├── _annotations.coco.json   # Full COCO format
└── classes.json             # Class ID mapping
```

## Classes (17 types)

| ID | Class | Type |
|----|-------|------|
| 0 | button | control |
| 1 | text_input | control |
| 2 | textarea | control |
| 3 | checkbox | control |
| 4 | radio_button | control |
| 5 | dropdown | control |
| 6 | slider | control |
| 7 | toggle_switch | control |
| 8 | label_text | text |
| 9 | heading | text |
| 10 | link | text |
| 11 | image_placeholder | media |
| 12 | icon_button | control |
| 13 | progress_bar | feedback |
| 14 | card | composite |
| 15 | dialog | composite |
| 16 | navigation_bar | composite |

## Architecture

```
Layout Templates (6)  →  Theme Selection (4)  →  Component Generation
                                                              ↓
                         COCO Converter  ←  Augmentation  ←  Playwright Render
```

See `docs/DESIGN.md` for full architecture documentation.

## Directory Structure

```
gui-yolo/
├── docs/                    # Project documentation
│   ├── GOAL.md              # Objectives & success criteria
│   ├── DESIGN.md            # Architecture & components
│   └── TODO.md              # Task tracking
├── src/
│   ├── generator/           # Scene generation pipeline
│   │   ├── scene_generator.py   # Main orchestrator
│   │   ├── layouts.py           # Layout templates
│   │   ├── components.py        # Component definitions
│   │   ├── themes.py            # Theme palettes
│   │   └── playwright_renderer.py  # Headless browser
│   ├── augment/             # Image augmentation
│   │   └── pipeline.py            # Augmentation pipeline
│   └── converter/           # Dataset format conversion
│       └── coco.py                  # COCO + YOLO converter
├── configs/                 # Configuration files
│   ├── gui_classes.yaml     # Class definitions
│   └── train_nano.yaml      # Training config
├── scripts/                 # CLI scripts
│   ├── generate_dataset.py  # Data generation
│   └── train_nano.sh        # Training wrapper
├── datasets/                # Generated dataset
├── models/                  # yolo26n.npz
├── results/                 # Training results
├── requirements.txt
├── package.json
└── README.md
```

## License

MIT — Part of the YOLO26 MLX Challenge exploration.
