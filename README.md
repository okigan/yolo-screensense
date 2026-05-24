# ScreenSense — Real-Time GUI Element Detection on Apple Silicon

> On-device GUI element detection using YOLO26 MLX. Detects 17 UI control types
> in real-time from screen captures — no DOM access, no cloud APIs, no privacy
> trade-offs.

**YOLO26 MLX Build Challenge — Enterprise Track** | `#YOLOMLX`

## What It Does

ScreenSense takes a screenshot of any application and detects all interactive
GUI elements (buttons, checkboxes, text inputs, dropdowns, etc.) with bounding
boxes, class labels, and confidence scores. It runs entirely on-device using
Apple Silicon's Metal GPU via MLX.

**Use cases:** Computer use agents, UI test automation, accessibility auditing,
RPA resilience, cross-platform QA.

## Demo

| Live screen capture detection | Generated UI layout detection |
|---|---|
| ![controls-demo](docs/videos/controls-demo.mov) | ![webai-video](docs/videos/webai-video.mov) |

## Model Performance

| Metric | Value |
|---|---|
| **mAP50** | 0.903 |
| **mAP50-95** | 0.556 |
| **Precision** | 0.834 |
| **Recall** | 0.947 |
| **Model size** | 84 MB |
| **Inference** | ~288ms/frame (M1 Max) |
| **Classes** | 17 |

## Hardware

- Apple M1 Max, 64GB unified RAM
- macOS (Metal GPU via MLX)
- Training: ~7.5 hours for 100 epochs on a single MacBook Pro

## Model Variant

- **YOLO26-Medium** (22M parameters)
- Trained from scratch on 2,000 synthetic GUI scenes
- Available scales: nano (~50ms) → medium (~288ms) → xlarge

## Quick Start

```bash
# Clone and setup
git clone https://github.com/okigan/yolo-screensense.git
cd yolo-screensense

# Install dependencies (requires uv, Node.js)
npm install        # installs uv deps + Playwright
source .venv/bin/activate

# Generate synthetic dataset
npm run generate:all

# Train from scratch (medium model)
npm run train:medium

# Run live demo
npm run demo:live:medium
```

## How It Works

1. **Generate** — Playwright renders semantic HTML with `data-gui` attributes,
   extracts pixel-perfect bboxes via `getBoundingClientRect()`. Zero manual
   labeling.
2. **Train** — YOLO26-Medium on MLX with AdamW, gradient accumulation (effective
   batch 64), ModelEMA. 100 epochs on Metal GPU.
3. **Predict** — Real-time screen capture → inference → live bounding box overlay.
   Interactive region selection and confidence threshold adjustment.

## Supported Element Classes (17)

| Basic Controls | Composite Components |
|---|---|
| `button` | `label_text` |
| `text_input` | `heading` |
| `textarea` | `link` |
| `checkbox` | `image_placeholder` |
| `radio_button` | `icon_button` |
| `dropdown` | `progress_bar` |
| `slider` | `card` |
| `toggle_switch` | `dialog` |
| | `navigation_bar` |

## Key npm Scripts

| Script | Description |
|---|---|
| `npm run generate:all` | Generate train + val datasets |
| `npm run train:medium` | Train YOLO26-Medium from scratch |
| `npm run demo:live:medium` | Live screen capture detection |
| `npm run slides` | Export presentation to PPTX |
| `npm run verify` | Validate dataset integrity |

## Project Structure

```
gui-yolo/
├── src/
│   ├── generator/       # Synthetic data pipeline (Playwright)
│   ├── yolo26mlx/       # MLX YOLO26 implementation
│   │   ├── engine/      # Trainer, predictor, validator
│   │   ├── nn/          # Model architecture
│   │   └── data/        # COCO dataset loader
│   ├── augment/         # Image augmentation
│   └── converter/       # COCO format converter
├── scripts/             # CLI entry points
├── configs/             # Training & class configs
├── datasets/gui/        # Generated dataset
├── models/              # Pre-trained YOLO26 weights
├── runs/train/gui/      # Training checkpoints
└── docs/                # Slides, diagrams, design docs
```

## Hackathon Checklist

- [x] Uses YOLO26 MLX (Medium variant, trained from scratch)
- [x] Runs 100% on Apple Silicon (M1 Max, Metal GPU)
- [x] Public GitHub repo
- [x] 60-second demo video
- [x] README with model variant, hardware, how to run
- [x] Presentation slides (Marp → PPTX)
- [x] Social post with #YOLOMLX

## License

MIT
