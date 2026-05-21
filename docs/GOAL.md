# GOAL — GUI Element Detection with YOLO26 MLX

## Objective

Build a YOLO26 Nano model trained on **synthetically generated GUI screenshots** that can detect and classify UI elements (both basic controls and composite components) from screen captures, video frames, and screencasts in real time using Apple Silicon's MLX framework.

## Problem Statement

Existing object detectors don't understand GUI semantics. They can spot a rectangle but can't tell it's a "Submit button" vs. a "Progress bar" vs. a "Card component." This limits applications in:

- **Accessibility tooling** — auto-generate ARIA annotations from screenshots
- **UI testing & automation** — locate clickable elements in screenshots/videos
- **UX analytics** — understand layout patterns from screen recordings
- **App documentation** — auto-generate screenshots with labeled elements

## Why Synthetic Data?

- **Infinite variety** — infinite combinations of layouts, themes, frameworks, colors
- **Perfect annotations** — bounding boxes come from the DOM tree, zero manual labeling
- **Controlled stress testing** — inject perspective distortion, noise, blur, compression artifacts
- **Reproducibility** — deterministic generation pipeline
- **No privacy issues** — no real user data

## Approach

1. **Generate synthetic UIs** using React/Vue rendered in a headless browser
2. **Capture screenshots** + DOM element bounding boxes automatically
3. **Augment** images with perspective distortion, pixel noise, compression
4. **Export** to COCO dataset format (compatible with yolo-mlx training pipeline)
5. **Train** YOLO26 Nano (`yolo26n`) on the GUI dataset via MLX
6. **Benchmark** inference latency, throughput, mAP on held-out synthetic screenshots

## Success Criteria

| Metric | Target |
|--------|--------|
| mAP@0.5 on held-out synthetic set | > 0.75 |
| mAP@0.5:0.95 on held-out synthetic set | > 0.50 |
| Training time (yolo26n, 50 epochs, Apple Silicon) | < 30 min |
| Inference latency (single image, yolo26n, Apple Silicon) | < 50 ms |
| Classes detected (minimum) | 20+ distinct GUI element types |

## Scope (MVP)

- Frameworks: React (JSX), Vue (SFC)
- Themes: light/dark + 2 visual styles (flat, glassmorphism)
- Elements: 20+ basic + composite GUI labels
- Dataset size: 10,000+ training images
- Model: yolo26n (nano) — scale up to s/m later
- Output: COCO-format dataset + trained `.npz` model

## Out of Scope (Future)

- Real-world screenshots (user photos, non-synthetic)
- Multiple frameworks beyond React/Vue
- Segmentation (instance masks)
- Video tracking / temporal consistency
- Cross-framework generalization testing
- Human-labeled validation set
