# TODO — GUI YOLO Project Task Tracker

## Status Legend
- [ ] Not started
- [~] In progress
- [x] Done
- [!] Blocked
- [-] Deferred (future scope)

---

## Phase 1: Foundation

- [x] **P0** Project scaffold — directory structure, GOAL.md, DESIGN.md
- [x] **P0** `gui_classes.yaml` — COCO-style class definitions (17 GUI element types)
- [x] **P0** `train_nano.yaml` — Training config for yolo26n
- [x] **P0** `requirements.txt` — Python dependencies (playwright, pillow, numpy)
- [x] **P0** `package.json` — Playwright Node.js dependencies
- [x] **P0** `README.md` — Project documentation
- [x] **P0** `.gitignore`

## Phase 2: Synthetic Data Generator

- [x] **P0** `src/generator/layouts.py` — 6 layout templates (dashboard, form, list, grid, auth, settings, empty)
- [x] **P0** `src/generator/components.py` — 17 component definitions with sizing & styling
- [x] **P0** `src/generator/themes.py` — 4 themes (light/dark × flat/glass)
- [x] **P0** `src/generator/playwright_renderer.py` — Playwright headless browser + bbox extraction
- [x] **P0** `src/generator/scene_generator.py` — Main orchestrator: layout → theme → render
- [x] **P0** `src/generator/__init__.py` — Re-exports
- [x] **P0** `scripts/generate_dataset.py` — CLI with --num, --theme, --augment, --coco-json
- [ ] **P1** Install Playwright browsers: `playwright install chromium`

## Phase 3: Data Augmentation

- [x] **P0** `src/augment/pipeline.py` — 9 augmentations: perspective, crop, noise, JPEG, brightness, contrast, blur, quantization, letterbox
- [x] **P1** `scripts/augment_images.py` — Standalone augmentation script (legacy — for one-off re-augmentation of existing base images)
- [x] **P1** Switched to **training-time augmentation** (see `configs/train_nano.yaml`)
  - Baked-in variants removed from dataset (was 1800 images, now 600 base images)
  - COCO JSON regenerated with correct per-image dimensions
  - `generate_dataset.py --augment` default changed to 0
  - Training-time augments: HSV color jitter, rotation ±5°, shear ±2°, perspective, random crop/scale, mosaic, hflip
  - `flipud` disabled (vertical flip invalidates GUI semantics)
- [x] **P1** Dataset verification passes (0 errors, 600 images, 8188 annotations)

## Phase 4: COCO Conversion

- [x] **P0** `src/converter/coco.py` — COCO JSON + YOLO .txt converters
- [x] **P0** Dataset split (train/val) handled by `--output` flag in generate_dataset.py
- [ ] **P1** `scripts/verify_dataset.py` — Dataset validation script

## Phase 5: YOLO26 Training

- [x] **P0** `configs/train_nano.yaml` — Training config for yolo26n on GUI dataset
- [x] **P0** `scripts/train_nano.sh` — Training wrapper (verifies prerequisites, runs training + eval)
- [ ] **P1** Copy yolo26n.npz from yolo-mlx/models/
- [ ] **P1** Run training + evaluate on generated dataset
- [ ] **P1** Generate charts

## Phase 6: Iteration & Scale-up

- [-] **P2** Increase dataset to 20K+ images
- [-] **P2** Add Vue component generator (distinct from React)
- [-] **P2** Scale model: train yolo26s, yolo26m
- [-] **P2** Cross-framework validation (train React, test Vue)
- [-] **P2** Real-world screenshot validation set
- [-] **P2** Video/inference demo script
- [-] **P2** Model comparison: YOLO26 vs other models on GUI data

## Known Issues & Open Questions

1. **Playwright rendering of React/Vue SPAs** — Need to verify headless Chromium can render SPA content. May need `--no-sandbox` flags and/or Puppeteer as fallback.
2. **React vs Vue in headless** — Both need bundling (Vite build). Could generate raw HTML/CSS instead of SPAs to avoid build step complexity. **Decision pending.**
3. **COCO class ID mapping** — GUI class IDs must be unique and sequential. Need to define the master mapping.
4. **Label overlap** — Composite elements (cards, dialogs) contain basic elements (buttons inside cards). Need strategy: separate annotations for each visible element, or only the outermost container? **Decision pending.**
5. **Dataset size vs. model capacity** — How many images for yolo26n to reach mAP@0.5 > 0.75? Start with 5K, evaluate, then scale.
6. **Image resolution** — 640×640 is standard YOLO size but GUI elements can be small (icons, labels). Need to test if 640 is sufficient or if 800/1024 needed.
7. **Rare classes** — progress_bar (1), radio_button (1), textarea (3) — need more variety in these element types in the generator.

---

## Progress Log

### 2026-05-20
- Project scaffold created at `gui-yolo/` (sibling of `yolo-mlx/`)
- GOAL.md — objectives, success criteria, scope defined
- DESIGN.md — full architecture: 5 components (generator, renderer, augment, converter, training)
- TODO.md — 16 tasks across 6 phases, tracked with priorities
- Source code: 22 files, ~2577 lines of Python
  - `src/generator/` — 5 files: scene orchestrator, layout templates (6), component pool (17 types), themes (4), Playwright renderer
  - `src/augment/` — 1 file: 9-image augmentations with bbox remapping
  - `src/converter/` — 1 file: COCO JSON + YOLO .txt conversion
  - `configs/` — 2 files: GUI class definitions, training config
  - `scripts/` — 4 files: dataset generator CLI, augmentation script, training wrapper, dataset verifier
- All Python files pass syntax check
- **Next step**: Install Playwright + run first generation test

### 2026-05-20 (arithmetic)
- **Switched to training-time augmentation** (was baked-in)
  - Removed ~1200 baked-in augmented images from dataset
  - Regenerated COCO JSON with correct per-image dimensions (fixes 101 dimension mismatches)
  - `generate_dataset.py --augment` default changed to 0
  - `train_nano.yaml` updated with stronger training-time augments (rotation, shear, perspective, HSV)
  - Dataset: 600 base images (500 train + 100 val), 8188 annotations, 17 classes
  - Dataset verification: PASS (0 errors)
- Training: ran 20 epochs, best_fitness = 0.6401
- **Next step**: Retrain with training-time augments and evaluate on validation set
