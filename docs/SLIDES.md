---
marp: true
theme: gaia
paginate: true
backgroundColor: #1a1a2e
color: #eaeaea
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
  }
  section.lead {
    background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
  }
  h1 { color: #e94560; font-size: 2.2em; }
  h2 { color: #53d8fb; }
  h3 { color: #f8c555; }
  table { font-size: 0.85em; }
  table th { background: #0f3460; color: #53d8fb; }
  table td { background: #16213e; }
  code { background: #0f3460; color: #53d8fb; padding: 2px 6px; border-radius: 3px; }
  pre { font-size: 0.7em; background: #0f3460 !important; }
  strong { color: #e94560; }
  a { color: #53d8fb; }
  blockquote { border-left: 4px solid #e94560; background: rgba(15,52,96,0.5); padding: 0.5em 1em; }
  img { border-radius: 8px; }
---

# ScreenSense

## Real-Time GUI Element Detection for Computer Use Automation

**YOLO26 MLX Build Challenge — Enterprise Track**

<!--
NARRATOR: Hi, I'm presenting ScreenSense — a real-time GUI element detection
framework built with YOLO26 MLX for the Enterprise track.
-->

---

## The Problem

### Machines Need Eyes for GUIs

- **Computer Use Agents** (Claude, GPT-4V) need to identify clickable elements
- **UI Testing Automation** requires element localization without DOM access
- **Accessibility Auditing** needs real-time control identification
- **RPA (Robotic Process Automation)** breaks when selectors change

> Current approaches rely on DOM/accessibility trees — which are still
> unavailable in many contexts (remote desktops, embedded systems, game UIs).
> Cloud-based vision APIs add latency and privacy risk.

**What if we could just *look* at the screen — locally, in real-time, on-device?**

<!--
NARRATOR: The problem we're solving is straightforward. Every computer use agent,
every UI testing framework, every accessibility tool needs to find buttons,
checkboxes, text inputs on screen. Today they use DOM selectors or accessibility
APIs — but those break constantly, don't work on remote desktops, and aren't
available for game UIs or embedded systems. What if we could just look at the
screen like a human does and identify every interactive element in real-time?
-->

---

## The Solution

### ScreenSense: On-Device GUI Element Detection

![Solution diagram](diagrams/solution.png)

**Demo: Detection on generated UI layout** — model identifies all 17 element
types on a synthetically rendered settings/email/dashboard page.
![Generated UI detection demo](videos/webai-video.mov)

- Runs **100% on-device** — no cloud, no latency, no privacy concerns
- Works on **any application** — no DOM access required
- **17 GUI element classes** covering all standard controls

<!--
NARRATOR: Our solution is ScreenSense — a YOLO26 medium model fine-tuned
specifically for GUI element detection. It takes a screen capture, runs inference
entirely on Apple Silicon GPU in about 288 milliseconds, and outputs structured
bounding boxes with class labels and confidence scores. It works on any
application — email clients, settings panels, web apps — without needing DOM
access or platform-specific APIs. The model is 84 megabytes, runs locally, and
detects 17 different GUI element types.
-->

---

## Supported Element Classes

### 17 GUI Element Types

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

Covers the **full vocabulary** of modern GUI interactions.

<!--
NARRATOR: We detect 17 element types organized into basic controls and composite
components. Basic controls are the interactive elements — buttons, text inputs,
checkboxes, radio buttons, dropdowns, sliders, and toggles. Composite components
are the structural elements — headings, labels, links, cards, dialogs, and
navigation bars. Together these cover the full vocabulary of modern GUI design.
-->

---

## Synthetic Data Pipeline

### How We Train Without Manual Labeling

![Pipeline diagram](diagrams/pipeline.png)

- **Zero manual annotation** — labels extracted from DOM after render
- **8 visual themes** — light, dark, glass, macOS variants
- **6+ layout types** — email, tasks, dashboard, settings, accounts, feedback
- **2000 train + 200 val** scenes generated in ~10 minutes

<!--
NARRATOR: The key innovation is our synthetic data pipeline. We don't manually
label anything. We define HTML templates with semantic data-gui attributes,
render them in headless Chromium via Playwright, then extract pixel-perfect
bounding boxes using getBoundingClientRect. This gives us perfectly labeled data
for free. We generate 2000 training images across 8 visual themes and 6 layout
types in about 10 minutes. The themes include light and dark variants, frosted
glass effects, and macOS-native styles — so the model generalizes across
different UI aesthetics.
-->

---

## Training on Apple Silicon

### From Scratch to Production in Hours

| Parameter | Value |
|---|---|
| Architecture | YOLO26-Medium |
| Parameters | 22M |
| Training images | 2,000 synthetic |
| Validation images | 200 synthetic |
| Image size | 640x640 |
| Batch size | 8 (effective 64 via grad accum) |
| Optimizer | AdamW |
| Hardware | Apple M1 Max, 64GB |
| Training time | ~7.5 hours (100 epochs) |

**Entire pipeline runs on a single MacBook Pro** — no cloud GPU needed.

<!--
NARRATOR: Training runs entirely on a single MacBook Pro with an M1 Max chip. We
use YOLO26-Medium with 22 million parameters, trained from scratch using AdamW
with gradient accumulation to an effective batch size of 64. The entire training
takes about 7.5 hours for 100 epochs. No cloud GPUs, no CUDA, no multi-node
clusters — just one laptop and the MLX framework optimized for Apple Silicon.
-->

---

## Model Card — Results

### Final Model Performance

| Metric | Value |
|---|---|
| **mAP50** | 0.903 |
| **mAP50-95** | 0.556 |
| **Precision** | 0.834 |
| **Recall** | 0.947 |
| **Model size** | 84 MB |
| **Inference** | ~288ms/frame |
| **Classes** | 17 |

### Key Characteristics

- High recall (94.7%) — finds nearly all elements
- High precision (83.4%) — very few false positives
- Runs at ~3.5 FPS on M1 Max for live detection

<!--
NARRATOR: The final model achieves 90.3% mAP at IoU 0.5, with 83% precision and
95% recall. That means it finds nearly every GUI element on screen with very few
false positives. At 84 megabytes and 288 milliseconds per frame, it's practical
for real-time applications — running at about 3.5 frames per second on an M1
Max. This is fast enough for computer use agents that operate at human-like
speeds.
-->

---

## Live Demo

### Real-Time Detection on Any Application

**Demo: Live screen capture detection** — model runs on a real desktop,
detecting buttons, checkboxes, text inputs, and other controls in real-time.
![Live screen capture detection demo](videos/controls-demo.mov)

![Live demo flow](diagrams/live_demo.png)

- Interactive region selection (drag to resize)
- Adjustable confidence threshold (up/down keys)
- Works on any window — email, browser, IDE, settings

<!--
NARRATOR: Here's the live demo running on a real email client. The model detects
checkboxes, buttons, text labels, and other elements in real-time. You can
interactively adjust the capture region and confidence threshold. It works on any
application — I can point it at my email, my browser, system settings, or even
this presentation. No special integration needed — it just looks at pixels.
-->

---

## Enterprise Use Cases

### Where This Solves Business Problems

| Use Case | How ScreenSense Helps |
|---|---|
| **UI Test Automation** | Visual regression — detect if buttons moved or disappeared |
| **Computer Use Agents** | Provide grounding for LLM-based automation |
| **Accessibility Audit** | Verify all controls are visible & properly sized |
| **RPA Resilience** | Selector-free element location survives UI redesigns |
| **App Analytics** | Heatmap which controls users interact with |
| **Cross-Platform QA** | Same model works on macOS, Windows (via screenshot), web |

<!--
NARRATOR: For enterprise, this solves several real problems. UI test automation
teams can detect visual regressions without brittle selectors. Computer use
agents get reliable element grounding. Accessibility teams can verify controls
meet size requirements. RPA workflows survive UI redesigns because they locate
elements visually, not by CSS path. And because it works on screenshots, it's
cross-platform — the same model works on macOS, Windows remote desktops, or
mobile emulators.
-->

---

## Easy Adaptation

### Retrain for Your Domain in Hours

![Adaptation flow](diagrams/adaptation.png)

**Adapt to:**

- Custom enterprise UI frameworks (Salesforce, SAP, etc.)
- Mobile app interfaces
- Game UIs / non-standard controls
- Industry-specific dashboards (SCADA, medical, etc.)

The synthetic pipeline means **zero manual labeling** for new domains.

<!--
NARRATOR: The framework is designed for easy adaptation. Need to detect
Salesforce-specific components? Define your classes, create HTML templates that
match your UI, generate synthetic data in 10 minutes, and train in 7.5 hours. No
manual labeling required — ever. This makes it practical to build custom
detectors for any enterprise UI — SAP, Workday, internal tools, even SCADA
dashboards or medical device interfaces.
-->

---

## Architecture Summary

### Full Stack — All Open Source, All On-Device

![Architecture](diagrams/architecture.png)

- **Generator**: Playwright + semantic HTML → pixel-perfect labels
- **Trainer**: MLX on Metal GPU, gradient accumulation, ModelEMA
- **Predictor**: Real-time screen capture with live visualization

<!--
NARRATOR: To summarize the architecture — it's three components. The Generator
creates perfectly labeled synthetic data using Playwright and semantic HTML. The
Trainer runs YOLO26 on Apple Silicon via MLX with gradient accumulation and model
EMA. And the Predictor does real-time screen capture with live bounding box
visualization. Everything is open source, everything runs on-device, and the
entire pipeline — from data generation to live inference — works on a single
MacBook.
-->

---

## Why YOLO26 MLX

### The Right Model for On-Device GUI Detection

| Feature | Why It Matters |
|---|---|
| **MLX native** | No PyTorch→CoreML conversion, direct Metal GPU |
| **Unified memory** | No CPU↔GPU copies on Apple Silicon |
| **Multiple scales** | nano→xlarge, pick speed vs accuracy tradeoff |
| **Real-time capable** | 288ms for medium, ~50ms for nano |
| **Open weights** | Full control, no API dependencies |

YOLO26 MLX is purpose-built for this: fast, local, private, adaptable.

<!--
NARRATOR: Why YOLO26 MLX specifically? It's native to Apple Silicon — no
conversion layers, no compatibility shims. It uses unified memory so there's no
copying between CPU and GPU. It comes in multiple scales so you can trade speed
for accuracy depending on your use case. And it's fully open source with open
weights — no API keys, no cloud dependencies, complete privacy. For on-device GUI
detection, this is exactly the right tool.
-->

---

## Summary & Next Steps

### What We Built

✓ End-to-end framework for GUI element detection
✓ Synthetic data pipeline — zero manual labeling
✓ YOLO26-Medium trained on 17 GUI element classes
✓ Real-time live demo at ~3.5 FPS
✓ 90.3% mAP50, 83.4% precision, 94.7% recall
✓ 100% on-device, Apple Silicon native

### What's Next

- Integration with computer use agents (Claude, GPT-4V)
- Mobile UI detection (iOS/Android screenshots)
- Temporal tracking for interaction recording/replay
- CoreML export for production deployment

---

**GitHub**: `github.com/okigan/yolo-screensense`
**Hardware**: Apple M1 Max, 64GB
**Model**: YOLO26-Medium (84MB)
**#YOLOMLX**

<!--
NARRATOR: To wrap up — we built a complete framework for GUI element detection
using YOLO26 MLX. Zero manual labeling, trains in hours on a laptop, and runs in
real-time for live detection. It achieves over 90% mAP with high precision and
recall across 17 GUI element types. The next steps are integrating with computer
use agents, expanding to mobile UIs, and adding temporal tracking for interaction
recording. Everything is open source and runs entirely on-device. Thank you.
-->
