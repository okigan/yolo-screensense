# STYLE — Coding Conventions & Tech Choices

## Package Management

**Primary: `uv`** — faster than pip, deterministic, lockfiles.

```bash
# Create project (sibling to yolo-mlx, which uses venv)
cd gui-yolo
uv venv

# Activate
source .venv/bin/activate   # same as venv

# Install from requirements.txt
uv pip install -r requirements.txt

# Add a dependency
uv pip add Pillow numpy

# Lock file
uv pip compile requirements.txt -o requirements.lock

# Sync from lock
uv pip sync requirements.lock
```

**Why uv over pip + venv:**
- 10-100x faster dependency resolution
- Native `uv.lock` for reproducible builds
- Single binary, no Python version management needed
- `uv run` for one-off commands without activation

**Why not uv alongside yolo-mlx:**
- yolo-mlx has its own `.venv` with specific deps (mlx, torch, ultralytics)
- Keep them separate — gui-yolo has lighter deps (playwright, pillow, numpy)
- No cross-contamination of package versions

## Web Framework — FastAPI (Conditional)

**Decision: Use FastAPI if a web interface is needed, skip otherwise.**

```
Use FastAPI when:
  ✓ Need a web UI for dataset exploration (browse generated scenes)
  ✓ Need an API for the generator (trigger generation, query status)
  ✓ Want to serve preview images for annotation review
  ✓ Need integration with other web services

Skip FastAPI when:
  ✓ Pure CLI workflow (generate → train → evaluate)
  ✓ All interaction is through scripts + yolo-mlx CLI
  ✓ No need for remote generation or web dashboard
```

**Current status: Skip.** No web interface needed for MVP. The generator is CLI-driven, outputs to files, and yolo-mlx handles training via CLI.

**If added later:**
```
src/web/
├── __init__.py
├── main.py              # FastAPI app
├── routes/
│   ├── generate.py      # POST /generate, GET /status
│   ├── dataset.py       # GET /images, GET /classes
│   └── train.py         # POST /train, GET /results
├── services/
│   └── generator.py     # Business logic, calls SceneGenerator
└── schemas.py           # Pydantic models
```

## Python Style

### File Layout

```python
"""Module docstring — one-liner description."""

# Standard library imports
import os
import random
from dataclasses import dataclass

# Third-party imports
import numpy as np
from PIL import Image

# Local imports (absolute from project root)
from ..themes import Theme
from .layouts import PlacedComponent


# ── Constants ──────────────────────────────────────────────────────────────

# ── Classes ────────────────────────────────────────────────────────────────

# ── Functions ──────────────────────────────────────────────────────────────
```

### Naming Conventions

| Element | Convention | Example |
|---------|-----------|---------|
| Modules | `snake_case` | `playwright_renderer.py` |
| Classes | `PascalCase` | `SceneGenerator` |
| Functions | `snake_case` | `generate_layout()` |
| Constants | `UPPER_SNAKE_CASE` | `CLASS_ID_MAP` |
| Private vars | `_leading_underscore` | `_page_count` |
| Type hints | Required on all public APIs | `def render(self, html: str) -> Image.Image` |

### Docstrings

Google style, one-liner for small functions, full for public APIs:

```python
def generate_layout(layout_name: str, theme: Theme, width: int, height: int) -> List[PlacedComponent]:
    """Generate component placements for a layout.

    Args:
        layout_name: Layout template name (e.g., 'dashboard')
        theme: Theme definition for colors and fonts
        width: Image width in pixels
        height: Image height in pixels

    Returns:
        List of PlacedComponent with positions and styles
    """
```

### Error Handling

- Fail fast with `ValueError`/`TypeError` for invalid arguments
- Use `Optional` return types for recoverable failures
- Log warnings for non-fatal issues (e.g., failed bbox extraction)
- Never silently swallow exceptions — always `raise` or log

```python
def get_theme(name: str) -> Optional[Theme]:
    theme = THEMES.get(name)
    if theme is None:
        raise ValueError(f"Unknown theme: {name!r}. Available: {list(THEMES.keys())}")
    return theme
```

## Testing

- No test framework yet — smoke test via `generate_dataset.py --num 5`
- Add `pytest` when code stabilizes
- Test files: `tests/test_<module>.py`

## Code Organization

### Source Structure

```
src/
├── <package>/
│   ├── __init__.py    # Public exports only (re-exports, not implementation)
│   ├── module.py      # One file per logical concern
│   └── module.py      # Don't split a module across multiple files unless >300 lines
```

### Scripts vs Source

- `scripts/` — CLI entry points (main() functions, argparse)
- `src/` — library code (classes, functions, utilities)
- No circular dependencies between src modules
- Scripts import from src, never the reverse

## Data Format Conventions

### Annotations
- Always absolute pixel coordinates in internal representation
- Convert to normalized [0,1] only at output time (YOLO .txt)
- Always store `class_name` alongside `class_id` for debugging
- Filter out annotations with `w <= 0` or `h <= 0`

### Images
- PNG output (lossless, preserves text sharpness)
- RGB mode (no alpha channel)
- Dimensions match the `imgsz` config (640 default)

### Config Files
- YAML for structured config (layout weights, theme params)
- Minimal JSON for class maps and COCO annotations
- Comments in YAML are encouraged for human readability

## Git Conventions

- Commits: `type: description` (e.g., `feat: add perspective augmentation`)
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`
- Generated dataset files: gitignored
- Models: gitignored (downloaded/cached, not versioned)
- Docs: committed, keep in sync with code changes

## Tech Stack Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Python env | `uv` (vvenv) | Fast, reproducible, lockfiles |
| Web framework | FastAPI (conditional) | Only if web UI needed |
| Headless browser | Playwright | Better element handles than Puppeteer |
| Image processing | PIL (Pillow) | Simple, no heavy dependencies |
| Array ops | NumPy | Standard, lightweight |
| Dataset format | COCO + YOLO .txt | Compatible with yolo-mlx |
| Training framework | yolo-mlx (already built) | Leverage existing MLX pipeline |
| Linting | `ruff` (if added later) | Fast, single-tool Python linter |
| Type checking | `mypy` (if added later) | Optional but recommended for larger codebase |
