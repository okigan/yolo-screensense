# Copyright (c) 2026 webAI, Inc.
"""
Multi-Head YOLO Detection Model — Shared Backbone + Multiple Detect Heads.

Single forward pass through a shared backbone/neck, then fan out to multiple
Detect heads with different class counts (nc) for multi-label inference.

YAML schema:
    nc: 88                         # total global classes
    backbone:
      - [-1, 1, Conv, [64, 3, 2]]
      ...
    neck:
      - [10, 1, Upsample, [None, 2, nearest]]
      ...
    heads:
      coco_head:
        type: Detect
        nc: 80
        from_neck: 10              # index into saved neck outputs
      ppe_head:
        type: Detect
        nc: 8
        from_neck: 10

Usage:
    >>> from yolo26mlx.nn.multi_head_model import MultiHeadDetectionModel
    >>> model = MultiHeadDetectionModel("configs/multi_head.yaml")
    >>> outputs = model(image)       # {"coco_head": (B,N,6), "ppe_head": (B,M,6)}
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .modules import Detect
from .tasks import ModuleList, Sequential, parse_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Multi-head config helpers
# ---------------------------------------------------------------------------


class _HeadConfig:
    """Configuration for a single detection head in the ensemble."""

    def __init__(self, name: str, cfg: dict):
        self.name: str = name
        self.head_type: str = cfg.get("type", "Detect")
        self.nc: int = cfg.get("nc", 80)
        self.from_neck: int | list[int] = cfg.get("from_neck", -1)
        self.reg_max: int = cfg.get("reg_max", 1)
        self.end2end: bool = cfg.get("end2end", True)

    def __repr__(self) -> str:
        return f"_HeadConfig({self.name}, nc={self.nc})"


# ---------------------------------------------------------------------------
# Multi-head parser
# ---------------------------------------------------------------------------


def parse_multi_head(
    cfg: dict, ch: list[int], verbose: bool = True
) -> tuple[dict[str, Detect], dict[str, int | list[int]]]:
    """Parse the `heads` section of a multi-head YAML config.

    Builds a Detect head for each named entry in the ``heads`` dict.
    Each head is given its ``nc`` (number of classes) and ``from_neck``
    index pointing to the shared neck output it should receive.

    Args:
        cfg: Parsed YAML config dict containing ``heads`` key.
        ch: Current channel list after backbone+neck parsing.
        verbose: Print head layer info.

    Returns:
        heads: Dict of {head_name: Detect module}
        head_from_neck: Dict of {head_name: from_neck index}
    """
    heads_cfg = cfg.get("heads", {})
    if not heads_cfg:
        if verbose:
            logger.warning("No heads defined in multi-head config")
        return {}, {}

    reg_max = cfg.get("reg_max", 1)
    end2end = cfg.get("end2end", True)

    heads: dict[str, Detect] = {}
    head_from_neck: dict[str, int | list[int]] = {}

    if verbose:
        logger.info(
            f"\n{'':>3}{'Head':<25}{'nc':>5}  {'from_neck':>12}  {'type'}"
        )

    for head_name, head_cfg in heads_cfg.items():
        head_type = head_cfg.get("type", "Detect")
        nc = head_cfg.get("nc", 80)
        from_neck = head_cfg.get("from_neck", -1)
        reg_max = head_cfg.get("reg_max", reg_max)
        end2end_h = head_cfg.get("end2end", end2end)

        if head_type == "Detect":
            # Detect needs ch_list: channels from each neck output level
            if isinstance(from_neck, int):
                neck_idx = [from_neck]
            else:
                neck_idx = list(from_neck)

            # Build ch_list from the given neck indices
            ch_list = [ch[n] for n in neck_idx if n < len(ch) and ch[n] > 0]
            if not ch_list:
                # Fallback: use all positive channel outputs
                ch_list = [c for c in ch if c > 0]
                neck_idx = [i for i, c in enumerate(ch) if c > 0]

            head = Detect(nc=nc, reg_max=reg_max, end2end=end2end_h, ch=tuple(ch_list), shared_c3=True)
            heads[head_name] = head
            # Keep original neck indices (not converted to channel indices)
            head_from_neck[head_name] = neck_idx

            if verbose:
                logger.info(
                    f"{head_name:<25}{nc:>5}  {neck_idx!s:>12}  Detect"
                )
        else:
            raise ValueError(f"Unsupported head type: {head_type}")

    return heads, head_from_neck


# ---------------------------------------------------------------------------
# MultiHeadDetectionModel
# ---------------------------------------------------------------------------


class MultiHeadDetectionModel(nn.Module):
    """Shared-Backbone Multi-Head YOLO Detection Model.

    Single forward pass through shared backbone+neck, then fan out to
    multiple Detect heads with different class counts.

    Example YAML:
        nc: 88
        backbone:
          - [-1, 1, Conv, [64, 3, 2]]
          - [-1, 1, Conv, [128, 3, 2]]
          - [-1, 1, C3k2, [256]]
        neck:
          - [2, 1, Upsample, [None, 2, nearest]]
          - [3, 1, C3k2, [256]]
        heads:
          coco_head:
            type: Detect
            nc: 80
            from_neck: 3
          ppe_head:
            type: Detect
            nc: 8
            from_neck: 3

    Attributes:
        cfg: Parsed config dict.
        backbone_neck: ModuleList of shared backbone+neck layers.
        heads: Dict of {head_name: Detect}.
        head_from_neck: Dict of {head_name: neck_output_index}.
        head_names: Dict of {head_name: {class_id: name}}.
        head_nc: Dict of {head_name: nc}.
    """

    _compiled_predict: Any = None

    def __init__(
        self,
        cfg: str | dict,
        ch: int = 3,
        verbose: bool = True,
        head_names: dict[str, dict[int, str]] | None = None,
    ):
        """Initialize MultiHeadDetectionModel.

        Args:
            cfg: Path to YAML config or config dict.
            ch: Input channels (default 3 for RGB).
            verbose: Print model info.
            head_names: Optional {head_name: {class_id: name}} mapping.
                        If not provided, defaults to generic names.
        """
        super().__init__()

        # Load configuration
        if isinstance(cfg, str):
            from .tasks import load_model_config

            self.yaml_file = cfg
            cfg = load_model_config(cfg)
        else:
            self.yaml_file = None
            self.yaml_file = None

        # Store config
        self.cfg = cfg

        # Override nc if provided
        if "nc" not in cfg:
            cfg["nc"] = sum(
                h.get("nc", 80) for h in cfg.get("heads", {}).values()
            )

        # Build shared backbone + neck
        # Merge backbone + neck into a single list for parse_model
        backbone = cfg.get("backbone", [])
        neck = cfg.get("neck", [])
        combined = list(backbone) + list(neck)

        # Add a dummy "neck_output_marker" layer to track neck completion
        # parse_model returns ModuleList; we'll extract backbone_neck from it
        neck_cfg = {"backbone": combined, "scale": cfg.get("scale", "n")}
        self.backbone_neck, self.save_indices = parse_model(neck_cfg, [ch], verbose=verbose)

        # Get final channels after neck
        nc_final = neck_cfg.get("scales", {})
        scale = neck_cfg.get("scale", "n")
        if scale in nc_final:
            _, _, max_channels = nc_final[scale]
        else:
            max_channels = 1024

        # Re-compute channels for head parsing
        ch_list = _compute_neck_channels(cfg, ch, verbose=False)
        self._final_channels = ch_list

        # Get neck output indices (which layer indices serve as neck outputs)
        neck_outputs = cfg.get("neck_outputs", [])

        # Parse heads (needs ch_list)
        self.heads, self.head_from_neck = parse_multi_head(cfg, ch_list, verbose=verbose)

        # Set neck_outputs after heads are known
        if not neck_outputs and self.heads:
            # Auto-detect: last 3 layers of backbone_neck are neck outputs
            n = len(self.backbone_neck)
            neck_outputs = [n - 3, n - 2, n - 1] if n >= 3 else [n - 1]
        self.neck_outputs = neck_outputs

        if not self.heads:
            raise ValueError("No heads defined in multi-head config")

        # Store head names (class name dicts)
        self.head_names = {}
        self.head_nc = {}
        for head_name, head_cfg in cfg.get("heads", {}).items():
            self.head_nc[head_name] = head_cfg.get("nc", 80)
            if head_names and head_name in head_names:
                self.head_names[head_name] = head_names[head_name]
            else:
                self.head_names[head_name] = {
                    i: f"{head_name}_class{i}"
                    for i in range(self.head_nc[head_name])
                }

        # Total nc
        self.nc = sum(self.head_nc.values())

        # Stride (same for all heads)
        self.stride = mx.array([8.0, 16.0, 32.0])

        # Register heads as submodules so MLX tracks their parameters
        for head_name, head_module in self.heads.items():
            setattr(self, head_name, head_module)

    def __call__(self, x: mx.array) -> dict[str, mx.array]:
        """Forward pass — shared backbone+neck, then per-head inference.

        Args:
            x: Input tensor in NHWC format (B, H, W, C)

        Returns:
            Dict of {head_name: detections} where each detection is
            (B, N, 6) for Detect heads in end2end mode.
        """
        if self._compiled_predict is not None:
            return self._compiled_predict(x)
        return self._forward_once(x)

    def compile_for_inference(self) -> None:
        """Compile the model's forward pass with mx.compile for faster inference."""
        if self._compiled_predict is not None:
            return

        def compiled_forward(x):
            return self._forward_once(x)

        self._compiled_predict = mx.compile(compiled_forward)

    def _forward_once(self, x: mx.array) -> dict[str, mx.array]:
        """Forward pass through shared backbone+neck, then fan out to heads.

        Steps:
        1. Run shared backbone+neck layers, saving intermediate outputs
        2. For each head, retrieve its assigned neck outputs
        3. Run each Detect head on its feature maps
        4. Collect and return per-head detections

        Args:
            x: Input tensor (B, H, W, C)

        Returns:
            Dict of {head_name: detection_tensor}
        """
        y = []  # saved outputs for head feature maps

        # Run shared backbone+neck
        # Save ALL intermediate outputs (not just save_indices) so heads can
        # access any neck layer output via from_neck indices.
        for layer in self.backbone_neck:
            # Handle multi-input layers (Concat, etc.)
            if hasattr(layer, "f"):
                f = layer.f
                if f != -1:
                    if isinstance(f, int):
                        x = y[f]
                    else:
                        x = [y[j] if j != -1 else x for j in f]

            x = layer(x)

            # Always save output for head access
            y.append(x)

        # Run each head on its assigned neck outputs
        results: dict[str, mx.array] = {}

        for head_name, detect_head in self.heads.items():
            from_neck = self.head_from_neck[head_name]

            # Retrieve feature maps from saved outputs
            if isinstance(from_neck, int):
                from_neck = [from_neck]

            feature_maps = []
            for idx in from_neck:
                # Map neck output index to y list
                # y is indexed by layer position (0, 1, 2, ...)
                if 0 <= idx < len(y) and y[idx] is not None:
                    feature_maps.append(y[idx])
                else:
                    # Fallback: use the last available output
                    feature_maps.append(y[-1] if y else x)

            if not feature_maps:
                feature_maps = [x]

            # Run head
            preds = detect_head(feature_maps)

            if detect_head.training:
                # Training mode: pass raw Detect output to E2ELoss.
                # E2ELoss.__call__ expects {'one2many': ..., 'one2one': ...}
                # and handles all postprocessing internally.
                results[head_name] = preds
            else:
                # Inference mode — Detect returns (B, max_det, 6)
                results[head_name] = preds

        return results

    @property
    def n_heads(self) -> int:
        """Number of detection heads."""
        return len(self.heads)

    @property
    def head_names_list(self) -> list[str]:
        """List of head names."""
        return list(self.heads.keys())

    def __repr__(self) -> str:
        heads_info = ", ".join(
            f"{name}(nc={nc})" for name, nc in self.head_nc.items()
        )
        return (
            f"MultiHeadDetectionModel(backs={len(self.backbone_neck)} "
            f"layers, heads=[{heads_info}])"
        )


# ---------------------------------------------------------------------------
# Channel computation helper
# ---------------------------------------------------------------------------


def _compute_neck_channels(cfg: dict, ch_in: int = 3, verbose: bool = True) -> list[int]:
    """Compute output channels after backbone+neck processing.

    Reuses the channel-tracking logic from parse_model without building modules.

    Args:
        cfg: Config dict with backbone and neck sections.
        ch_in: Input channels.
        verbose: Print channel info.

    Returns:
        List of output channels at each layer (same format as parse_model).
    """
    from .tasks import make_divisible

    scales = cfg.get("scales", {})
    scale = cfg.get("scale", "n")
    if scale in scales:
        depth, width, max_channels = scales[scale]
    else:
        depth, width, max_channels = 1.0, 1.0, 1024

    # Merge backbone + neck
    layers_cfg = list(cfg.get("backbone", [])) + list(cfg.get("neck", []))

    ch = [ch_in]
    if verbose:
        logger.info(f"Computing neck channels: {len(layers_cfg)} layers, scale={scale}")

    # Track module types to determine channel updates
    # Matches parse_model: ch is reset to [] AFTER c1 computation at i==0
    # so that ch[i] refers to layer i's OUTPUT (input channels not stored).
    for i, (f, n, m, args) in enumerate(layers_cfg):
        # Determine output channels
        c2 = None

        # Handle string module names and nn.* prefixed names
        m_str = m if isinstance(m, str) else m.__name__
        if m_str in ("Conv", "DWConv", "C2f", "C3", "C3k", "C3k2", "Bottleneck",
                     "SPPF", "C2PSA", "AAttn", "ABlock", "A2C2f"):
            c1 = ch[f] if isinstance(f, int) else ch[f[0]]
            c2 = args[0] if args else c1
            if c2 != 0 and c2 != 80:  # Don't scale class-size channels
                pass  # width scaling already applied in pre-scaled config
        elif m_str in ("Upsample", "nn.Upsample"):
            c2 = ch[f] if isinstance(f, int) else ch[f[0]]
        elif m_str == "Concat":
            c2 = sum(ch[x] for x in (f if isinstance(f, (list, tuple)) else [f]))
        else:
            c2 = ch[f] if isinstance(f, int) else ch[f[0]]

        # Replicate parse_model: reset ch at first layer so ch[i]
        # maps to layer i's output (not including input channels).
        if i == 0:
            ch = []
        if c2 is not None:
            ch.append(c2)
        else:
            ch.append(0)

    return ch
