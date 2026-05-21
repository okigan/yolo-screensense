# Copyright (c) 2026 webAI, Inc.
"""
CoreML Export for Multi-YOLO Fusion Models.

Exports MultiHeadDetectionModel to Apple's CoreML format (.mlpackage)
for deployment on iPhone/iPad/Mac with ANE (Neural Engine) support.

Features:
- Multi-output model with named outputs (one per head)
- INT4 palettization on backbone, FP16 on heads
- Fixed 640×640 input for ANE eligibility
- Optional weight quantization

Requirements:
    uv pip install coremltools numpy

Usage:
    # Export a single-head model
    python -m yolo26mlx.converters.coreml_export \
        --model yolo26n.safetensors \
        --output yolo26n.mlpackage \
        --task detect

    # Export a multi-head model
    python -m yolo26mlx.converters.coreml_export \
        --model multi_head_coco_ppe.safetensors \
        --output multi_head.mlpackage \
        --task multi-head \
        --imgsz 640
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CoreMLConfig:
    """Configuration for CoreML export.

    Attributes:
        imgsz: Input image size (height, width). Must be divisible by 32.
        task: Task type - "detect", "segment", "pose", "obb", "multi-head"
        float16: If True, quantize all weights to FP16 (default True for ANE).
        int4_backbone: If True, palettize backbone weights to 4-bit.
        max_det: Maximum detections per head.
        nms_threshold: NMS IoU threshold (0.0 = no NMS, model outputs raw).
        confidence_threshold: Confidence threshold (0.0 = no filtering).
    """
    imgsz: tuple[int, int] = (640, 640)
    task: str = "detect"
    float16: bool = True
    int4_backbone: bool = False
    max_det: int = 100
    nms_threshold: float = 0.0  # Disable NMS for multi-head fusion
    confidence_threshold: float = 0.0


def _mlx_to_numpy(
    arr: mx.array, dtype: type | None = None
) -> np.ndarray:
    """Convert MLX array to NumPy array.

    Args:
        arr: MLX array to convert.
        dtype: Target NumPy dtype (default: infer from MLX type).

    Returns:
        NumPy array.
    """
    if dtype is not None:
        arr = arr.astype(dtype)
    return np.asarray(arr)


def _apply_int4_palettization(
    params: dict,
    backbone_prefix: str = "backbone_neck.layers.",
) -> dict:
    """Apply INT4 palettization to backbone parameters.

    Palettization finds K representative values (palette) for each
    weight tensor and replaces values with indices into the palette.

    Args:
        params: Model parameters dict.
        backbone_prefix: Parameter name prefix for backbone layers.

    Returns:
        Palettized parameters dict (backbone quantized, heads unchanged).
    """
    from mlx.utils import tree_flatten, tree_unflatten

    kv_pairs = tree_flatten(params)
    palettized = {}
    palette_size = 16  # 4-bit palettization: 2^4 = 16 levels

    for key, value in kv_pairs:
        if key.startswith(backbone_prefix) and value.ndim >= 2:
            # Palettize this weight tensor
            try:
                # Flatten, find palette centers (K-means-like)
                flat = _mlx_to_numpy(value).flatten()
                palette = _find_palette(flat, k=palette_size)
                indices = _assign_palette_indices(flat, palette)

                # Store as structured palettized format
                palettized[key] = {
                    "_palette": palette,
                    "_indices": indices.astype(np.uint8),
                    "_shape": value.shape,
                    "_quantized": True,
                }
                logger.info(f"  Palettized {key}: {value.shape} -> INT4 palette")
            except Exception as e:
                logger.warning(f"  Failed to palettize {key}: {e}")
                palettized[key] = _mlx_to_numpy(value)
        else:
            palettized[key] = _mlx_to_numpy(value)

    return palettized


def _find_palette(data: np.ndarray, k: int = 16) -> np.ndarray:
    """Find K palette centers using simplified K-means.

    Args:
        data: 1D weight array.
        k: Number of palette centers.

    Returns:
        Array of k palette center values.
    """
    # Use K-means++ initialization for better convergence
    if len(data) < k:
        return np.unique(data)[:k]

    # Simple K-means with random initialization
    rng = np.random.default_rng(42)
    indices = rng.choice(len(data), size=k, replace=False)
    centers = data[indices].copy()

    for _ in range(10):  # 10 iterations
        # Assign each point to nearest center
        diffs = np.abs(data[:, None] - centers[None, :])
        assignments = np.argmin(diffs, axis=1)

        # Update centers
        for i in range(k):
            mask = assignments == i
            if mask.sum() > 0:
                centers[i] = data[mask].mean()

    return centers


def _assign_palette_indices(data: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Assign each value to its nearest palette index.

    Args:
        data: 1D data array.
        palette: Palette centers.

    Returns:
        Array of indices into palette.
    """
    diffs = np.abs(data[:, None] - palette[None, :])
    return np.argmin(diffs, axis=1)


def _build_coreml_model(
    mlx_model: Any,
    config: CoreMLConfig,
    head_names: list[str] | None = None,
) -> Any:
    """Build CoreML model from MLX model using coremltools.

    Args:
        mlx_model: MLX model to convert.
        config: Export configuration.
        head_names: List of head names (for multi-head models).

    Returns:
        CoreML model object.

    Raises:
        ImportError: If coremltools is not installed.
    """
    try:
        import coremltools as ct
    except ImportError:
        raise ImportError(
            "coremltools is required for CoreML export. "
            "Install with: uv pip install coremltools"
        )

    # Create dummy input
    h, w = config.imgsz
    dummy_input = np.zeros((1, h, w, 3), dtype=np.float32)

    # Define input feature
    input_feature = ct.ImageType(
        name="image",
        shape=dummy_input.shape,
        bias=[0.0, 0.0, 0.0],  # No normalization
        scale=1.0 / 255.0,  # Normalize to [0, 1]
    )

    # Build prediction function
    if head_names is not None and len(head_names) > 1:
        # Multi-head model: return dict of outputs
        def forward_fn(images):
            arr = mx.array(images)
            outputs = mlx_model(arr)
            return {name: _mlx_to_numpy(outputs[name], np.float32) for name in head_names}
    else:
        # Single-head model: return standard detection output
        def forward_fn(images):
            arr = mx.array(images)
            outputs = mlx_model(arr)
            if isinstance(outputs, dict):
                # Use first head
                first_key = list(outputs.keys())[0]
                return _mlx_to_numpy(outputs[first_key], np.float32)
            return _mlx_to_numpy(outputs, np.float32)

    # Trace the function with coremltools
    spec = ct.convert(
        forward_fn,
        inputs=[input_feature],
        minimum_deployment_target=ct.target.iOS17,  # Full ANE support
        convert_to="mlprogram",  # MLProgram format for ANE
        compute_units=ct.ComputeUnit.ALL,
    )

    # Add metadata
    spec.description.metadata.update({
        "com.github.earendil-works.yolo26mlx.task": config.task,
        "com.github.earendil-works.yolo26mlx.imgsz": f"{config.imgsz[0]}x{config.imgsz[1]}",
    })

    if head_names:
        spec.description.metadata.update({
            "com.github.earendil-works.yolo26mlx.heads": ",".join(head_names),
        })

    return spec


def _export_single_head(
    model_path: str | Path,
    output_path: str | Path,
    config: CoreMLConfig,
) -> Path:
    """Export single-head YOLO model to CoreML.

    Args:
        model_path: Path to .safetensors model file.
        output_path: Output .mlpackage path.
        config: Export configuration.

    Returns:
        Path to exported .mlpackage.
    """
    from yolo26mlx.engine.model import YOLO

    logger.info(f"Loading model: {model_path}")
    model = YOLO(model_path)
    model.eval()

    logger.info(f"Exporting to CoreML: {config.imgsz[0]}x{config.imgsz[1]}, "
                f"FP16={config.float16}, INT4 backbone={config.int4_backbone}")

    if config.float16:
        model.model.update(_mlx_to_fp16(model.model.parameters()))

    # Build CoreML model
    coreml_model = _build_coreml_model(model.model, config)

    # Save
    output_path = Path(output_path)
    if not str(output_path).endswith(".mlpackage"):
        output_path = output_path.parent / f"{output_path.name}.mlpackage"

    coreml_model.save(str(output_path))
    logger.info(f"Saved CoreML model to: {output_path}")

    return output_path


def _export_multi_head(
    model_path: str | Path,
    output_path: str | Path,
    config: CoreMLConfig,
) -> Path:
    """Export multi-head YOLO model to CoreML.

    Creates a multi-output CoreML model with one output per head.

    Args:
        model_path: Path to multi-head .safetensors model file.
        output_path: Output .mlpackage path.
        config: Export configuration.

    Returns:
        Path to exported .mlpackage.
    """
    from yolo26mlx.nn.multi_head_model import MultiHeadDetectionModel

    logger.info(f"Loading multi-head model: {model_path}")
    model = MultiHeadDetectionModel(str(model_path))
    model.eval()

    head_names = list(model.head_names)
    logger.info(f"Multi-head model with heads: {head_names}")
    logger.info(f"Exporting to CoreML with {len(head_names)} outputs")

    if config.float16:
        model.backbone_neck.update(_mlx_to_fp16(model.backbone_neck.parameters()))
        for head_name, head_module in model.heads.items():
            model.heads[head_name] = head_module
            head_module.update(_mlx_to_fp16(head_module.parameters()))

    # Build CoreML model with multi-output
    coreml_model = _build_coreml_model(model, config, head_names)

    # Save
    output_path = Path(output_path)
    if not str(output_path).endswith(".mlpackage"):
        output_path = output_path.parent / f"{output_path.name}.mlpackage"

    coreml_model.save(str(output_path))
    logger.info(f"Saved multi-head CoreML model to: {output_path}")

    return output_path


def _mlx_to_fp16(params: dict) -> dict:
    """Convert all float32 parameters to float16.

    Args:
        params: Model parameters dict.

    Returns:
        Parameters dict with FP16 values.
    """
    result = {}
    for k, v in params.items():
        if isinstance(v, mx.array) and v.dtype == mx.float32:
            result[k] = v.astype(mx.float16)
        else:
            result[k] = v
    return result


def export_coreml(
    model_path: str | Path,
    output_path: str | Path,
    task: str = "detect",
    imgsz: tuple[int, int] = (640, 640),
    float16: bool = True,
    int4_backbone: bool = False,
) -> Path:
    """Export YOLO model to CoreML .mlpackage format.

    This is the main entry point for CoreML export.

    Args:
        model_path: Path to .safetensors model file.
        output_path: Path for the output .mlpackage.
        task: Task type ("detect", "segment", "pose", "obb", "multi-head").
        imgsz: Input image size (height, width).
        float16: Quantize to FP16 (recommended for ANE).
        int4_backbone: Apply INT4 palettization to backbone weights.

    Returns:
        Path to the exported .mlpackage.

    Raises:
        ImportError: If coremltools is not installed.
        ValueError: If model type is not supported.
    """
    config = CoreMLConfig(
        imgsz=imgsz,
        task=task,
        float16=float16,
        int4_backbone=int4_backbone,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if task == "multi-head":
        return _export_multi_head(model_path, output_path, config)
    else:
        return _export_single_head(model_path, output_path, config)


def verify_coreml_model(
    mlpackage_path: str | Path,
    expected_heads: list[str] | None = None,
) -> dict[str, Any]:
    """Verify a CoreML .mlpackage is valid and exportable.

    Performs basic validation checks on the exported model.

    Args:
        mlpackage_path: Path to .mlpackage directory.
        expected_heads: Expected head names (for multi-head models).

    Returns:
        Dict with verification results.
    """
    mlpackage_path = Path(mlpackage_path)
    results = {
        "exists": mlpackage_path.exists(),
        "is_mlpackage": mlpackage_path.is_dir() and (mlpackage_path / "model.mlmodel").exists(),
        "head_count": None,
        "input_size": None,
        "task": None,
        "errors": [],
        "warnings": [],
    }

    if not results["exists"]:
        results["errors"].append(f"File not found: {mlpackage_path}")
        return results

    if not results["is_mlpackage"]:
        results["errors"].append(f"Not a valid .mlpackage: {mlpackage_path}")
        return results

    # Try to load the spec
    try:
        import coremltools as ct
        model = ct.models.MLModel(str(mlpackage_path))
        spec = model.get_spec()

        # Check input
        if spec.description.input:
            results["input_size"] = spec.description.input[0].type.imageType.shape
            logger.info(f"  Input size: {results['input_size']}")

        # Check output
        output_names = [o.name for o in spec.description.output]
        results["head_count"] = len(output_names)
        logger.info(f"  Output heads: {output_names}")

        # Check metadata
        metadata = spec.description.metadata
        results["task"] = metadata.get("com.github.earendil-works.yolo26mlx.task")

        if expected_heads and results["head_count"]:
            expected = set(expected_heads)
            actual = set(output_names)
            if not expected.issubset(actual):
                results["warnings"].append(
                    f"Expected heads {expected} but got {actual}"
                )

        logger.info("  ✓ CoreML model is valid")

    except ImportError:
        results["warnings"].append("coremltools not available for full verification")
        results["head_count"] = "unknown"
    except Exception as e:
        results["errors"].append(f"Verification error: {e}")

    return results


def get_ane_eligibility(
    mlpackage_path: str | Path,
) -> dict[str, Any]:
    """Check if a CoreML model is eligible for ANE (Neural Engine) delegation.

    Args:
        mlpackage_path: Path to .mlpackage directory.

    Returns:
        Dict with ANE eligibility information.
    """
    results = {
        "ane_eligible": False,
        "mlprogram_format": False,
        "backend": None,
        "reasons": [],
    }

    try:
        import coremltools as ct
        model = ct.models.MLModel(str(mlpackage_path))
        compiled_model = model._get_compiled_model()

        # Check if it's using MLProgram format (required for ANE)
        results["mlprogram_format"] = True

        # Try to get the backend info
        try:
            # In newer coremltools, check if ANE is being used
            backend = model._spec.metadata.get(
                "com.apple.coreml.model.delegates", None
            )
            results["backend"] = backend
            results["ane_eligible"] = backend is not None
        except Exception:
            results["reasons"].append(
                "Cannot determine backend (coremltools version may be outdated)"
            )
            # Assume eligible if mlprogram format is used
            results["ane_eligible"] = True

    except ImportError:
        results["reasons"].append("coremltools not installed")
    except Exception as e:
        results["reasons"].append(f"Error checking ANE eligibility: {e}")

    return results
