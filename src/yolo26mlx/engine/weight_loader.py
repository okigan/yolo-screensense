# Copyright (c) 2026 webAI, Inc.
"""
Multi-Head Weight Loading Utilities.

Tools for extracting weights from single-head YOLO models and assembling
them into a multi-head model with a shared backbone.

Key operations:
- Extract backbone+neck weights from a source model
- Extract Detect head weights from a source model
- Handle nc dimension mismatch (truncate or pad output conv layers)
- Assemble multi-head weights from multiple source models
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx
import numpy as np

from yolo26mlx.nn.multi_head_model import MultiHeadDetectionModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Weight extraction
# ---------------------------------------------------------------------------


def extract_backbone_weights(
    source_model: Any,
    backbone_end_index: int | None = None,
) -> dict[str, mx.array]:
    """Extract backbone + neck weights from a single-head YOLO model.

    Args:
        source_model: A DetectionModel or MultiHeadDetectionModel instance.
        backbone_end_index: If provided, only extract layers up to this index.
                           If None, extract all non-head layers.

    Returns:
        Dict of {param_path: mx.array} for backbone/neck parameters only.
    """
    if hasattr(source_model, "backbone_neck"):
        # MultiHeadDetectionModel
        top_params = source_model.parameters()
        sub_params = top_params.get("backbone_neck", top_params)
        prefix = "backbone_neck"
    elif hasattr(source_model, "model"):
        # DetectionModel
        top_params = source_model.parameters()
        sub_params = top_params.get("model", top_params)
        prefix = "model"
    else:
        # Direct nn.Module
        top_params = source_model.parameters()
        sub_params = top_params
        prefix = ""

    # Get all parameter names from the submodule with empty prefix
    all_names = _get_param_names(sub_params, prefix)

    if backbone_end_index is not None:
        # Only keep params from layers up to backbone_end_index
        filtered = {}
        for name in all_names:
            layer_match = _extract_layer_index(name)
            if layer_match is not None and layer_match <= backbone_end_index:
                filtered[name] = _get_param(top_params, name)
        return filtered

    return {name: _get_param(top_params, name) for name in all_names}


def extract_head_weights(
    source_model: Any,
    head_idx: int = -1,
    nc_target: int | None = None,
) -> dict[str, mx.array]:
    """Extract Detect head weights from a single-head YOLO model.

    Handles nc mismatch: if the source head has different nc than the
    target, the output conv weights are truncated or zero-padded.

    Args:
        source_model: A DetectionModel instance.
        head_idx: Index of the Detect head in the model (default -1 = last).
        nc_target: Target number of classes. If different from source,
                   output conv weights will be reshaped accordingly.

    Returns:
        Dict of {param_path: mx.array} for head parameters only.
    """
    params = source_model.parameters()
    prefix = "model"

    # Find the Detect head
    layers = source_model.model.layers
    if head_idx < 0:
        head_idx = len(layers) + head_idx

    head_layer = layers[head_idx]
    if not hasattr(head_layer, "nc"):
        raise ValueError(f"Layer {head_idx} is not a Detect head")

    nc_source = head_layer.nc

    # Get all parameter names from this head
    head_names = _get_param_names(head_layer.parameters(), f"model.layers.{head_idx}")

    # If nc mismatch, adjust output conv layers
    result = {}
    for name in head_names:
        weight = _get_param(params, name)

        # Detect head output conv layers: cv2, cv3, one2one_cv2, one2one_cv3
        # These have output dimension = 4*reg_max (box) or nc (class)
        if nc_target is not None and nc_target != nc_source:
            weight = _adjust_nc_dimension(name, weight, nc_source, nc_target)

        result[name] = weight

    return result


def _adjust_nc_dimension(
    name: str,
    weight: mx.array,
    nc_source: int,
    nc_target: int,
    ch0: int = 64,
) -> mx.array:
    """Adjust a weight tensor for nc and c3 dimension mismatches.

    For Detect head output conv layers:
    - cv2: box regression (4*reg_max output)
    - cv3: classification branch with intermediate c3 channels and final nc output
    - one2one_cv2: box regression
    - one2one_cv3: classification branch

    For shared-backbone multi-head models, c3=ch[0] (independent of nc).
    Source models may have varying c3 values per layer (e.g., 64, 128, 256),
    requiring c3 truncation in addition to nc truncation.

    Args:
        name: Full parameter name path.
        weight: Weight array to adjust.
        nc_source: Number of classes in the source head.
        nc_target: Number of classes for the target head.
        ch0: First neck output channel (used to compute shared c3).

    Returns:
        Adjusted weight array.
    """
    is_class_conv = (
        "cv3" in name or "one2one_cv3" in name
    )
    is_box_conv = (
        "cv2" in name or "one2one_cv2" in name
    )

    if not (is_class_conv or is_box_conv):
        return weight

    # Target c3 is always ch0 for shared-backbone multi-head
    c3_target = ch0  # shared_c3=True formula

    # Determine if this is the first layer of cv3/cv2 (DWConv, which uses input channels, not c3)
    # Pattern: cv3.layer{i}.layers.0.* means DWConv layer
    # DWConv uses input channel size (x), NOT c3, so skip truncation
    _layer_num_match = None
    if is_class_conv or is_box_conv:
        import re
        m = re.search(r"\.cv[23]\.layer(\d+)\.layers\.0\.", name)
        if not m:
            m = re.search(r"\.one2one_cv[23]\.layer(\d+)\.layers\.0\.", name)
        if m:
            _layer_num_match = int(m.group(1))
    
    is_first_dwconv_layer = _layer_num_match is not None

    # Extract actual c3_source from weight shape:
    # - For intermediate Conv (not DWConv, out_ch, kh, kw, in_ch): c3 = out_ch = shape[0]
    # - For final Conv2d (nc, 1, 1, c3): c3 = shape[-1]
    # - For 1D bn: c3 = shape[0]
    is_final_conv = ".layers.4." in name
    
    if weight.ndim == 4 and not is_final_conv and not is_first_dwconv_layer:
        # Intermediate Conv (not DWConv): (out_ch, kh, kw, in_ch)
        c3_source = weight.shape[0]
    elif weight.ndim == 4 and is_final_conv:
        # Final Conv2d: (nc, 1, 1, c3)
        c3_source = weight.shape[-1]
    elif weight.ndim == 3 and not is_first_dwconv_layer:
        # Intermediate Conv: (out_ch, kh, kw) -> c3 = out_ch
        c3_source = weight.shape[0]
    elif weight.ndim == 1 and not is_first_dwconv_layer:
        # 1D bn weight: c3 = shape[0]
        c3_source = weight.shape[0]
    else:
        # DWConv layer or 1D bn of DWConv: use input channels, not c3
        return weight

    if is_class_conv:
        # Determine if this is the final Conv2d layer (layer index 4 in Sequential)
        # Name pattern: "...cv3.layer{i}.layers.4.*" for final Conv2d
        is_final_conv = ".layers.4." in name
        
        # Step 1: Truncate c3 dimensions (only for intermediate layers, not final Conv2d)
        if c3_target < c3_source and weight.ndim >= 1 and not is_final_conv:
            slices = [slice(None)] * weight.ndim
            # Truncate first dim (output channels) if it matches c3_source
            if weight.ndim >= 2 and weight.shape[0] == c3_source:
                slices[0] = slice(0, c3_target)
            # Truncate last dim (input channels) if it matches c3_source
            if weight.ndim >= 2 and weight.shape[-1] == c3_source:
                slices[-1] = slice(0, c3_target)
            # Truncate 1-D bn weight
            if weight.ndim == 1 and weight.shape[0] == c3_source:
                slices[0] = slice(0, c3_target)
            if any(s != slice(None) for s in slices):
                weight = weight[tuple(slices)]

        # Step 2: Handle nc and c3 truncation/padding for the final Conv2d layer
        if weight.ndim >= 2 and is_final_conv:
            # Final Conv2d: (nc, 1, 1, c3)
            # Truncate c3 dimension
            if weight.ndim >= 2 and weight.shape[-1] == c3_source and c3_target < c3_source:
                slices = [slice(None)] * weight.ndim
                slices[-1] = slice(0, c3_target)
                weight = weight[tuple(slices)]
            # Truncate nc dimension
            if weight.ndim >= 2 and weight.shape[0] == nc_source and nc_target < nc_source:
                slices = [slice(None)] * weight.ndim
                slices[0] = slice(0, nc_target)
                weight = weight[tuple(slices)]
            # Pad nc dimension (when target has more classes than source)
            if weight.ndim >= 2 and weight.shape[0] == nc_source and nc_target > nc_source:
                new_shape = list(weight.shape)
                new_shape[0] = nc_target
                new_weight = mx.zeros(new_shape, dtype=weight.dtype)
                pad_shape = list(weight.shape)
                pad_shape[0] = nc_target - nc_source
                zeros = mx.zeros(pad_shape, dtype=weight.dtype)
                new_weight = mx.concatenate([weight, zeros], axis=0)
                return new_weight
        elif weight.ndim >= 1:
            # For 1D bias of final Conv2d layer: shape is (nc,), not (c3,)
            # Check if this is the final Conv2d bias: name ends with ".layers.4.bias"
            if is_final_conv and weight.ndim == 1 and "bias" in name:
                # Bias has shape (nc,), truncate to nc_target
                if weight.shape[0] == nc_source and nc_target < nc_source:
                    slices = [slice(0, nc_target)]
                    return weight[tuple(slices)]
                return weight  # No truncation needed
            # For 1D bn weight after final Conv2d: shape is (nc,), not (c3,)
            if is_final_conv and weight.ndim == 1 and "bn.weight" in name:
                # BN weight after final Conv2d has nc channels
                if weight.shape[0] == nc_source and nc_target < nc_source:
                    slices = [slice(0, nc_target)]
                    return weight[tuple(slices)]
                return weight
            # For 1D bn weights (before final Conv2d), truncate to c3_target
            if weight.ndim == 1 and weight.shape[0] == c3_source and c3_target < c3_source:
                slices = [slice(0, c3_target)]
                return weight[tuple(slices)]
            # Only apply nc truncation to final Conv2d layers (not intermediate/bn)
            if is_final_conv and nc_target < nc_source:
                slices = [slice(None)] * weight.ndim
                slices[-1] = slice(0, nc_target)
                return weight[tuple(slices)]
            elif is_final_conv and nc_target > nc_source:
                new_shape = list(weight.shape)
                new_shape[-1] = nc_target
                new_weight = mx.zeros(new_shape, dtype=weight.dtype)
                pad_shape = list(weight.shape)
                pad_shape[-1] = nc_target - nc_source
                zeros = mx.zeros(pad_shape, dtype=weight.dtype)
                new_weight = mx.concatenate([weight, zeros], axis=-1)
                return new_weight
    elif is_box_conv:
        pass

    return weight


def _extract_layer_index(param_name: str) -> int | None:
    """Extract the layer index from a parameter name.

    MLX parameter names follow the pattern: model.layers.0.conv.weight
    This extracts the '0' from 'layers.0'.

    Args:
        param_name: Full parameter name path.

    Returns:
        Layer index as int, or None if not found.
    """
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def _get_param_names(params, prefix: str = "") -> list[str]:
    """Recursively collect all parameter names from nested dict/list.

    Handles both dicts (named keys) and lists (numeric indices),
    as MLX modules contain both ModuleList (list) and named submodules (dict).

    Args:
        params: Nested dict/list of model parameters.
        prefix: Current prefix path.

    Returns:
        List of fully-qualified parameter name strings.
    """
    names = []
    if isinstance(params, dict):
        for k, v in params.items():
            new_prefix = f"{prefix}.{k}" if prefix else k
            names.extend(_get_param_names(v, new_prefix))
    elif isinstance(params, list):
        for i, v in enumerate(params):
            new_prefix = f"{prefix}.{i}" if prefix else str(i)
            names.extend(_get_param_names(v, new_prefix))
    elif hasattr(params, "shape"):
        names.append(prefix)
    return names


def _get_param(params, name: str) -> mx.array:
    """Get a parameter value from nested dict/list by name path.

    Args:
        params: Nested dict/list of model parameters.
        name: Dot-separated parameter name path.

    Returns:
        The mx.array value at that path.
    """
    keys = name.split(".")
    current = params
    for key in keys:
        if isinstance(current, dict):
            current = current[key]
        elif isinstance(current, list):
            current = current[int(key)]
        else:
            current = current[key]
    return current


# ---------------------------------------------------------------------------
# Weight assembly
# ---------------------------------------------------------------------------


def assemble_multi_head_weights(
    backbone_path: str,
    head_paths: dict[str, str],
    head_ncs: dict[str, int],
    backbone_model_cfg: str | None = None,
    verbose: bool = True,
) -> dict[str, mx.array]:
    """Assemble multi-head model weights from multiple source models.

    Combines backbone/neck weights from one model and head weights from others.
    Handles nc mismatch by truncating or zero-padding Detect head output convs.

    Args:
        backbone_path: Path to source model (single-head) for backbone/neck weights.
        head_paths: Dict of {head_name: path} for each head's source model.
        head_ncs: Dict of {head_name: nc} for the target multi-head model.
        backbone_model_cfg: Optional YAML config for the backbone model.
        verbose: Print assembly info.

    Returns:
        Dict of {param_path: mx.array} for the assembled multi-head model.
    """
    from yolo26mlx.engine.model import YOLO

    if verbose:
        logger.info("Assembling multi-head model weights...")

    # Load backbone source model
    backbone_model = YOLO(backbone_path, verbose=verbose)
    backbone_params = backbone_model.model.parameters()

    # Build multi-head model to get its parameter names
    multi_cfg = _build_multi_head_cfg_from_head_paths(head_paths, head_ncs, backbone_model_cfg)
    multi_model = MultiHeadDetectionModel(multi_cfg, verbose=False)
    multi_params = multi_model.parameters()

    # Collect all target parameter names
    target_names = _get_param_names(multi_params, "")

    if verbose:
        logger.info(f"Multi-head model has {len(target_names)} parameter groups")

    # Map backbone weights to multi-head parameter names
    assembled = {}

    # backbone_params structure:
    # {
    #   'cfg': ..., 'model': [...], 'save': ..., 'names': ..., 'stride': ...
    # }
    # model is a ModuleList (list of layer dicts)
    # Target MultiHeadDetectionModel:
    # {
    #   'backbone_neck': {'layers': [...]},  # dict with 'layers' key
    #   ...
    # }
    # Source: model.0.conv.weight -> Target: backbone_neck.layers.0.conv.weight
    # Exclude last layer (Detect head) from backbone extraction
    backbone_inner = backbone_params.get("model", [])
    if isinstance(backbone_inner, list):
        backbone_layers = backbone_inner[:-1]  # Exclude Detect head
    else:
        raw_layers = backbone_inner.get("layers", [])
        backbone_layers = raw_layers[:-1] if isinstance(raw_layers, list) else raw_layers
    
    if verbose:
        logger.info(f"Backbone layers type: {type(backbone_layers)}")
        if isinstance(backbone_layers, list):
            logger.info(f"Backbone layers count: {len(backbone_layers)}")
        elif isinstance(backbone_layers, dict):
            logger.info(f"Backbone layers keys: {list(backbone_layers.keys())}")
    
    backbone_names = _get_param_names(backbone_layers, "")
    if verbose:
        logger.info(f"Backbone param names count: {len(backbone_names)}")
        logger.info(f"Backbone param names (first 10): {backbone_names[:10]}")
        logger.info(f"Target names count: {len(target_names)}")
        backbone_neck_targets = [n for n in target_names if 'backbone_neck' in n]
        logger.info(f"Backbone_neck target names count: {len(backbone_neck_targets)}")
        logger.info(f"Backbone_neck target names (first 10): {backbone_neck_targets[:10]}")
    
    # Determine how many backbone layers to map
    # Only map backbone layers (0 to num_backbone_layers-1); neck layers have different structure
    max_src_layers = len(backbone_layers)  # source layers (excluding Detect)
    target_backbone_neck = multi_params.get("backbone_neck", {}).get("layers", [])
    max_tgt_layers = len(target_backbone_neck)
    # Count backbone layers: layers before the first Upsample in the target
    num_backbone = 0
    for i, layer in enumerate(target_backbone_neck):
        if isinstance(layer, dict) and len(layer) == 0:
            num_backbone = i
            break
    else:
        num_backbone = max_tgt_layers  # fallback: all layers are backbone
    if verbose:
        logger.info(f"Mapping {num_backbone} backbone layers from source to target")

    for name in backbone_names:
        # Map "X.*" -> "backbone_neck.layers.X.*"
        layer_idx = name.split('.')[0]
        if not layer_idx.isdigit():
            continue
        src_idx = int(layer_idx)
        # Only map if source layer exists and target layer exists
        if src_idx >= max_src_layers or src_idx >= num_backbone:
            continue
        mapped = f"backbone_neck.layers.{name}"
        if mapped in target_names:
            weight = _get_param(backbone_layers, name)
            assembled[mapped] = weight
        elif verbose:
            logger.info(f"  NO MATCH: {name} -> {mapped}")

    # Head weights: extract and map with nc adjustment
    for head_name, head_path in head_paths.items():
        nc_target = head_ncs.get(head_name, 80)

        # Load head source model
        head_model = YOLO(head_path, verbose=False)
        head_params = head_model.model.parameters()

        # Find Detect head (last layer)
        # head_model.model is DetectionModel; DetectionModel.model is the ModuleList (layers)
        head_layers = head_model.model.model
        head_layer_idx = len(head_layers) - 1
        head_layer = head_layers[head_layer_idx]

        # Get source nc
        nc_source = getattr(head_layer, "nc", 80)

        # Get all head parameter names
        head_names = _get_param_names(head_layer.parameters(), f"model.layers.{head_layer_idx}")

        # Map head weights to multi-head model
        for name in head_names:
            weight = _get_param(head_params, name)

            # Always adjust: c3 truncation needed even when nc matches
            # (shared_c3=True means all heads use c3=ch0, but source has c3=max(ch0, nc))
            weight = _adjust_nc_dimension(name, weight, nc_source, nc_target)

            # Map to multi-head model: "model.layers.X.*" -> "heads.coco_head.*" or "heads.ppe_head.*"
            prefix = f"model.layers.{head_layer_idx}."
            mapped = f"heads.{head_name}.{name[len(prefix):]}"
            if mapped in target_names:
                assembled[mapped] = weight

    # Fill any remaining target params with small random values (neck) or zeros (other)
    for name in target_names:
        if name not in assembled:
            # Check if this is a heads.* path that corresponds to a direct attribute
            parts = name.split(".", 2)
            if parts[0] == "heads" and len(parts) >= 3:
                direct_name = f"{parts[1]}.{parts[2]}"
                if direct_name in assembled:
                    # Copy weight from direct attribute path
                    assembled[name] = assembled[direct_name]
                else:
                    ref = _get_param(multi_params, name)
                    assembled[name] = mx.zeros(ref.shape, dtype=ref.dtype)
            elif parts[0] not in ("backbone_neck", "heads") and \
                 len(parts) >= 2 and \
                 f"heads.{parts[0]}.{parts[1]}" in assembled:
                # Inverse copy: e.g. "coco_head.stride" -> copy from "heads.coco_head.stride"
                assembled[name] = assembled[f"heads.{parts[0]}.{parts[1]}"]
            elif parts[0] == "stride" and name == "stride":
                # Model-level stride: copy from first head stride
                for hname in ["coco_head", "ppe_head"]:
                    key = f"heads.{hname}.stride"
                    if key in assembled:
                        assembled[name] = assembled[key].astype(ref.dtype)
                        break
                else:
                    ref = _get_param(multi_params, name)
                    assembled[name] = mx.zeros(ref.shape, dtype=ref.dtype)
            elif "backbone_neck" in name:
                # Neck layers: initialize properly based on parameter type.
                # The source neck architecture differs from target, so we cannot
                # copy weights directly. Use appropriate initializations:
                #   - conv.weight: Kaiming uniform
                #   - bn.weight: ones (standard BN init)
                #   - bn.bias: zeros
                #   - running_mean: zeros
                #   - running_var: ones (standard BN init)
                ref = _get_param(multi_params, name)
                if "conv.weight" in name:
                    arr = np.array(ref)
                    # Kaiming uniform: scale = sqrt(2 / fan_in)
                    fan_in = 1
                    for dim in arr.shape[:-1]:  # all dims except last
                        fan_in *= dim
                    scale = np.sqrt(2.0 / fan_in) if fan_in > 0 else 0.01
                    assembled[name] = mx.random.uniform(
                        shape=ref.shape, dtype=ref.dtype, low=-scale, high=scale
                    )
                elif "bn.weight" in name:
                    # BN gamma initialized to 1 (identity at start)
                    assembled[name] = mx.ones(ref.shape, dtype=ref.dtype)
                elif "bn.bias" in name:
                    # BN beta initialized to 0
                    assembled[name] = mx.zeros(ref.shape, dtype=ref.dtype)
                elif "running_mean" in name:
                    # Running mean initialized to 0
                    assembled[name] = mx.zeros(ref.shape, dtype=ref.dtype)
                elif "running_var" in name:
                    # Running variance initialized to 1 (identity at start)
                    assembled[name] = mx.ones(ref.shape, dtype=ref.dtype)
                else:
                    # Fallback: Kaiming uniform for other params
                    arr = np.array(ref)
                    fan_in = 1
                    for dim in arr.shape[:-1]:
                        fan_in *= dim
                    scale = np.sqrt(2.0 / fan_in) if fan_in > 0 else 0.01
                    assembled[name] = mx.random.uniform(
                        shape=ref.shape, dtype=ref.dtype, low=-scale, high=scale
                    )
            else:
                ref = _get_param(multi_params, name)
                assembled[name] = mx.zeros(ref.shape, dtype=ref.dtype)

    if verbose:
        loaded = len(assembled)
        total = len(target_names)
        logger.info(f"Weights assembled: {loaded}/{total} parameter groups")

    return assembled


def combine_weights(
    backbone_path: str,
    head_paths: dict[str, str],
    verbose: bool = True,
) -> dict[str, mx.array]:
    """Build multi-head weights from a backbone source and multiple head sources.

    Convenience wrapper around :func:`assemble_multi_head_weights` that
    infers head ``nc`` values from the source Detect heads and uses a
    minimal backbone config.  This is the simplest entry point for
    assembling a multi-head model when you know the backbone and head
    paths but want automatic ``nc`` inference.

    Args:
        backbone_path: Path to a single-head YOLO model (.safetensors).
        head_paths: Dict of {head_name: path} for each Detect head source.
        verbose: Print assembly progress.

    Returns:
        Dict of {param_path: mx.array} for the assembled multi-head model.
    """
    from yolo26mlx.engine.model import YOLO

    # Infer nc from each head's Detect layer
    head_ncs: dict[str, int] = {}
    backbone_cfg: str | None = None

    for head_name, head_path in head_paths.items():
        head_model = YOLO(head_path, verbose=False)
        head_layer = head_model.model.layers[-1]
        head_ncs[head_name] = getattr(head_layer, "nc", 80)
        if backbone_cfg is None and hasattr(head_model, "yaml"):
            backbone_cfg = str(head_model.yaml)  # reuse head config as fallback

    # Assemble with inferred nc values
    return assemble_multi_head_weights(
        backbone_path=backbone_path,
        head_paths=head_paths,
        head_ncs=head_ncs,
        backbone_model_cfg=backbone_cfg,
        verbose=verbose,
    )


def _build_multi_head_cfg_from_head_paths(
    head_paths: dict[str, str],
    head_ncs: dict[str, int],
    backbone_cfg: str | None,
) -> dict:
    """Build a minimal multi-head config from head paths and nc values.

    Args:
        head_paths: Dict of {head_name: path}.
        head_ncs: Dict of {head_name: nc}.
        backbone_cfg: Backbone model config path.

    Returns:
        Config dict suitable for MultiHeadDetectionModel.
    """
    cfg = {"heads": {}}
    
    # Always add heads (required for MultiHeadDetectionModel)
    for head_name, nc in head_ncs.items():
        cfg["heads"][head_name] = {
            "type": "Detect",
            "nc": nc,
            "from_neck": 0,
        }
    
    if backbone_cfg:
        # Load full config from YAML file (includes backbone, neck, and heads)
        import yaml
        with open(backbone_cfg) as f:
            full_cfg = yaml.safe_load(f)
        cfg["backbone"] = full_cfg.get("backbone", [])
        cfg["neck"] = full_cfg.get("neck", [])
        cfg["nc"] = full_cfg.get("nc", sum(head_ncs.values()))
        # Use heads from YAML if available, override with head_ncs
        yaml_heads = full_cfg.get("heads", {})
        if yaml_heads:
            for head_name, head_cfg in yaml_heads.items():
                if head_name in head_ncs:
                    cfg["heads"][head_name] = dict(head_cfg)  # copy
                    cfg["heads"][head_name]["nc"] = head_ncs[head_name]
        # else: heads already added above

    return cfg
# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def load_weights_into_multi_head(
    model: MultiHeadDetectionModel,
    weights: dict[str, mx.array],
) -> None:
    """Load assembled weights into a MultiHeadDetectionModel.

    Args:
        model: The target MultiHeadDetectionModel.
        weights: Dict of {param_path: mx.array} to load.
    """
    model_params = model.parameters()
    target_names = _get_param_names(model_params, "")

    for name in target_names:
        if name in weights:
            weight = weights[name]
            current = model_params
            keys = name.split(".")
            for key in keys[:-1]:
                if isinstance(current, dict):
                    current = current[key]
                else:
                    current = current[int(key)] if key.isdigit() else current[key]
            last_key = keys[-1]
            if isinstance(current, dict):
                current[last_key] = weight
