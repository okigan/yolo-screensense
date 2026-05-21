# Copyright (c) 2026 webAI, Inc.
"""
Multi-Model Ensemble — Run multiple YOLO models and merge detections.

Provides the MultiModelEnsemble class that loads and runs multiple YOLO
models, remaps class IDs to a unified global space, and fuses
detections via NMS, WBF, or Hybrid strategies.

Usage:
    >>> ensemble = MultiModelEnsemble("configs/ensemble.yaml")
    >>> results = ensemble.predict("image.jpg", conf=0.25)
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from yolo26mlx.engine.class_registry import ClassRegistry
from yolo26mlx.engine.coco_classes import get_coco80_dict, get_ppe_dict
from yolo26mlx.engine.fusion import fuse_detections
from yolo26mlx.engine.predictor import Predictor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ensemble model config
# ---------------------------------------------------------------------------


class _ModelConfig:
    """Configuration for a single model in the ensemble.

    Attributes:
        id: Human-readable model identifier.
        path: Path to model weights (.npz, .safetensors, .pt).
        scale: Model scale (n, s, m, l, x).
        nc: Number of classes.
        names: Class names — list, dict, or special keyword (e.g. "COCO").
        fusion_weight: Weight for WBF fusion (default 1.0).
        conf_threshold: Per-model confidence threshold.
    """

    def __init__(self, config: dict):
        self.id: str = config.get("id", "model_0")
        self.path: Path = Path(config.get("path", ""))
        self.scale: str = config.get("scale", "n")
        self.nc: int = config.get("nc", 80)
        self.names = config.get("names", "COCO")
        self.fusion_weight: float = config.get("fusion_weight", 1.0)
        self.conf_threshold: float = config.get("conf_threshold", 0.25)

    def resolve_names(self) -> dict[int, str]:
        """Resolve the names field to a {class_id: name} dict.

        Special keywords:
            "COCO" → COCO 80 class names
            "PPE" → PPE class names

        Args:
            None

        Returns:
            Dict {0: "person", 1: "bicycle", ...}.
        """
        if self.names == "COCO":
            return get_coco80_dict()
        elif self.names == "PPE":
            return get_ppe_dict()
        elif isinstance(self.names, dict):
            return {int(k): v for k, v in self.names.items()}
        elif isinstance(self.names, list | tuple):
            return {i: n for i, n in enumerate(self.names)}
        else:
            raise ValueError(
                f"Unknown names format for model '{self.id}': {self.names}"
            )

    def __repr__(self) -> str:
        return f"_ModelConfig(id={self.id}, path={self.path.name}, nc={self.nc})"


# ---------------------------------------------------------------------------
# Ensemble config
# ---------------------------------------------------------------------------


class EnsembleConfig:
    """Parsed configuration for a multi-model ensemble.

    Attributes:
        models: List of per-model configurations.
        fusion_strategy: Fusion method — "nms", "wbf", or "hybrid".
        conf_threshold: Global confidence threshold.
        iou_threshold: IoU threshold for NMS/WBF.
        max_detections: Maximum detections in output.
    """

    def __init__(self, config: dict):
        ensemble_cfg = config.get("ensemble", config)
        self.models: list[_ModelConfig] = [
            _ModelConfig(m) for m in ensemble_cfg.get("models", [])
        ]

        fusion_cfg = ensemble_cfg.get("fusion", {})
        self.fusion_strategy: str = fusion_cfg.get("strategy", "wbf")
        self.conf_threshold: float = fusion_cfg.get(
            "conf_threshold", fusion_cfg.get("conf", 0.01)
        )
        self.iou_threshold: float = fusion_cfg.get("iou_threshold", 0.45)
        self.max_detections: int = fusion_cfg.get("max_detections", 300)

        inference_cfg = ensemble_cfg.get("inference", {})
        self.imgsz: int = inference_cfg.get("imgsz", 640)
        self.rect: bool = inference_cfg.get("rect", True)
        self.stream: bool = inference_cfg.get("stream", False)
        self.save: bool = inference_cfg.get("save", False)
        self.verbose: bool = inference_cfg.get("verbose", True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EnsembleConfig":
        """Load ensemble config from a YAML file.

        Args:
            path: Path to the YAML config file.

        Returns:
            EnsembleConfig instance.
        """
        path = Path(path)
        with open(path) as f:
            config = yaml.safe_load(f)
        return cls(config)

    def __repr__(self) -> str:
        return (
            f"EnsembleConfig(models={len(self.models)}, "
            f"strategy={self.fusion_strategy})"
        )


# ---------------------------------------------------------------------------
# MultiModelEnsemble
# ---------------------------------------------------------------------------


class MultiModelEnsemble:
    """Multi-model YOLO ensemble.

    Loads multiple YOLO models, runs inference on each, remaps class IDs
    to a unified global space, and fuses detections.

    Example:
        >>> ensemble = MultiModelEnsemble("configs/ensemble.yaml")
        >>> results = ensemble.predict("image.jpg", conf=0.25)
        >>> for r in results:
        ...     print(r.boxes.cls, r.names)

    Attributes:
        config: Parsed ensemble configuration.
        registry: Class ID registry mapping local → global IDs.
        predictors: One Predictor per model.
        model_weights: Fusion weights per (model_idx, class).
        model_conf_thresholds: Per-model confidence thresholds.
    """

    def __init__(
        self,
        config: str | Path | EnsembleConfig | dict,
        verbose: bool = True,
    ):
        """Initialize the ensemble.

        Args:
            config: Path to YAML config, an EnsembleConfig instance,
                    or a raw dict.
            verbose: Print setup information.
        """
        if isinstance(config, (str, Path)):
            self.config = EnsembleConfig.from_yaml(config)
        elif isinstance(config, EnsembleConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = EnsembleConfig(config)
        else:
            raise ValueError(
                f"config must be str, Path, EnsembleConfig, or dict, got {type(config)}"
            )

        self.verbose = verbose
        self.registry = ClassRegistry()
        self.predictors: list[Predictor] = []
        self.model_weights: list[float] = []
        self.model_conf_thresholds: list[float] = []

        if self.config.models:
            self._load_models()

    def _load_models(self):
        """Load all models from the config."""
        for idx, model_cfg in enumerate(self.config.models):
            if self.verbose:
                logger.info(
                    f"[Ensemble] Loading model {idx}: {model_cfg.path.name} "
                    f"(scale={model_cfg.scale}, nc={model_cfg.nc})"
                )

            # Load model
            from yolo26mlx.engine.model import YOLO

            model = YOLO(str(model_cfg.path), verbose=self.verbose)

            # Get class names
            names = model_cfg.resolve_names()

            # Register in global class ID space
            self.registry.add_model(idx, names)

            if self.verbose:
                logger.info(
                    f"[Ensemble] Model {idx} registered: {len(names)} classes "
                    f"→ global IDs {self._global_ids_for_model(idx)}"
                )

            # Create predictor
            predictor = Predictor(
                model=model.model,
                task=model.task,
                names=names,
                stride=model.stride,
            )

            self.predictors.append(predictor)
            self.model_weights.append(model_cfg.fusion_weight)
            self.model_conf_thresholds.append(model_cfg.conf_threshold)

        if self.verbose:
            logger.info(
                f"[Ensemble] Loaded {len(self.predictors)} models, "
                f"total global classes: {len(self.registry.global_names)}"
            )

    def _global_ids_for_model(self, model_idx: int) -> list[int]:
        """Get the global class IDs assigned to a model."""
        return [
            gid
            for (mi, lid), gid in self.registry.id_map.items()
            if mi == model_idx
        ]

    def predict(
        self,
        source: str | Path | np.ndarray | list,
        conf: float | None = None,
        imgsz: int | None = None,
        save: bool = False,
        stream: bool = False,
    ) -> list[Any] | Generator[Any, None, None]:
        """Run inference through all models and merge detections.

        Steps:
            1. Run each model on the source image(s).
            2. Extract boxes from each result (global class IDs).
            3. Apply fusion strategy (NMS/WBF/Hybrid).
            4. Return a single Results list with unified class names.

        Args:
            source: Image path, numpy array, or list of sources.
            conf: Override global confidence threshold.
            imgsz: Override image size.
            save: Save annotated results.
            stream: Return a generator.

        Returns:
            List (or generator) of Results with merged detections.
        """
        conf = conf or self.config.conf_threshold
        imgsz = imgsz or self.config.imgsz

        # Run each model
        all_boxes: list[np.ndarray] = []

        for idx, predictor in enumerate(self.predictors):
            if self.verbose:
                logger.info(
                    f"[Ensemble] Running model {idx}: {self.config.models[idx].id}"
                )

            # Use per-model conf_threshold if not overridden
            model_conf = self.model_conf_thresholds[idx]

            # Run prediction — handle both single image and batch
            results = predictor(
                source=source,
                conf=model_conf,
                imgsz=imgsz,
                save=False,
                stream=False,
            )

            # Extract boxes and remap class IDs
            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    continue

                # Get raw boxes: [x1, y1, x2, y2, conf, local_cls]
                raw_boxes = result.boxes.data.copy()

                # Remap local class IDs → global class IDs
                global_boxes = self.registry.remap_boxes(raw_boxes, idx)

                # Apply model-specific fusion weight to confidence
                w = self.model_weights[idx]
                global_boxes = np.array(global_boxes)
                global_boxes[:, 4] *= w  # weight the confidence

                all_boxes.append(global_boxes)

                if self.verbose:
                    n = len(global_boxes) if len(global_boxes) > 0 else 0
                    logger.info(
                        f"[Ensemble] Model {idx}: {n} detections after fusion"
                    )

        # Concatenate all boxes
        if all_boxes:
            all_boxes_np = np.concatenate(all_boxes, axis=0)
        else:
            all_boxes_np = np.empty((0, 6), dtype=np.float32)

        if self.verbose:
            logger.info(
                f"[Ensemble] Total raw boxes before fusion: {len(all_boxes_np)}"
            )

        # Apply fusion strategy
        fused = fuse_detections(
            all_boxes_np,
            strategy=self.config.fusion_strategy,
            conf_threshold=0.001,  # Low threshold; model conf already applied
            iou_threshold=self.config.iou_threshold,
            max_detections=self.config.max_detections,
        )

        if self.verbose:
            logger.info(
                f"[Ensemble] After fusion: {len(fused)} detections"
            )

        # Build unified Results
        # For now, return the fused boxes as a numpy array with the unified names
        # The caller can convert to Results format
        unified_names = self.registry.names

        # Handle source paths for Results
        if isinstance(source, list):
            paths = [str(s) for s in source]
        elif isinstance(source, (str, Path)):
            paths = [str(source)]
        else:
            paths = ["numpy_array"]

        # Return fused results
        results = []
        for path in paths:
            # Create a simple result container with fused boxes
            # For now, return dict with boxes and names
            result = {
                "path": path,
                "boxes": fused,
                "names": unified_names,
                "n_detections": len(fused),
            }
            results.append(result)

        if stream:
            return iter(results)
        return results

    def predict_batch(
        self,
        sources: list[str | Path | np.ndarray],
        conf: float | None = None,
        imgsz: int | None = None,
        save: bool = False,
    ) -> list[Any]:
        """Run inference on a batch of images.

        Args:
            sources: List of image paths, numpy arrays, or paths.
            conf: Confidence threshold override.
            imgsz: Image size override.
            save: Save annotated results.

        Returns:
            List of Results dicts, one per image.
        """
        return self.predict(sources, conf=conf, imgsz=imgsz, save=save)

    @property
    def n_models(self) -> int:
        """Number of models in the ensemble."""
        return len(self.predictors)

    @property
    def n_classes(self) -> int:
        """Number of global classes in the unified registry."""
        return len(self.registry.global_names)

    @property
    def class_names(self) -> dict[int, str]:
        """Unified class names {global_id: name}."""
        return dict(self.registry.global_names)

    def __repr__(self) -> str:
        return (
            f"MultiModelEnsemble(models={self.n_models}, "
            f"classes={self.n_classes}, "
            f"strategy={self.config.fusion_strategy})"
        )
