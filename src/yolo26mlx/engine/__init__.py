# Copyright (c) 2026 webAI, Inc.
"""
YOLO26 MLX Engine Package

Core engine components for model loading, training, prediction, and validation.
All components use pure MLX with mx.compile optimization.
"""

from yolo26mlx.engine.class_registry import ClassRegistry
from yolo26mlx.engine.coco_classes import (
    COCO80,
    get_coco80_dict,
    get_coco80_names,
    get_ppe_dict,
    get_ppe_names,
)
from yolo26mlx.engine.ensemble import EnsembleConfig, MultiModelEnsemble, _ModelConfig
from yolo26mlx.engine.fusion import (
    fuse_detections,
    hybrid_fusion,
    nms_fusion,
    wbf_fusion,
)
from yolo26mlx.engine.model import YOLO
from yolo26mlx.engine.predictor import Predictor
from yolo26mlx.engine.results import OBB, Boxes, Keypoints, Masks, Results
from yolo26mlx.engine.multi_head_loss import HeadEarlyStopping, MultiHeadLoss, MultiHeadOptimizer
from yolo26mlx.engine.trainer import Trainer
from yolo26mlx.engine.validator import Validator
from yolo26mlx.engine.weight_loader import (
    assemble_multi_head_weights,
    combine_weights,
    extract_backbone_weights,
    extract_head_weights,
    load_weights_into_multi_head,
)

__all__ = [
    # Model / prediction
    "YOLO",
    "Predictor",
    "MultiModelEnsemble",
    "EnsembleConfig",
    # Results containers
    "Results",
    "Boxes",
    "Masks",
    "Keypoints",
    "OBB",
    # Training / validation
    "Trainer",
    "Validator",
    # Fusion
    "nms_fusion",
    "wbf_fusion",
    "hybrid_fusion",
    "fuse_detections",
    # Class registry
    "ClassRegistry",
    # Weight loading for multi-head models
    "assemble_multi_head_weights",
    "combine_weights",
    "extract_backbone_weights",
    "extract_head_weights",
    "load_weights_into_multi_head",
    # Multi-head training components
    "MultiHeadLoss",
    "MultiHeadOptimizer",
    "HeadEarlyStopping",
    # COCO / PPE class names
    "COCO80",
    "get_coco80_dict",
    "get_coco80_names",
    "get_ppe_dict",
    "get_ppe_names",
]
