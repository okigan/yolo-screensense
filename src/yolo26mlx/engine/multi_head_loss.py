# Copyright (c) 2026 webAI, Inc.
"""
Multi-Head Loss for Joint Training of Shared-Backbone Multi-Head Models.

Provides:
- Per-head loss computation with configurable weighting (α_i)
- Adaptive uncertainty-based loss balancing (Kendall et al. 2018)
- Frozen backbone parameter tracking
- Per-component (backbone/neck/head) learning rate support
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

from yolo26mlx.nn.multi_head_model import MultiHeadDetectionModel

logger = logging.getLogger(__name__)


class MultiHeadLoss:
    """Joint loss for multi-head YOLO training.

    Computes per-head detection losses and combines them with configurable
    weights: ``L = Σ α_i * L_head_i``.

    Supports:
    - Fixed weighting (uniform, custom α values)
    - Homoscedastic uncertainty weighting (learnable per-head log-variance)
    - Frozen backbone parameter tracking (backbone LR = 0)
    """

    def __init__(
        self,
        model: MultiHeadDetectionModel,
        weights: dict[str, float] | None = None,
        use_uncertainty_weighting: bool = False,
    ):
        """Initialize multi-head loss.

        Args:
            model: MultiHeadDetectionModel instance with per-head Detect heads.
            weights: Optional {head_name: weight} dict. If None, uniform
                     weighting (each head gets equal weight = 1.0 / n_heads).
            use_uncertainty_weighting: If True, initialize learnable per-head
                                       log-variance parameters for automatic
                                       uncertainty-based balancing.
        """
        self.model = model
        self.head_names = list(model.head_names) if hasattr(model, "head_names") else []
        self.n_heads = len(self.head_names)

        # Loss weights per head
        if weights is not None:
            self.weights = {h: weights.get(h, 1.0) for h in self.head_names}
        else:
            # Uniform weighting
            self.weights = {h: 1.0 for h in self.head_names}

        # Uncertainty-based weighting (learnable log-variance per head)
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.log_vars = {}
        if use_uncertainty_weighting and self.n_heads > 0:
            for h in self.head_names:
                log_var = mx.array(0.0)  # initialized to 0, weight = exp(-log_var) = 1.0
                self.log_vars[h] = log_var

        # Import loss function
        from yolo26mlx.utils.loss import E2ELoss

        self._E2ELoss = E2ELoss

    def set_epochs(self, epochs: int):
        """Forward epoch count to each head's E2ELoss."""
        # Each head's E2ELoss gets the same epoch count for decay schedule
        for h, e2e_loss in self._head_losses.items():
            if hasattr(e2e_loss, "set_epochs"):
                e2e_loss.set_epochs(epochs)

    def update(self):
        """Update uncertainty weights at end of each epoch."""
        if not self.use_uncertainty_weighting:
            return
        for h, e2e_loss in self._head_losses.items():
            if hasattr(e2e_loss, "update"):
                e2e_loss.update()

    def compute(self, preds: dict[str, mx.array], batch: dict[str, mx.array]) -> tuple[mx.array, dict[str, mx.array]]:
        """Compute joint multi-head loss.

        Args:
            preds: Dict of per-head predictions, each with 'one2many' and 'one2one'
                   keys (or compatible with E2ELoss).
            batch: Batch targets dict (same for all heads, applied to each).

        Returns:
            Tuple of (total_loss, per_head_losses_dict).
        """
        total_loss = mx.array(0.0)
        per_head_losses = {}

        for h in self.head_names:
            head_preds = preds[h]
            head_weight = self.weights.get(h, 1.0)

            # Apply uncertainty weight if enabled
            if self.use_uncertainty_weighting:
                lv = self.log_vars.get(h)
                if lv is not None:
                    uncertainty_weight = mx.exp(-lv)
                    head_weight = head_weight * uncertainty_weight

            # Get the underlying E2ELoss for this head
            e2e_loss = self._head_losses[h]
            head_loss = e2e_loss(head_preds, batch)

            # Weighted head loss: (loss_value,) → scalar
            head_loss_value = head_loss[0] * head_weight
            total_loss = total_loss + head_loss_value

            per_head_losses[h] = head_loss_value

        # Scale total loss back by sum of weights for consistent normalization
        total_weight = sum(self.weights.values())
        if total_weight != self.n_heads:
            total_loss = total_loss * self.n_heads / total_weight

        return total_loss, per_head_losses

    def build_for_heads(self, head_ncs: dict[str, int], reg_max: int = 1):
        """Build per-head E2ELoss instances with correct nc settings.

        Creates a temporary Detect head for each target nc and builds an
        E2ELoss instance. This allows loss computation even when the model's
        Detect heads have different nc values than the source models.

        Args:
            head_ncs: Dict of {head_name: target_nc} for each head.
            reg_max: Distribution bin count (default 1 = L1 loss).
        """
        from yolo26mlx.nn.modules.head import Detect

        self._head_losses = {}
        for h in self.head_names:
            # Build a minimal Detect head with target nc
            dummy_head = Detect(
                nc=head_ncs.get(h, self.model.head_nc[h]),
                reg_max=reg_max,
                end2end=True,
                ch=(64, 128, 256),
            )
            # Wrap in a simple class that satisfies E2ELoss expectations
            # v8DetectionLoss accesses model.model[-1] to get the Detect head;
            # we need to make model.model a list with one Detect head.
            class _DummyHeadModel:
                def __init__(self):
                    self.model = [dummy_head]
                    self.args = {}
                    self.nc = head_ncs.get(h, self.model[0].nc)
                    self.reg_max = reg_max
                    self.stride = mx.array([8, 16, 32])

            dummy_model = _DummyHeadModel()
            self._head_losses[h] = self._E2ELoss(dummy_model)


class MultiHeadOptimizer:
    """Optimizer wrapper for per-component learning rate configuration.

    Groups model parameters into three categories:
    - Backbone: shared feature extractor (LR = 0 for frozen backbone)
    - Neck: feature aggregation (trainable by default)
    - Heads: per-Detect head outputs (trainable, per-head LR if configured)
    """

    BACKBONE_PREFIXES = ("backbone_neck.layers.", "backbone_neck.conv")
    NECK_PREFIXES = ("backbone_neck.neck.",)
    HEAD_PREFIXES = ("heads.", "coco_head", "ppe_head")

    def __init__(
        self,
        model: MultiHeadDetectionModel,
        base_lr: float = 1e-3,
        backbone_lr: float = 0.0,
        neck_lr: float | None = None,
        head_lr: float | None = None,
        head_lrs: dict[str, float] | None = None,
        weight_decay: float = 0.0,
    ):
        """Initialize multi-head optimizer config.

        Args:
            model: MultiHeadDetectionModel.
            base_lr: Base learning rate (default 1e-3).
            backbone_lr: Learning rate for backbone params (0.0 = frozen).
            neck_lr: Learning rate for neck params (defaults to base_lr).
            head_lr: Default learning rate for all heads (defaults to base_lr).
            head_lrs: Optional per-head LR overrides {head_name: lr}.
            weight_decay: Weight decay coefficient.
        """
        self.model = model
        self.base_lr = base_lr
        self.backbone_lr = backbone_lr
        self.neck_lr = neck_lr if neck_lr is not None else base_lr
        self.head_lr = head_lr if head_lr is not None else base_lr
        self.head_lrs = head_lrs or {}
        self.weight_decay = weight_decay

        # Build parameter groups
        self.param_groups = self._build_param_groups(model)

    def _is_backbone_param(self, name: str) -> bool:
        """Check if parameter name belongs to backbone layers."""
        return any(name.startswith(p) for p in self.BACKBONE_PREFIXES)

    def _is_neck_param(self, name: str) -> bool:
        """Check if parameter name belongs to neck layers."""
        return any(name.startswith(p) for p in self.NECK_PREFIXES)

    def _get_head_lr(self, name: str) -> float:
        """Get the learning rate for a head parameter."""
        # Check if it's a direct head param
        for h in self.model.head_names:
            if h in name:
                return self.head_lrs.get(h, self.head_lr)
        return self.head_lr

    def _build_param_groups(self, model):
        """Build parameter groups for backbone, neck, and heads.

        Returns:
            List of {params, lr} dicts suitable for optimizer initialization.
        """
        from yolo26mlx.engine.weight_loader import _get_param_names, _get_param

        top_params = model.parameters()
        param_names = _get_param_names(top_params, "")

        backbone_params = []
        neck_params = []
        head_params = []

        for name in param_names:
            param = _get_param(top_params, name)
            if self._is_backbone_param(name):
                backbone_params.append(param)
            elif self._is_neck_param(name):
                neck_params.append(param)
            elif any(h in name for h in self.model.head_names):
                head_params.append(param)
            else:
                # Fallback: treat non-backbone, non-neck params as head params
                # (includes neck intermediate layers)
                head_params.append(param)

        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": self.backbone_lr})
        if neck_params:
            groups.append({"params": neck_params, "lr": self.neck_lr})
        if head_params:
            groups.append({"params": head_params, "lr": self.head_lr})

        return groups

    def get_lr_for_param(self, name: str) -> float:
        """Get the learning rate for a specific parameter name."""
        if self._is_backbone_param(name):
            return self.backbone_lr
        elif self._is_neck_param(name):
            return self.neck_lr
        else:
            return self._get_head_lr(name)


class HeadEarlyStopping:
    """Per-head early stopping based on validation metrics.

    Tracks best validation mAP50 for each head independently and
    stops training for a head when no improvement is observed.
    """

    def __init__(self, patience: int = 20, min_delta: float = 0.001):
        """Initialize per-head early stopping.

        Args:
            patience: Number of epochs without improvement before stopping.
            min_delta: Minimum change to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_metrics = {}  # {head_name: best_mAP50}
        self.no_improve = {}  # {head_name: epochs without improvement}
        self.stopped_heads = set()

    def update(self, head_name: str, val_mAP50: float) -> bool:
        """Update early stopping state for a head.

        Args:
            head_name: Name of the head being evaluated.
            val_mAP50: Current validation mAP50 for this head.

        Returns:
            True if this head should be stopped (early stopping triggered).
        """
        if head_name in self.stopped_heads:
            return True

        best = self.best_metrics.get(head_name, 0.0)
        if val_mAP50 > best + self.min_delta:
            self.best_metrics[head_name] = val_mAP50
            self.no_improve[head_name] = 0
            return False
        else:
            self.no_improve[head_name] = self.no_improve.get(head_name, 0) + 1
            if self.no_improve[head_name] >= self.patience:
                self.stopped_heads.add(head_name)
                logger.info(
                    f"Head '{head_name}' early stopped at epoch with "
                    f"mAP50={val_mAP50:.4f} (best={best:.4f}, patience={self.patience})"
                )
                return True
            return False

    def is_stopped(self, head_name: str) -> bool:
        """Check if a specific head has stopped training."""
        return head_name in self.stopped_heads

    @property
    def all_stopped(self) -> bool:
        """Check if all heads have stopped."""
        return len(self.stopped_heads) >= self.n_heads if hasattr(self, "n_heads") else False
