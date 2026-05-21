# Copyright (c) 2026 webAI, Inc.
"""
Fusion Strategies — Merge detections from multiple YOLO models.

Provides NMS, WBF (Weighted Box Fusion), and Hybrid fusion strategies
for combining bounding boxes from multiple YOLO models with potentially
overlapping or disjoint class sets.

Each detection is represented as [x1, y1, x2, y2, conf, cls] where
cls is already remapped to a global class ID.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Try to import ensemble-boxes library for production WBF
try:
    from ensemble_boxes import nms, nms_weighted, wbf_int10

    _HAS_ENSEMBLE_BOXES = True
except ImportError:
    _HAS_ENSEMBLE_BOXES = False


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of boxes.

    Args:
        boxes_a: (M, 4) boxes in [x1, y1, x2, y2] format.
        boxes_b: (N, 4) boxes in [x1, y1, x2, y2] format.

    Returns:
        (M, N) IoU matrix.
    """
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    # Intersection
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)

    # Areas
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0, intersection / union, 0.0)


# ---------------------------------------------------------------------------
# NMS Fusion
# ---------------------------------------------------------------------------


def nms_fusion(
    all_boxes: np.ndarray,
    conf_threshold: float = 0.01,
    iou_threshold: float = 0.45,
) -> np.ndarray:
    """Merge detections via standard Non-Maximum Suppression.

    Runs one unified NMS pass across all boxes from all models.
    Best when models have minimal or no class overlap.

    Args:
        all_boxes: (N, 6) array [x1, y1, x2, y2, conf, cls] — already
                   remapped to global class IDs.
        conf_threshold: Minimum confidence to keep before NMS.
        iou_threshold: IoU threshold for suppression.

    Returns:
        (M, 6) merged boxes with M <= N.
    """
    if len(all_boxes) == 0:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    # Filter by confidence
    mask = all_boxes[:, 4] >= conf_threshold
    all_boxes = all_boxes[mask]

    if len(all_boxes) == 0:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    # Standard NMS
    boxes = all_boxes[:, :4].copy()
    scores = all_boxes[:, 4].copy()
    classes = all_boxes[:, 5].copy()

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        ov = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ov <= iou_threshold)[0]
        order = order[inds + 1]

    keep_arr = np.array(keep, dtype=int)
    result = np.concatenate(
        [
            boxes[keep_arr],
            scores[keep_arr, None],
            classes[keep_arr, None],
        ],
        axis=1,
    )
    return result  # (N, 6)


# ---------------------------------------------------------------------------
# Weighted Box Fusion (WBF)
# ---------------------------------------------------------------------------


def wbf_fusion(
    all_boxes: np.ndarray,
    model_weights: dict[int, float] | None = None,
    conf_threshold: float = 0.01,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
) -> np.ndarray:
    """Merge detections via Weighted Box Fusion.

    Merges overlapping boxes as a confidence-weighted average, regardless
    of class overlap. This preserves detections from all models and
    averages positions for better localization.

    Uses the ``ensemble-boxes`` library (``wbf_int10``) when available for
    production-quality WBF. Falls back to a simple NumPy-based weighted
    average when the library is not installed.

    Args:
        all_boxes: (N, 6) array [x1, y1, x2, y2, conf, cls].
        model_weights: Optional dict mapping (model_idx, local_cls) → weight.
        conf_threshold: Minimum confidence to consider.
        iou_threshold: IoU threshold for grouping boxes into clusters.
        max_detections: Maximum output detections.

    Returns:
        (M, 6) merged boxes with M <= max_detections.
    """
    if len(all_boxes) == 0:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    classes = np.unique(all_boxes[:, 5])
    result_parts = []

    for cls_id in classes:
        cls_mask = all_boxes[:, 5] == cls_id
        cls_boxes = all_boxes[cls_mask]

        # Filter by confidence
        conf_mask = cls_boxes[:, 4] >= conf_threshold
        cls_boxes = cls_boxes[conf_mask]

        if len(cls_boxes) == 0:
            continue

        boxes_xyxy = cls_boxes[:, :4].copy()
        scores = cls_boxes[:, 4].copy()

        if _HAS_ENSEMBLE_BOXES:
            # Production WBF from ensemble-boxes library
            # wbf_int10 returns: boxes (N,4), scores (N,), weights (N,)
            try:
                boxes_list = [boxes_xyxy]
                scores_list = [scores]
                weights_list = [np.ones(len(scores), dtype=float)]
                merged_boxes, confidences, _ = wbf_int10(
                    boxes_list, scores_list, weights_list, iou_threshold
                )
                if len(merged_boxes) > 0:
                    n_out = len(merged_boxes)
                    fused = np.zeros((n_out, 6), dtype=all_boxes.dtype)
                    fused[:, :4] = merged_boxes
                    fused[:, 4] = confidences
                    fused[:, 5] = float(cls_id)
                    result_parts.append(fused)
                continue
            except Exception as exc:
                logger.debug(
                    "ensemble-boxes wbf_int10 failed for cls %d: %s, "
                    "falling back to simple avg", cls_id, exc
                )

        # ── Fallback: simple confidence-weighted average ──────────────
        n = len(boxes_xyxy)

        # Compute pairwise IoU
        iou = _iou_matrix(boxes_xyxy, boxes_xyxy)

        # Assign boxes to clusters via IoU threshold
        # Simple greedy clustering: for each unassigned box, find assigned boxes
        # with high IoU and merge; otherwise start a new cluster
        clusters = []  # list of (start_idx, end_idx) tuples
        cluster_assignment = np.full(n, -1, dtype=int)  # box → cluster index

        for i in range(n):
            if cluster_assignment[i] >= 0:
                continue
            # Check if this box has high IoU with any existing cluster
            found_cluster = -1
            for c, (start, end) in enumerate(clusters):
                if np.any(iou[start:end, i] >= iou_threshold):
                    found_cluster = c
                    break

            if found_cluster >= 0:
                # Add to existing cluster
                clusters[found_cluster] = (clusters[found_cluster][0], i + 1)
                cluster_assignment[i] = found_cluster
            else:
                # Start new cluster
                clusters.append((i, i + 1))
                cluster_assignment[i] = len(clusters) - 1

        # Fuse each cluster
        for start, end in clusters:
            cluster = np.arange(start, end)
            cluster_boxes = boxes_xyxy[cluster]
            cluster_scores = scores[cluster]

            # Weighted average of coordinates
            weights = cluster_scores.copy()
            w_sum = weights.sum()

            if w_sum > 0:
                x1 = np.sum(weights * cluster_boxes[:, 0]) / w_sum
                y1 = np.sum(weights * cluster_boxes[:, 1]) / w_sum
                x2 = np.sum(weights * cluster_boxes[:, 2]) / w_sum
                y2 = np.sum(weights * cluster_boxes[:, 3]) / w_sum
                conf = np.max(cluster_scores)
            else:
                x1, y1, x2, y2 = cluster_boxes[0]
                conf = cluster_scores[0]

            result_parts.append(
                np.array([x1, y1, x2, y2, conf, float(cls_id)])
            )

    if not result_parts:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    result = np.stack(result_parts, axis=0)

    # Sort by confidence and apply max_detections
    if len(result) > max_detections:
        top_k = np.argsort(-result[:, 4])[:max_detections]
        result = result[top_k]

    return result


# ---------------------------------------------------------------------------
# Hybrid Fusion
# ---------------------------------------------------------------------------


def hybrid_fusion(
    all_boxes: np.ndarray,
    disjoint_classes: set[int],
    iou_threshold: float = 0.45,
    conf_threshold: float = 0.01,
    max_detections: int = 300,
) -> np.ndarray:
    """Merge detections via Hybrid fusion.

    For classes that are disjoint across models (no overlap), uses NMS.
    For overlapping classes, uses WBF.

    Args:
        all_boxes: (N, 6) array [x1, y1, x2, y2, conf, cls].
        disjoint_classes: Set of class IDs that are disjoint (use NMS).
        iou_threshold: IoU threshold for fusion.
        conf_threshold: Minimum confidence.
        max_detections: Maximum output detections.

    Returns:
        (M, 6) merged boxes.
    """
    if len(all_boxes) == 0:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    classes = np.unique(all_boxes[:, 5])
    result_parts = []

    for cls_id in classes:
        cls_mask = all_boxes[:, 5] == cls_id
        cls_boxes = all_boxes[cls_mask].copy()

        if cls_id in disjoint_classes:
            # Use NMS for disjoint classes
            merged = nms_fusion(
                cls_boxes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
        else:
            # Use WBF for overlapping classes
            merged = wbf_fusion(
                cls_boxes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
            )

        if len(merged) > 0:
            result_parts.append(merged)

    if not result_parts:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    result = np.concatenate(result_parts, axis=0)

    if len(result) > max_detections:
        top_k = np.argsort(-result[:, 4])[:max_detections]
        result = result[top_k]

    return result


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def fuse_detections(
    all_boxes: np.ndarray,
    strategy: str = "wbf",
    conf_threshold: float = 0.01,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
    disjoint_classes: set[int] | None = None,
    model_weights: dict[int, float] | None = None,
) -> np.ndarray:
    """Dispatch to the appropriate fusion strategy.

    Args:
        all_boxes: (N, 6) array [x1, y1, x2, y2, conf, cls].
        strategy: "nms", "wbf", or "hybrid".
        conf_threshold: Minimum confidence to keep.
        iou_threshold: IoU threshold for suppression/fusion.
        max_detections: Maximum output detections.
        disjoint_classes: For hybrid mode, set of disjoint class IDs.
        model_weights: For WBF mode, per-class model weights.

    Returns:
        (M, 6) merged detections.
    """
    if len(all_boxes) == 0:
        return np.empty((0, 6), dtype=all_boxes.dtype)

    strategy = strategy.lower().strip()

    if strategy == "nms":
        return nms_fusion(all_boxes, conf_threshold, iou_threshold)
    elif strategy == "wbf":
        return wbf_fusion(
            all_boxes,
            model_weights=model_weights,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
    elif strategy == "hybrid":
        if disjoint_classes is None:
            raise ValueError("disjoint_classes required for hybrid fusion")
        return hybrid_fusion(
            all_boxes,
            disjoint_classes,
            iou_threshold=iou_threshold,
            conf_threshold=conf_threshold,
            max_detections=max_detections,
        )
    else:
        raise ValueError(f"Unknown fusion strategy: {strategy}. Choose 'nms', 'wbf', or 'hybrid'.")
