#!/bin/bash
# Train YOLO26 Nano on GUI dataset using MLX backend
#
# Usage:
#   bash scripts/train_nano.sh                  # Default: 50 epochs
#   bash scripts/train_nano.sh --epochs 100     # Custom epochs
#   bash scripts/train_nano.sh --batch 16       # Custom batch size
#   bash scripts/train_nano.sh --lr 0.0001      # Custom learning rate
#
# Prerequisites:
#   1. Dataset generated: datasets/gui/images/train/ and datasets/gui/images/val/
#   2. YOLO26 Nano converted: yolo-mlx/models/yolo26n.npz
#   3. Virtual environment activated with yolo-mlx installed

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
Yolo_MLX_DIR="$(dirname "$PROJECT_DIR")/yolo-mlx"

# Defaults
EPOCHS=50
BATCH=32
LR=0.000119
MODELS="n"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch)  BATCH="$2";  shift 2 ;;
        --lr)     LR="$2";     shift 2 ;;
        --models) MODELS="$2"; shift 2 ;;
        *)        echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "=============================================="
echo "  YOLO26 Nano Training — GUI Dataset"
echo "=============================================="
echo "  Epochs:      $EPOCHS"
echo "  Batch size:  $BATCH"
echo "  LR:          $LR"
echo "  Models:      $MODELS"
echo "  Project:     $PROJECT_DIR"
echo "  YOLO-MLX:    $Yolo_MLX_DIR"
echo "=============================================="
echo ""

# Verify prerequisites
if [ ! -f "$PROJECT_DIR/datasets/gui/images/train/scene_000001.png" ]; then
    echo "ERROR: Dataset not found. Run 'python scripts/generate_dataset.py' first."
    exit 1
fi

if [ ! -f "$Yolo_MLX_DIR/models/yolo26n.npz" ]; then
    echo "ERROR: yolo26n.npz not found. Copy from yolo-mlx/models/ first."
    echo "  cp $Yolo_MLX_DIR/models/yolo26n.npz $PROJECT_DIR/models/"
    exit 1
fi

# Copy model to project
mkdir -p "$PROJECT_DIR/models"
cp "$Yolo_MLX_DIR/models/yolo26n.npz" "$PROJECT_DIR/models/yolo26n_gui.npz"

# Run training
cd "$Yolo_MLX_DIR"

python scripts/benchmark_yolo26_training_mlx.py \
    --models $MODELS \
    --epochs $EPOCHS \
    --batch $BATCH \
    --lr $LR \
    --data "$PROJECT_DIR/configs/gui_classes.yaml" \
    --model "$PROJECT_DIR/models/yolo26n_gui.npz" \
    --output "$PROJECT_DIR/results/yolo26_gui_training.json"

echo ""
echo "Training complete. Results saved to:"
echo "  $PROJECT_DIR/results/yolo26_gui_training.json"

# Run evaluation
echo ""
echo "Running evaluation on validation set..."
python scripts/evaluate_coco_val.py \
    --data "$PROJECT_DIR/configs/gui_classes.yaml" \
    --model "$PROJECT_DIR/models/yolo26n_gui.npz" \
    --output "$PROJECT_DIR/results/yolo26_gui_evaluation.json"

echo ""
echo "Evaluation complete."
echo "  Results: $PROJECT_DIR/results/yolo26_gui_evaluation.json"
