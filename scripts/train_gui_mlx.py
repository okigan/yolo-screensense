#!/usr/bin/env python3
"""
Train YOLO26 on GUI dataset using MLX backend.

Usage:
    python scripts/train_gui_mlx.py --data configs/gui_classes.yaml --model models/yolo26n.npz
    python scripts/train_gui_mlx.py --epochs 50 --batch 32 --lr 0.0001
    python scripts/train_gui_mlx.py --epochs 10 --batch 8  # Quick test

Requires: yolo-mlx package installed, MLX available (Apple Silicon).
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

# Add yolo-mlx to path
Yolo_MLX_DIR = Path(__file__).parent.parent.parent / "yolo-mlx"
sys.path.insert(0, str(Yolo_MLX_DIR))

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO26 on GUI dataset (MLX)")
    parser.add_argument("--data", type=str, default="configs/gui_classes.yaml",
                        help="Path to dataset YAML config")
    parser.add_argument("--model", type=str, default="models/yolo26n.npz",
                        help="Path to .npz model weights")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.000119, help="Learning rate")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--output", type=str, default="results/gui_training.json",
                        help="Output JSON path")
    parser.add_argument("--project", type=str, default="runs/train/gui",
                        help="Training project directory")
    return parser.parse_args()


def main():
    args = parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("=" * 60)
    logger.info("  YOLO26 MLX Training — GUI Dataset")
    logger.info("=" * 60)

    # Verify prerequisites
    try:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        logger.info(f"✅ MLX device: {mx.default_device()}")
    except ImportError:
        logger.error("❌ MLX not available. Install: uv pip install mlx")
        sys.exit(1)

    # Check data config
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"❌ Data config not found: {data_path}")
        sys.exit(1)

    # Check model weights
    model_path = Path(args.model)
    if not model_path.exists():
        logger.error(f"❌ Model weights not found: {model_path}")
        sys.exit(1)

    logger.info(f"  Data config:  {data_path}")
    logger.info(f"  Model:        {model_path}")
    logger.info(f"  Epochs:       {args.epochs}")
    logger.info(f"  Batch size:   {args.batch}")
    logger.info(f"  LR:           {args.lr}")
    logger.info(f"  Image size:   {args.imgsz}")
    logger.info("=" * 60)
    logger.info("")

    # Import yolo-mlx
    try:
        from yolo26mlx import YOLO
        from yolo26mlx.engine.trainer import Trainer
    except ImportError as e:
        logger.error(f"❌ YOLO26 MLX not available: {e}")
        logger.error("   Install yolo-mlx: cd yolo-mlx && uv pip install -e .")
        sys.exit(1)

    # Load model
    logger.info(f"  Loading model from {model_path}...")
    try:
        model = YOLO(str(model_path))
        logger.info("  Model loaded successfully")
    except Exception as e:
        logger.error(f"  Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Create trainer
    logger.info("  Creating trainer...")
    trainer = Trainer(model=model.model, task="detect")

    # Create output directory
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Train
    start_time = time.perf_counter()
    logger.info(f"  Starting training: {args.epochs} epochs, batch={args.batch}")
    logger.info("")

    try:
        train_results = trainer(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            lr=args.lr,
            patience=args.epochs + 1,
            save_period=-1,
            project=args.project,
            name="gui_nano",
            exist_ok=True,
            val=True,
            verbose=True,
        )
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed = time.perf_counter() - start_time

    # Extract results
    metrics = {}
    if train_results:
        # Try to extract metrics from train_results
        if hasattr(train_results, 'results'):
            metrics = train_results.results
        elif isinstance(train_results, dict):
            metrics = train_results

    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "data": str(data_path),
            "model": str(model_path),
            "epochs": args.epochs,
            "batch_size": args.batch,
            "lr": args.lr,
            "imgsz": args.imgsz,
        },
        "training_time_s": elapsed,
        "metrics": metrics,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  Training complete!")
    logger.info(f"  Time: {elapsed:.1f}s ({elapsed/args.epochs:.1f}s/epoch)")
    logger.info(f"  Results: {args.output}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
