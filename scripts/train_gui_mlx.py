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
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model weights (default: models/yolo26{size}.npz)")
    parser.add_argument("--size", type=str, default="n", choices=["n", "s", "m", "l", "x"],
                        help="Model size: n(ano), s(mall), m(edium), l(arge), x (default: n)")
    parser.add_argument("--scratch", action="store_true",
                        help="Train from scratch (random init) instead of fine-tuning")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (gradient accumulation to effective batch 64)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 0.01 for scratch, 0.000119 for finetune)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: results/gui_training_{size}.json)")
    parser.add_argument("--project", type=str, default="runs/train/gui",
                        help="Training project directory")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve size-dependent defaults
    SIZE_NAMES = {"n": "nano", "s": "small", "m": "medium", "l": "large", "x": "xlarge"}
    size_name = SIZE_NAMES[args.size]
    if args.model is None:
        args.model = f"models/yolo26{args.size}.npz"
    if args.output is None:
        args.output = f"results/gui_training_{args.size}.json"

    # Set default learning rate based on training mode
    if args.lr is None:
        args.lr = 0.01 if args.scratch else 0.000119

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
    logger.info(f"  From scratch: {args.scratch}")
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
        if args.scratch:
            logger.info("  Reinitializing weights (training from scratch)...")
            import mlx.core as mx
            import math

            def _reinit(key, module):
                if hasattr(module, 'weight') and isinstance(module.weight, mx.array):
                    shape = module.weight.shape
                    if len(shape) >= 2:
                        # Kaiming uniform (fan_in, mode='fan_in', nonlinearity='relu')
                        # For conv: shape = (out, kH, kW, in) in MLX
                        if len(shape) == 4:
                            fan_in = shape[3] * shape[1] * shape[2]  # in_ch * kH * kW
                        elif len(shape) == 2:
                            fan_in = shape[1]
                        else:
                            fan_in = shape[-1]
                        # gain for leaky_relu/silu ≈ sqrt(2)
                        gain = math.sqrt(2.0)
                        std = gain / math.sqrt(fan_in)
                        bound = math.sqrt(3.0) * std
                        module.weight = mx.random.uniform(-bound, bound, shape)
                    else:
                        # 1D params (e.g. BatchNorm weight): init to 1
                        module.weight = mx.ones_like(module.weight)
                if hasattr(module, 'bias') and isinstance(getattr(module, 'bias', None), mx.array):
                    module.bias = mx.zeros_like(module.bias)
                # Reset BatchNorm running stats
                if hasattr(module, 'running_mean') and isinstance(getattr(module, 'running_mean', None), mx.array):
                    module.running_mean = mx.zeros_like(module.running_mean)
                if hasattr(module, 'running_var') and isinstance(getattr(module, 'running_var', None), mx.array):
                    module.running_var = mx.ones_like(module.running_var)

            model.model.apply_to_modules(lambda k, m: _reinit(k, m))
            mx.eval(model.model.parameters())
            logger.info("  Weights reinitialized")
        else:
            logger.info("  Model loaded with pretrained weights")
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
            name=f"gui_{size_name}",
            exist_ok=True,
            val=True,
            verbose=True,
            freeze_bn=not args.scratch,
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
