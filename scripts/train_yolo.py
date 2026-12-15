
import argparse
import os
from pathlib import Path

from doclayout_yolo import YOLOv10


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tuning DocLayout-YOLO on custom document layout dataset"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="data/doclayout_yolo/data.yaml",
        help="Path to dataset YAML",
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="models/doclayout_yolo_doclaynet.pt",
        help="Pretrained DocLayout-YOLO checkpoint",
    )

    parser.add_argument("--epochs", type=int, default=100)

    parser.add_argument("--imgsz", type=int, default=1120)

    parser.add_argument("--batch", type=int, default=4)

    parser.add_argument("--workers", type=int, default=8)

    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--project", type=str, default="outputs/doclayout_yolo")

    parser.add_argument("--name", type=str, default="exp001_doclaynet_finetune")

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lr0", type=float, default=0.002)

    parser.add_argument("--patience", type=int, default=25)

    return parser.parse_args()


def main():

    args = parse_args()

    data_path = Path(args.data)
    weights_path = Path(args.weights)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    if not weights_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {weights_path}")

    print("=" * 60)
    print("DocLayout-YOLO fine-tuning")
    print("=" * 60)

    print(f"Dataset:    {data_path}")
    print(f"Weights:    {weights_path}")
    print(f"Epochs:     {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch:      {args.batch}")
    print(f"Device:     {args.device}")
    print(f"LR:         {args.lr0}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

    model = YOLOv10(str(weights_path))

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        lr0=args.lr0,
        patience=args.patience,
        close_mosaic=10,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        amp=False,
        exist_ok=False,
    )

    print("\nTraining completed.")

    print(f"Training outputs: " f"{Path(args.project) / args.name}")

    print("Checkpoints:")
    print(Path(args.project) / args.name / "weights" / "best.pt")

    print(Path(args.project) / args.name / "weights" / "last.pt")

    return results


if __name__ == "__main__":
    main()
