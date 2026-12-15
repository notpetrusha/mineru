import argparse
import os
from pathlib import Path

import torch
from doclayout_yolo import YOLOv10
from doclayout_yolo.nn.tasks import YOLOv10DetectionModel

# PyTorch 2.6+ совместимость: разрешаем загрузку пользовательского класса
torch.serialization.add_safe_globals([YOLOv10DetectionModel])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validation of fine-tuned DocLayout-YOLO model"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="configs/data.yaml",
        help="Path to dataset YAML",
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="outputs/doclayout_yolo/exp001_doclaynet_finetune/weights/best.pt",
        help="Path to trained checkpoint (best.pt / last.pt)",
    )

    parser.add_argument("--imgsz", type=int, default=1120)

    parser.add_argument("--batch", type=int, default=4)

    parser.add_argument("--workers", type=int, default=8)

    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--conf", type=float, default=0.001,
                        help="Confidence threshold for validation")

    parser.add_argument("--iou", type=float, default=0.7)

    parser.add_argument("--split", type=str, default="val",
                        help="Split to validate: val / test / train")

    parser.add_argument("--project", type=str, default="outputs/doclayout_yolo")

    parser.add_argument("--name", type=str, default="val_final")

    return parser.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)
    weights_path = Path(args.weights)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    print("=" * 60)
    print("DocLayout-YOLO validation")
    print("=" * 60)

    print(f"Dataset:    {data_path}")
    print(f"Weights:    {weights_path}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch:      {args.batch}")
    print(f"Device:     {args.device}")
    print(f"Split:      {args.split}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

    model = YOLOv10(str(weights_path))

    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        split=args.split,
        project=args.project,
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    print("\nValidation completed.")
    print(f"Validation outputs: {Path(args.project) / args.name}")

    # Итоговые метрики
    print("\n" + "=" * 60)
    print("Metrics summary")
    print("=" * 60)
    try:
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall:    {metrics.box.mr:.4f}")
        print(f"mAP50:     {metrics.box.map50:.4f}")
        print(f"mAP50-95:  {metrics.box.map:.4f}")
    except Exception as e:
        print(f"Could not extract metrics: {e}")

    return metrics


if __name__ == "__main__":
    main()