"""Probe: can a per-patch MLP read the box mask from frozen ViT features?

New script (not in the repo). Run from the repo root:
    PYTHONPATH=scripts python scripts/aux_head/probe_frozen_head.py \
        --config configs/exp008_lora_r32_vit_last4_fp32_epochs6.yaml \
        [--vision-weights outputs/experiments/<exp>/best/vision_trainable.pt] \
        [--order merge|naive]
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from scripts.train_lora import (
    find_vision_blocks,
    load_config,
    load_records,
    move_to_device,
    prepare_example,
)

PEFT_PREFIX = "base_model.model."
FEATURES = {}


class StopForward(Exception):
    """Raised by the hook to skip the LLM: only ViT features are needed."""


def coverage_mask(objects, size=1036, patch=14):
    """Fraction of every patch covered by boxes, shape (size/patch,) * 2."""
    canvas = np.zeros((size, size), dtype=np.float32)
    for obj in objects:
        x1, y1, x2, y2 = (
            int(round(v * size / 1000)) for v in obj["bbox"]
        )
        canvas[y1:y2, x1:x2] = 1.0
    grid = size // patch
    return canvas.reshape(grid, patch, grid, patch).mean(axis=(1, 3))


def to_grid(feat, h, w, order):
    """(n_patches, D) -> (D, h, w); 'merge' = Qwen2-VL 2x2 window order."""
    dim = feat.shape[-1]
    if order == "merge":
        feat = feat.reshape(h // 2, w // 2, 2, 2, dim)
        feat = feat.permute(0, 2, 1, 3, 4)
    return feat.reshape(h, w, dim).permute(2, 0, 1).float()


def extract_features(model, inputs):
    FEATURES.clear()
    try:
        with torch.no_grad():
            model(**inputs)
    except StopForward:
        pass
    return FEATURES["vit"]


def run(model, head, records, data_dir, processor, device, order,
        optimizer=None):
    train = optimizer is not None
    head.train(train)
    loss_sum = inter = union = covered = total = 0.0
    for record in records:
        inputs, _ = prepare_example(record, data_dir, processor)
        inputs = move_to_device(inputs, device)
        _, h, w = inputs["image_grid_thw"][0].tolist()
        feat = to_grid(extract_features(model, inputs), h, w, order)
        target = torch.from_numpy(
            coverage_mask(record["objects"])
        ).to(device)
        assert target.shape == (h, w), (target.shape, (h, w))

        with torch.set_grad_enabled(train):
            logits = head(feat.unsqueeze(0))[0, 0]
            loss = F.binary_cross_entropy_with_logits(logits, target)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        pred, gt = logits.detach() > 0, target > 0.5
        loss_sum += loss.item()
        inter += (pred & gt).sum().item()
        union += (pred | gt).sum().item()
        covered += gt.sum().item()
        total += gt.numel()
    return {
        "bce": loss_sum / len(records),
        "iou": inter / max(union, 1),
        # IoU of the trivial "everything is a box" prediction
        "iou_all_ones": covered / total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--vision-weights", default=None)
    parser.add_argument("--order", choices=["merge", "naive"],
                        default="merge")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    config = load_config(args.config)
    random.seed(config["training"]["seed"])
    torch.manual_seed(config["training"]["seed"])
    device = torch.device("cuda:0")

    processor = AutoProcessor.from_pretrained(
        config["model"]["path"], trust_remote_code=True
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        config["model"]["path"],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    ).eval()

    if args.vision_weights:
        saved = torch.load(
            args.vision_weights, map_location="cpu", weights_only=True
        )
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, weight in saved.items():
                target = params[name.removeprefix(PEFT_PREFIX)]
                target.copy_(weight.to(target.device, target.dtype))

    def hook(module, inputs, output):
        FEATURES["vit"] = output[0] if isinstance(output, tuple) else output
        raise StopForward

    _, blocks = find_vision_blocks(model)
    blocks[-1].register_forward_hook(hook)

    train_path = Path(config["data"]["train"])
    val_path = Path(config["data"]["val"])
    train_records = load_records(train_path)
    val_records = load_records(val_path)

    head = nn.Sequential(
        nn.Conv2d(1280, 64, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(64, 1, kernel_size=1),
    ).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_records)
        train = run(model, head, train_records, train_path.parent,
                    processor, device, args.order, optimizer)
        val = run(model, head, val_records, val_path.parent,
                  processor, device, args.order)
        print(f"epoch {epoch} | order={args.order} | "
              f"train bce {train['bce']:.4f} iou {train['iou']:.3f} | "
              f"val bce {val['bce']:.4f} iou {val['iou']:.3f} "
              f"(all-ones {val['iou_all_ones']:.3f})")


if __name__ == "__main__":
    main()