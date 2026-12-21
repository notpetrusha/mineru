"""Compare fine-tuned ViT weights with the base model (new, not in repo).

Usage:
    python scripts/aux_head/check_vit_shift.py \
        --model models/MinerU2.5-Pro-2605-1.2B \
        --weights outputs/experiments/<exp>/best/vision_trainable.pt
"""
import argparse
from collections import defaultdict

import torch
from transformers import Qwen2VLForConditionalGeneration

PEFT_PREFIX = "base_model.model."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    base = dict(model.named_parameters())
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)

    rows = defaultdict(
        lambda: {"n": 0, "changed": 0, "delta": 0.0, "norm": 0.0}
    )
    for name, tuned in saved.items():
        ref = base[name.removeprefix(PEFT_PREFIX)].detach().float()
        tuned = tuned.float()
        row = rows["matrix" if tuned.ndim > 1 else "vector"]
        row["n"] += tuned.numel()
        row["changed"] += (tuned != ref).sum().item()
        row["delta"] += (tuned - ref).pow(2).sum().item()
        row["norm"] += ref.pow(2).sum().item()

    for key, row in rows.items():
        print(
            f"{key}: changed {row['changed'] / row['n']:.2%} of elements, "
            f"relative shift {(row['delta'] / row['norm']) ** 0.5:.2e}"
        )


if __name__ == "__main__":
    main()