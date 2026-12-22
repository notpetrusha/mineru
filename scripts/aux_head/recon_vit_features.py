"""Phase 0 recon: ViT feature shape, patch grid, grad_fn, patch order.

Temporary script, not part of the final code.
Usage (from scripts/): python recon_vit_features.py --config <exp004.yaml>
"""

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from scripts.train_lora import (
    configure_vision,
    find_vision_blocks,
    load_config,
    load_records,
    move_to_device,
    prepare_example,
)

FEATURES = {}


def patch_brightness(pixel_values):
    """Mean value of every patch, shape (n_patches,)."""
    n_patches = pixel_values.shape[0]
    return pixel_values.float().reshape(n_patches, -1).mean(dim=1).cpu()


def grid_naive(values, h, w):
    return values.reshape(h, w)


def grid_merge(values, h, w):
    """Qwen2-VL order: (h/2, w/2, 2, 2) merge windows."""
    grid = values.reshape(h // 2, w // 2, 2, 2).permute(0, 2, 1, 3)
    return grid.reshape(h, w)


def roughness(grid):
    """Mean absolute difference between neighbouring patches."""
    dx = (grid[:, 1:] - grid[:, :-1]).abs().mean()
    dy = (grid[1:] - grid[:-1]).abs().mean()
    return (dx + dy).item()


def to_image(grid, scale=4):
    grid = grid - grid.min()
    grid = grid / grid.max().clamp(min=1e-6)
    array = (grid * 255).byte().numpy()
    image = Image.fromarray(array, mode="L")
    return image.resize((image.width * scale, image.height * scale), Image.NEAREST)


def save_order_check(page_path, naive, merged, out_path):
    panels = [
        Image.open(page_path)
        .convert("L")
        .resize((merged.shape[1] * 4, merged.shape[0] * 4)),
        to_image(naive),
        to_image(merged),
    ]
    canvas = Image.new("L", (sum(p.width for p in panels), panels[0].height))
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    canvas.save(out_path)


def build_model(config, processor_path):
    model_path = Path(config["model"]["path"])
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    vision_cfg = config.get("vision", {})
    enabled = bool(vision_cfg.get("enabled", False))
    last_n = int(vision_cfg.get("unfreeze_last_n_blocks", 0)) if enabled else 0
    _, vision_ids = configure_vision(base_model, last_n)

    # Hook goes on the object of the last ViT block, before PEFT wrapping.
    _, blocks = find_vision_blocks(base_model)
    calls = []

    def hook(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        FEATURES["vit"] = out
        calls.append(tuple(out.shape))

    blocks[-1].register_forward_hook(hook)

    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_config)
    for parameter in model.parameters():
        if id(parameter) in vision_ids:
            parameter.requires_grad = True

    if config["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    model.train()
    return model, base_model, vision_ids, calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--out", default="recon_out")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        config["model"]["path"], trust_remote_code=True
    )
    model, base_model, vision_ids, calls = build_model(config, None)
    device = torch.device("cuda:0")

    vit_named = [
        (name, p) for name, p in model.named_parameters() if id(p) in vision_ids
    ]
    lora_params = [
        p for name, p in model.named_parameters() if p.requires_grad and "lora_" in name
    ]
    print("ViT trainable dtypes :", {p.dtype for _, p in vit_named})
    print("LoRA trainable dtypes:", {p.dtype for p in lora_params})

    train_path = Path(config["data"]["train"])
    records = load_records(train_path)[: args.n]
    image_token_id = base_model.config.image_token_id

    for i, record in enumerate(records):
        calls.clear()
        FEATURES.clear()
        page_path = train_path.parent / record["image"]
        print("\n" + "=" * 60)
        print(f"[{i}] {record['image']}")
        print("PIL image size (w, h):", Image.open(page_path).size)

        inputs, _ = prepare_example(record, train_path.parent, processor)
        inputs = move_to_device(inputs, device)

        grid_thw = inputs["image_grid_thw"][0].tolist()
        t, h, w = grid_thw
        n_img_tokens = (inputs["input_ids"] == image_token_id).sum().item()
        print(
            "image_grid_thw:",
            grid_thw,
            "| pixel_values:",
            tuple(inputs["pixel_values"].shape),
        )
        print(
            "input_ids len:",
            inputs["input_ids"].shape[1],
            "| image tokens:",
            n_img_tokens,
            "(expected",
            t * h * w // 4,
            ")",
        )

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs)

        feat = FEATURES["vit"]
        print(
            "hook calls:",
            len(calls),
            "| feat shape:",
            tuple(feat.shape),
            "| expected n_patches:",
            t * h * w,
        )
        print(
            "feat dtype:",
            feat.dtype,
            "| requires_grad:",
            feat.requires_grad,
            "| grad_fn:",
            type(feat.grad_fn).__name__ if feat.grad_fn else None,
        )
        print("CE loss:", outputs.loss.item())

        # Patch order: which layout gives a smooth, page-like image?
        brightness = patch_brightness(inputs["pixel_values"])
        naive = grid_naive(brightness, h, w)
        merged = grid_merge(brightness, h, w)
        print(
            f"roughness naive={roughness(naive):.4f} "
            f"merge-window={roughness(merged):.4f} (lower = correct)"
        )
        save_order_check(page_path, naive, merged, out_dir / f"order_check_{i}.png")

        if i == 0 and vit_named:
            # Does gradient from a loss on feat reach the unfrozen blocks?
            model.zero_grad(set_to_none=True)
            feat.float().pow(2).mean().backward()
            with_grad = [n for n, p in vit_named if p.grad is not None]
            print(f"ViT tensors with grad: {len(with_grad)}/{len(vit_named)}")
            if with_grad:
                print("  first:", with_grad[0])
                print("  last :", with_grad[-1])
            model.zero_grad(set_to_none=True)

        del inputs, outputs, feat
        FEATURES.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
