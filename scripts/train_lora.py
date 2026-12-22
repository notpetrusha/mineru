import argparse
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_vision_blocks(base_model):
    """Locate the Vision Transformer ModuleList."""
    candidates = []
    for name, module in base_model.named_modules():
        blocks = getattr(module, "blocks", None)
        if "visual" in name.lower() and isinstance(blocks, torch.nn.ModuleList) and len(blocks):
            candidates.append((name, blocks))
    if not candidates:
        raise RuntimeError("Could not locate Vision Transformer blocks under a module named 'visual'.")
    candidates.sort(key=lambda item: (len(item[1]), item[0].count(".")), reverse=True)
    return candidates[0]


def configure_vision(base_model, last_n_blocks):
    """Freeze the base model and unfreeze the last N visual transformer blocks."""
    if last_n_blocks < 0:
        raise ValueError("vision.unfreeze_last_n_blocks must be >= 0")
    for p in base_model.parameters():
        p.requires_grad = False
    if last_n_blocks == 0:
        return None, set()
    module_name, blocks = find_vision_blocks(base_model)
    if last_n_blocks > len(blocks):
        raise ValueError(f"Requested {last_n_blocks} blocks, but {module_name} has {len(blocks)}.")
    selected_ids = set()
    for block in list(blocks)[-last_n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True
            selected_ids.add(id(p))
    return module_name, selected_ids


def save_vision_weights(model, vision_param_ids, folder):
    if not vision_param_ids:
        return
    state = {
        name: p.detach().cpu().contiguous()
        for name, p in model.named_parameters()
        if id(p) in vision_param_ids
    }
    if not state:
        raise RuntimeError("No trainable Vision Transformer parameters found while saving.")
    torch.save(state, folder / "vision_trainable.pt")


def load_vision_weights(model, vision_param_ids, folder):
    if not vision_param_ids:
        return
    path = folder / "vision_trainable.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; this checkpoint has no fine-tuned ViT weights.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    current = {
        name: p for name, p in model.named_parameters()
        if id(p) in vision_param_ids
    }
    if set(current) != set(saved):
        raise RuntimeError(
            "ViT checkpoint keys do not match the current model. "
            f"Missing={sorted(set(current)-set(saved))[:5]}, "
            f"unexpected={sorted(set(saved)-set(current))[:5]}"
        )
    with torch.no_grad():
        for name, p in current.items():
            p.copy_(saved[name].to(device=p.device, dtype=p.dtype))


def save_artifacts(model, processor, folder, vision_param_ids):
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    save_vision_weights(model, vision_param_ids, folder)


def directory_has_result_files(folder):
    return folder.exists() and any(
        p.is_file() and p.name != "config.yaml"
        for p in folder.rglob("*")
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare_example(record, data_dir, processor):
    image_path = data_dir / record["image"]

    image = Image.open(image_path).convert("RGB")

    user_message = {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": record["prompt"]},
        ],
    }

    messages = [
        user_message,
        {
            "role": "assistant",
            "content": record["target"],
        },
    ]

    full = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    prompt = processor.apply_chat_template(
        [user_message],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )

    input_ids = full["input_ids"]
    prompt_len = prompt["input_ids"].shape[1]

    assert torch.equal(
        input_ids[0, :prompt_len],
        prompt["input_ids"][0],
    ), f"Prompt mismatch: {record['image']}"

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    valid_tokens = (labels != -100).sum().item()

    assert valid_tokens > 0

    inputs = {
        key: value
        for key, value in full.items()
        if key != "assistant_masks"
    }

    inputs["labels"] = labels

    return inputs, valid_tokens


def move_to_device(inputs, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_val_loss,
    total_steps,
    output_path,
    vision_param_ids,
):
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path)
    save_vision_weights(model, vision_param_ids, output_path)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "total_steps": total_steps,
        "vision_enabled": bool(vision_param_ids),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }

    torch.save(
        state,
        output_path / "training_state.pt",
    )


def evaluate(model, records, data_dir, processor, device):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():
        for record in tqdm(
            records,
            desc="Validation",
            leave=False,
        ):
            inputs, valid_tokens = prepare_example(
                record,
                data_dir,
                processor,
            )

            inputs = move_to_device(inputs, device)

            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
            ):
                outputs = model(**inputs)

            loss = outputs.loss

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

            del inputs, outputs, loss

    model.train()

    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(
        description="MinerU2.5-Pro LoRA fine-tuning"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML config",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint directory to resume from",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of epochs",
    )

    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)

    experiment_name = config["experiment"]["name"]

    model_path = Path(config["model"]["path"])

    train_path = Path(config["data"]["train"])
    val_path = Path(config["data"]["val"])

    training_config = config["training"]
    lora_config = config["lora"]

    seed = training_config["seed"]

    epochs = (
        args.epochs
        if args.epochs is not None
        else training_config["epochs"]
    )

    batch_size = training_config["batch_size"]
    grad_accumulation = training_config[
        "gradient_accumulation_steps"
    ]

    learning_rate = training_config["learning_rate"]
    weight_decay = training_config["weight_decay"]
    warmup_ratio = training_config["warmup_ratio"]
    max_grad_norm = training_config["max_grad_norm"]

    rank = lora_config["rank"]
    alpha = lora_config["alpha"]
    dropout = lora_config["dropout"]
    target_modules = lora_config["target_modules"]

    output_root = Path(config["output"]["root"])
    output_dir = output_root / experiment_name

    checkpoints_dir = output_dir / "checkpoints"
    best_dir = output_dir / "best"
    final_dir = output_dir / "final"
    history_path = output_dir / "training_history.json"

    # The current training loop processes one image per forward pass.
    if batch_size != 1:
        raise ValueError(
            "Only batch_size=1 is currently supported. "
            "Use gradient accumulation to increase effective batch size."
        )

    if epochs <= 0:
        raise ValueError("epochs must be positive")

    if grad_accumulation <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive"
        )

    set_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")

    # Check before creating subdirectories. Empty folders are safe to reuse.
    if args.resume is None and directory_has_result_files(output_dir):
        raise FileExistsError(
            f"Experiment directory already contains result files: {output_dir}. "
            "Use a new experiment name or --resume."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        config_path,
        output_dir / "config.yaml",
    )

    print("=" * 70)
    print("MinerU2.5-Pro LoRA fine-tuning")
    print("=" * 70)

    free_memory, total_memory = torch.cuda.mem_get_info()

    print(
        f"GPU memory: "
        f"{free_memory / 1024**3:.2f} GB free / "
        f"{total_memory / 1024**3:.2f} GB total"
    )

    train_records = load_records(train_path)
    val_records = load_records(val_path)

    print(f"Train pages: {len(train_records)}")
    print(f"Validation pages: {len(val_records)}")

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    print("\nLoading base model...")

    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )

    base_model.config.use_cache = False

    vision_cfg = config.get("vision", {})
    vision_enabled = bool(vision_cfg.get("enabled", False))
    last_n_blocks = int(vision_cfg.get("unfreeze_last_n_blocks", 0)) if vision_enabled else 0
    vision_lr = float(vision_cfg.get("learning_rate", 1e-5))
    vision_wd = float(vision_cfg.get("weight_decay", weight_decay))
    vision_fp32 = bool(vision_cfg.get("fp32", False))

    vision_module_name, vision_param_ids = configure_vision(base_model, last_n_blocks)
    if vision_param_ids:
        print(
            f"Vision Encoder: {vision_module_name}; "
            f"unfrozen last {last_n_blocks} blocks; "
            f"{len(vision_param_ids):,} trainable tensors"
        )
    else:
        print("Vision Encoder: fully frozen")

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"\\nResuming from: {resume_path}")
        model = PeftModel.from_pretrained(
            base_model, resume_path, is_trainable=True
        )
    else:
        peft_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, peft_config)

    # PEFT freezes the base model while attaching LoRA; re-enable selected ViT blocks.
    for parameter in model.parameters():
        if id(parameter) in vision_param_ids:
            parameter.requires_grad = True
            if vision_fp32:
                # Master weights in fp32: bf16 rounds away small updates.
                parameter.data = parameter.data.float()

    if args.resume:
        load_vision_weights(model, vision_param_ids, resume_path)

    model.print_trainable_parameters()

    if training_config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
            }
        )

        model.enable_input_require_grads()

    model.train()

    lora_parameters = [
        p for name, p in model.named_parameters()
        if p.requires_grad and "lora_" in name
    ]
    vision_parameters = [
        p for p in model.parameters()
        if p.requires_grad and id(p) in vision_param_ids
    ]
    print("ViT trainable dtypes:", {p.dtype for p in vision_parameters})
    if not lora_parameters:
        raise RuntimeError("No trainable LoRA parameters were found.")

    optimizer_groups = [{
        "params": lora_parameters,
        "lr": learning_rate,
        "weight_decay": weight_decay,
    }]
    if vision_parameters:
        optimizer_groups.append({
            "params": vision_parameters,
            "lr": vision_lr,
            "weight_decay": vision_wd,
        })
    trainable_parameters = lora_parameters + vision_parameters
    optimizer = torch.optim.AdamW(optimizer_groups)

    steps_per_epoch = math.ceil(
        len(train_records) / grad_accumulation
    )

    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")

    if args.resume:
        state_path = Path(args.resume) / "training_state.pt"

        if not state_path.exists():
            raise FileNotFoundError(
                "training_state.pt is missing. "
                "Cannot resume optimizer and scheduler."
            )

        state = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )

        if state["total_steps"] != total_steps:
            raise ValueError(
                "The total number of optimizer steps differs "
                "from the original training run.\n"
                f"Checkpoint: {state['total_steps']}\n"
                f"Current config: {total_steps}\n"
                "Resume using the original training configuration."
            )

        if bool(state.get("vision_enabled", False)) != bool(vision_param_ids):
            raise ValueError("Checkpoint and config disagree about Vision Encoder fine-tuning.")

        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

        start_epoch = state["epoch"] + 1
        global_step = state["global_step"]
        best_val_loss = state["best_val_loss"]

        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(
            state["cuda_rng_state"]
        )

        print(f"Resume epoch: {start_epoch}")
        print(f"Global step: {global_step}")
        print(f"Best val loss: {best_val_loss:.6f}")

    if history_path.exists() and args.resume:
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    print("\nTraining configuration:")
    print(f"Experiment: {experiment_name}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Gradient accumulation: {grad_accumulation}")
    print(f"Effective batch size: {batch_size * grad_accumulation}")
    print(f"LoRA rank: {rank}")
    print(f"LoRA alpha: {alpha}")
    print(f"LoRA learning rate: {learning_rate}")
    if vision_parameters:
        print(f"ViT learning rate: {vision_lr}")
        print(f"ViT trainable tensors: {len(vision_param_ids):,}")
    print(f"Weight decay: {weight_decay}")
    print(f"Total optimizer steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Output directory: {output_dir}")

    for epoch in range(start_epoch, epochs + 1):

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{epochs}")
        print("=" * 70)

        model.train()
        random.shuffle(train_records)

        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_tokens = 0

        epoch_loss_sum = 0.0
        epoch_tokens = 0

        accumulation_count = 0
        accumulation_tokens = 0

        progress = tqdm(
            enumerate(train_records),
            total=len(train_records),
            desc=f"Train epoch {epoch}",
        )

        for idx, record in progress:

            inputs, valid_tokens = prepare_example(
                record,
                train_path.parent,
                processor,
            )

            inputs = move_to_device(inputs, device)

            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
            ):
                outputs = model(**inputs)

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at sample {idx}: "
                    f"{loss.item()}"
                )

            raw_loss = loss.item()

            # Token-weighted gradient accumulation.
            (loss * valid_tokens).backward()

            accumulation_count += 1
            accumulation_tokens += valid_tokens

            epoch_loss_sum += raw_loss * valid_tokens
            epoch_tokens += valid_tokens

            running_loss += raw_loss * valid_tokens
            running_tokens += valid_tokens

            del inputs, outputs, loss

            is_accumulation_step = (
                accumulation_count == grad_accumulation
            )

            is_last_batch = idx == len(train_records) - 1

            if is_accumulation_step or is_last_batch:

                # Normalize by the number of target tokens
                # in the current accumulation window.
                for param in trainable_parameters:
                    if param.grad is not None:
                        param.grad.div_(accumulation_tokens)

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=max_grad_norm,
                )

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                global_step += 1

                accumulation_count = 0
                accumulation_tokens = 0

                progress.set_postfix(
                    loss=f"{running_loss / running_tokens:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    step=global_step,
                )

        train_loss = epoch_loss_sum / epoch_tokens

        print(f"\nTrain loss: {train_loss:.6f}")

        print("\nRunning validation...")

        val_loss = evaluate(
            model,
            val_records,
            val_path.parent,
            processor,
            device,
        )

        print(f"Validation loss: {val_loss:.6f}")

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_step": global_step,
            "learning_rate": scheduler.get_last_lr()[0],
        }

        history.append(epoch_metrics)

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(
                history,
                f,
                indent=2,
                ensure_ascii=False,
            )

        # Update the best adapter first.
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            print(
                f"\nNew best validation loss: "
                f"{best_val_loss:.6f}"
            )

            save_artifacts(model, processor, best_dir, vision_param_ids)

        # Save checkpoint after every epoch.
        checkpoint_path = checkpoints_dir / f"epoch-{epoch}"

        print(f"\nSaving checkpoint: {checkpoint_path}")

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            global_step,
            best_val_loss,
            total_steps,
            checkpoint_path,
            vision_param_ids,
        )

        # Save the latest adapter.
        save_artifacts(model, processor, final_dir, vision_param_ids)

        print("\nEpoch summary:")
        print(f"  Train loss: {train_loss:.6f}")
        print(f"  Val loss:   {val_loss:.6f}")
        print(f"  Best val:   {best_val_loss:.6f}")
        print(f"  Steps:      {global_step}")

    print("\n" + "=" * 70)
    print("TRAINING FINISHED")
    print("=" * 70)

    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best adapter: {best_dir}")
    print(f"Final adapter: {final_dir}")
    print(f"History: {history_path}")


if __name__ == "__main__":
    main()