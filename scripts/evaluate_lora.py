import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from peft import PeftModel
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from tqdm import tqdm


CATEGORIES = [
    "caption",
    "equation",
    "list_item",
    "page_number",
    "image",
    "paragraph_title",
    "table",
    "text",
    "title",
    "doc_title",
]

CATEGORY_MAPPING = {
    "image_caption": "caption",
    "table_caption": "caption",
    "caption": "caption",
}

LAYOUT_PATTERN = re.compile(
    r"<\|box_start\|>(\d+)\s+(\d+)\s+(\d+)\s+(\d+)"
    r"<\|box_end\|><\|ref_start\|>(\w+?)<\|ref_end\|>"
    r"(?:(<\|rotate_(?:up|right|down|left)\|>))?"
    r"(.*?)(?=<\|box_start\|>|$)"
)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_records(data_path):
    records = []

    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


def select_diverse_records(records, limit):
    """Select pages with good coverage of rare categories."""

    if limit <= 0 or limit >= len(records):
        return records

    category_counts = Counter(
        obj["category"]
        for record in records
        for obj in record["objects"]
    )

    remaining = list(range(len(records)))
    selected = []

    while remaining and len(selected) < limit:
        best_idx = None
        best_score = -1

        for idx in remaining:
            counts = Counter(
                obj["category"]
                for obj in records[idx]["objects"]
            )

            score = sum(
                count / (category_counts[category] ** 0.5)
                for category, count in counts.items()
            )

            if score > best_score:
                best_score = score
                best_idx = idx

        selected.append(records[best_idx])
        remaining.remove(best_idx)

    return selected


def load_vision_weights(model, checkpoint_path):
    """
    Restore the fine-tuned ViT parameters saved by train_lora.py.

    The sidecar contains only the selected trainable vision parameters.
    Parameter names are matched against the PEFT-wrapped model to ensure
    that the exact trained weights are restored.
    """
    vision_path = checkpoint_path / "vision_trainable.pt"

    if not vision_path.exists():
        raise FileNotFoundError(
            f"Vision checkpoint not found: {vision_path}. "
            "The experiment config enables ViT fine-tuning, but this "
            "checkpoint does not contain vision_trainable.pt. "
            "Do not evaluate this checkpoint as if it were the trained model."
        )

    print(f"Loading fine-tuned ViT weights: {vision_path}")

    saved_state = torch.load(
        vision_path,
        map_location="cpu",
        weights_only=True,
    )

    current_parameters = dict(model.named_parameters())

    missing = sorted(set(saved_state) - set(current_parameters))
    if missing:
        raise RuntimeError(
            "Some ViT checkpoint parameters were not found in the loaded model. "
            f"Missing keys: {missing[:10]}"
        )

    shape_mismatches = []
    for name, saved_tensor in saved_state.items():
        current_tensor = current_parameters[name]
        if tuple(current_tensor.shape) != tuple(saved_tensor.shape):
            shape_mismatches.append(
                (name, tuple(saved_tensor.shape), tuple(current_tensor.shape))
            )

    if shape_mismatches:
        raise RuntimeError(
            "ViT checkpoint tensor shapes do not match the loaded model: "
            f"{shape_mismatches[:5]}"
        )

    with torch.no_grad():
        for name, saved_tensor in saved_state.items():
            parameter = current_parameters[name]
            parameter.copy_(
                saved_tensor.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )

    print(
        f"Restored {len(saved_state)} fine-tuned ViT parameter tensors "
        f"({sum(t.numel() for t in saved_state.values()):,} parameters)."
    )


def load_base_model(model_path):
    print("Loading processor...")

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    print("Loading base model...")

    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )

    return base_model, processor


def load_model(model_path, adapter_path, vision_enabled=False):
    base_model, processor = load_base_model(model_path)
    print("Loading LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
    )

    vision_path = adapter_path / "vision_trainable.pt"
    if vision_enabled:
        load_vision_weights(model, adapter_path)
    elif vision_path.exists():
        print(
            "WARNING: vision_trainable.pt exists although vision.enabled is false. "
            "Restoring the saved ViT weights because they are part of this checkpoint."
        )
        load_vision_weights(model, adapter_path)

    model.eval()

    return model, processor


def prepare_image(image_path, image_size):
    image = Image.open(image_path).convert("RGB")

    return image.resize(
        (image_size, image_size),
        Image.Resampling.BICUBIC,
    )


def generate_prediction(model, processor, image):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Layout Detection:"},
            ],
        },
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    inputs = inputs.to(model.device)

    text_config = model.config.get_text_config(decoder=True)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            use_cache=True,
            do_sample=False,
            repetition_penalty=1.0,
            no_repeat_ngram_size=100,
            max_length=text_config.max_position_embeddings,
        )

    generated_ids = output_ids[
        0,
        inputs.input_ids.shape[1]:
    ].tolist()

    skip_token_ids = {
        token_id
        for token_id in [
            getattr(model.generation_config, "bos_token_id", None),
            getattr(model.generation_config, "eos_token_id", None),
            getattr(model.generation_config, "pad_token_id", None),
        ]
        if isinstance(token_id, int)
    }

    generated_ids = [
        token_id
        for token_id in generated_ids
        if token_id not in skip_token_ids
    ]

    return processor.decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def parse_prediction(raw_text):
    predictions = []

    for match in LAYOUT_PATTERN.finditer(raw_text):
        x1, y1, x2, y2 = map(
            int,
            match.group(1, 2, 3, 4),
        )

        raw_category = match.group(5).lower()
        rotation = match.group(6)

        category = CATEGORY_MAPPING.get(
            raw_category,
            raw_category,
        )

        if category == "unknown":
            category = "image"

        if category == "inline_formula":
            continue

        if category not in CATEGORIES:
            continue

        if any(
            coord < 0 or coord > 1000
            for coord in (x1, y1, x2, y2)
        ):
            continue

        # Normalize coordinate order.
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        if x1 == x2 or y1 == y2:
            continue

        predictions.append({
            "bbox": [x1, y1, x2, y2],
            "category": category,
            "raw_category": raw_category,
            "rotation": rotation,
        })

    return predictions


def bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1)
        * max(0, iy2 - iy1)
    )

    area_a = (
        max(0, ax2 - ax1)
        * max(0, ay2 - ay1)
    )

    area_b = (
        max(0, bx2 - bx1)
        * max(0, by2 - by1)
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_objects(ground_truth, predictions, iou_threshold):
    """Greedy one-to-one matching within each category."""

    results = {}

    for category in CATEGORIES:

        gt = [
            obj
            for obj in ground_truth
            if obj["category"] == category
        ]

        pred = [
            obj
            for obj in predictions
            if obj["category"] == category
        ]

        candidates = []

        for gt_idx, gt_obj in enumerate(gt):
            for pred_idx, pred_obj in enumerate(pred):

                iou = bbox_iou(
                    gt_obj["bbox"],
                    pred_obj["bbox"],
                )

                if iou >= iou_threshold:
                    candidates.append(
                        (iou, gt_idx, pred_idx)
                    )

        candidates.sort(reverse=True)

        matched_gt = set()
        matched_pred = set()
        matched_ious = []

        for iou, gt_idx, pred_idx in candidates:

            if gt_idx in matched_gt or pred_idx in matched_pred:
                continue

            matched_gt.add(gt_idx)
            matched_pred.add(pred_idx)
            matched_ious.append(iou)

        results[category] = {
            "tp": len(matched_gt),
            "fp": len(pred) - len(matched_pred),
            "fn": len(gt) - len(matched_gt),
            "ious": matched_ious,
            "gt_count": len(gt),
            "pred_count": len(pred),
        }

    return results


def draw_bbox(draw, bbox, color, label, image_size):
    x1, y1, x2, y2 = [
        int(coord * image_size / 1000)
        for coord in bbox
    ]

    draw.rectangle(
        (x1, y1, x2, y2),
        outline=color,
        width=3,
    )

    draw.text(
        (x1, max(0, y1 - 16)),
        label,
        fill=color,
    )


def create_comparison(
    image,
    ground_truth,
    predictions,
    output_path,
    image_size,
):
    font = ImageFont.load_default()

    panels = []

    for objects, color in [
        (ground_truth, "lime"),
        (predictions, "red"),
    ]:
        panel = image.copy()
        draw = ImageDraw.Draw(panel)

        for obj in objects:
            draw_bbox(
                draw,
                obj["bbox"],
                color,
                obj["category"],
                image_size,
            )

        panels.append(panel)

    comparison = Image.new(
        "RGB",
        (image_size * 2, image_size + 40),
        "white",
    )

    comparison.paste(panels[0], (0, 40))
    comparison.paste(panels[1], (image_size, 40))

    draw = ImageDraw.Draw(comparison)

    draw.text(
        (10, 10),
        "Ground Truth",
        fill="black",
        font=font,
    )

    draw.text(
        (image_size + 10, 10),
        "Prediction",
        fill="black",
        font=font,
    )

    comparison.save(output_path)


def calculate_metrics(all_results):
    totals = defaultdict(
        lambda: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_count": 0,
            "pred_count": 0,
            "ious": [],
        }
    )

    for page_results in all_results:
        for category, values in page_results.items():

            for key in (
                "tp",
                "fp",
                "fn",
                "gt_count",
                "pred_count",
            ):
                totals[category][key] += values[key]

            totals[category]["ious"].extend(
                values["ious"]
            )

    metrics = {}

    overall_tp = 0
    overall_fp = 0
    overall_fn = 0

    for category in CATEGORIES:

        values = totals[category]

        tp = values["tp"]
        fp = values["fp"]
        fn = values["fn"]

        precision = (
            tp / (tp + fp)
            if tp + fp
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        mean_iou = (
            sum(values["ious"]) / len(values["ious"])
            if values["ious"]
            else 0.0
        )

        metrics[category] = {
            "gt_count": values["gt_count"],
            "pred_count": values["pred_count"],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Mean_IoU": mean_iou,
        }

        overall_tp += tp
        overall_fp += fp
        overall_fn += fn

    precision = (
        overall_tp / (overall_tp + overall_fp)
        if overall_tp + overall_fp
        else 0.0
    )

    recall = (
        overall_tp / (overall_tp + overall_fn)
        if overall_tp + overall_fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    metrics["micro_average"] = {
        "TP": overall_tp,
        "FP": overall_fp,
        "FN": overall_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }

    return metrics


def save_metrics(metrics, output_dir):
    metrics_json_path = output_dir / "metrics.json"

    with open(
        metrics_json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=2,
            ensure_ascii=False,
        )

    metrics_csv_path = output_dir / "metrics.csv"

    fieldnames = [
        "category",
        "gt_count",
        "pred_count",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "Mean_IoU",
    ]

    with open(
        metrics_csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for category, values in metrics.items():

            row = {
                "category": category,
                **values,
            }

            writer.writerow(row)


def print_metrics(metrics):
    print("\n=== EVALUATION RESULTS ===")

    print(
        f"{'Category':20s} {'GT':>6s} {'Pred':>6s} "
        f"{'P':>8s} {'R':>8s} {'F1':>8s} {'IoU':>8s}"
    )

    for category in CATEGORIES:

        m = metrics[category]

        print(
            f"{category:20s} "
            f"{m['gt_count']:6d} "
            f"{m['pred_count']:6d} "
            f"{m['Precision']:8.3f} "
            f"{m['Recall']:8.3f} "
            f"{m['F1']:8.3f} "
            f"{m['Mean_IoU']:8.3f}"
        )

    m = metrics["micro_average"]

    print("\n=== MICRO AVERAGE ===")
    print(f"Precision: {m['Precision']:.4f}")
    print(f"Recall:    {m['Recall']:.4f}")
    print(f"F1:        {m['F1']:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MinerU2.5-Pro LoRA layout detection"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML config",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best",
        help="best, final, or path to adapter",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of validation pages; 0 means all",
    )

    parser.add_argument("--test-data", type=Path, help="Test JSONL, with isolated output under test/")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)

    experiment_name = config["experiment"]["name"]

    model_path = Path(config["model"]["path"])
    data_path = args.test_data or Path(config["data"]["val"])

    image_size = config["evaluation"]["image_size"]
    iou_threshold = config["evaluation"]["iou_threshold"]

    configured_limit = config["evaluation"].get(
        "limit",
        0,
    )

    limit = (
        args.limit
        if args.limit is not None
        else configured_limit
    )

    if limit < 0:
        raise ValueError("--limit must be >= 0")

    experiment_dir = (
        Path(config["output"]["root"])
        / experiment_name
    )

    if args.checkpoint in ("best", "final"):

        adapter_path = experiment_dir / args.checkpoint

    else:

        adapter_path = Path(args.checkpoint)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter not found: {adapter_path}"
        )

    # Keep evaluation artifacts separate for each checkpoint.
    # This prevents evaluating "final" from overwriting the results of "best".
    checkpoint_name = (
        args.checkpoint
        if args.checkpoint in ("best", "final")
        else adapter_path.name
    )
    result_dir = experiment_dir
    if args.test_data:
        result_dir = experiment_dir.parent / "test" / experiment_name
    output_dir = result_dir / "evaluation" / checkpoint_name

    comparison_dir = output_dir / "comparison_images"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        config_path,
        output_dir / "config.yaml",
    )

    if args.test_data:
        config["data"]["test"] = str(data_path)
        config["evaluation"].update(split="test", limit=limit)
        (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    data_dir = data_path.parent

    records = load_records(data_path)

    records = select_diverse_records(
        records,
        limit,
    )

    print("=" * 70)
    print("MinerU2.5-Pro Layout Evaluation")
    print("=" * 70)

    print(f"Experiment: {experiment_name}")
    print(f"Model: {model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Checkpoint label: {checkpoint_name}")
    print(f"Selected {data_path}: {len(records)} pages")
    print(f"IoU threshold: {iou_threshold}")
    print(f"Output directory: {output_dir}")

    vision_enabled = bool(
        config.get("vision", {}).get("enabled", False)
    )

    print(f"Vision fine-tuning enabled: {vision_enabled}")

    model, processor = load_model(
        model_path,
        adapter_path,
        vision_enabled=vision_enabled,
    )

    all_results = []
    page_results = []
    all_predictions = []

    for record in tqdm(
        records,
        desc="Evaluating",
    ):

        image_path = data_dir / record["image"]

        image = prepare_image(
            image_path,
            image_size,
        )

        raw_text = generate_prediction(
            model,
            processor,
            image,
        )

        predictions = parse_prediction(raw_text)
        ground_truth = record["objects"]

        results = match_objects(
            ground_truth,
            predictions,
            iou_threshold,
        )

        all_results.append(results)

        page_id = Path(record["image"]).stem

        raw_path = output_dir / f"{page_id}.txt"

        raw_path.write_text(
            raw_text,
            encoding="utf-8",
        )

        comparison_path = (
            comparison_dir
            / f"{page_id}_comparison.png"
        )

        create_comparison(
            image,
            ground_truth,
            predictions,
            comparison_path,
            image_size,
        )

        page_results.append({
            "page": page_id,
            "gt_objects": len(ground_truth),
            "pred_objects": len(predictions),
            "raw_output": str(raw_path),
            "comparison": str(comparison_path),
            "metrics": results,
        })

        all_predictions.append({
            "page": page_id,
            "predictions": predictions,
        })

    metrics = calculate_metrics(all_results)

    save_metrics(
        metrics,
        output_dir,
    )

    with open(
        output_dir / "page_results.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            page_results,
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(
        output_dir / "predictions.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            all_predictions,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print_metrics(metrics)

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()