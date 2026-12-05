import json
import torch
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

MODEL_PATH = "models/MinerU2.5-Pro-2605-1.2B"
DATA_PATH = Path("data/mineru_layout/train/annotations.jsonl")
OUTPUT_DIR = "outputs/smoke_lora"

assert torch.cuda.is_available()
device = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES=1

print("Loading sample...")
record = json.loads(DATA_PATH.open().readline())
image = Image.open(DATA_PATH.parent / record["image"]).convert("RGB")

user_message = {
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": record["prompt"]},
    ],
}

messages = [
    user_message,
    {"role": "assistant", "content": record["target"]},
]

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
)

print("Tokenizing...")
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
), "Prompt prefix mismatch!"

labels = input_ids.clone()
labels[:, :prompt_len] = -100

assert (labels != -100).sum().item() > 0

print("Input tokens:", input_ids.shape[1])
print("Masked prompt tokens:", prompt_len)
print("Target tokens:", (labels != -100).sum().item())

print("\nLoading model on GPU...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    trust_remote_code=True,
)

model.config.use_cache = False

# LoRA only on language-model projections
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Gradient checkpointing to reduce activation memory
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
model.enable_input_require_grads()

model.train()

# Move processor outputs to GPU
inputs = {
    key: value.to(device) if isinstance(value, torch.Tensor) else value
    for key, value in full.items()
    if key != "assistant_masks"
}

inputs["labels"] = labels.to(device)

# Verify LoRA parameters are trainable
trainable = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

assert trainable, "No trainable parameters found!"

optimizer = torch.optim.AdamW(
    [param for _, param in trainable],
    lr=1e-4,
)

print("\n===== FORWARD =====")
optimizer.zero_grad(set_to_none=True)

with torch.autocast("cuda", dtype=torch.bfloat16):
    outputs = model(**inputs)

loss = outputs.loss
print("Loss:", loss.item())

assert torch.isfinite(loss), "Loss is not finite!"

print("\n===== BACKWARD =====")
loss.backward()

grad_sum = 0.0
grad_count = 0

for name, param in trainable:
    if param.grad is not None:
        grad_sum += param.grad.detach().float().abs().sum().item()
        grad_count += 1

print("Parameters with gradients:", grad_count)
print("Total absolute gradient:", grad_sum)

assert grad_count > 0, "No LoRA gradients!"
assert grad_sum > 0, "LoRA gradients are zero!"

print("\n===== OPTIMIZER STEP =====")
before = {
    name: param.detach().clone()
    for name, param in trainable
}

optimizer.step()

changed = sum(
    not torch.equal(before[name], param.detach())
    for name, param in trainable
)

print("Updated LoRA tensors:", changed)
assert changed > 0, "No LoRA parameters changed!"

print("\n===== SAVE ADAPTER =====")
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print("Adapter saved to:", OUTPUT_DIR)
print("\nSMOKE TEST PASSED")

