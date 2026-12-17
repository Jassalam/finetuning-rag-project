"""Real local LoRA training on the supplied support examples."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from .config import LORA_ALPHA, LORA_DROPOUT, LORA_RANK, LORA_TARGET_MODULES, PROJECT_ROOT, Settings
from .data import files_sha256, load_training_files
from .prompts import build_messages

IGNORE_INDEX = -100
SUMMARY_FILE = "training_summary.json"


class SequenceTooLongError(ValueError):
    pass


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    """Chat-template the prompt, ending where the assistant's answer begins."""
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def encode_example(tokenizer, context: str, question: str, answer: str, max_length: int) -> dict:
    """Tokenize prompt + answer and mask the prompt out of the loss.

    Only answer tokens (plus the end-of-turn token) carry labels, so the
    adapter learns how to *reply*, not how to copy context.
    Overlength examples fail loudly instead of being truncated, because
    truncation would silently cut off the answer the loss is computed on.
    """
    prompt_ids = tokenizer(render_prompt(tokenizer, build_messages(context, question)), add_special_tokens=False)[
        "input_ids"
    ]
    answer_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    total = len(prompt_ids) + len(answer_ids)
    if total > max_length:
        raise SequenceTooLongError(f"example needs {total} tokens > MAX_SEQUENCE_LENGTH={max_length}")
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


def count_parameters(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def train_adapter(settings: Settings, log=print) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(settings.random_seed)
    torch.manual_seed(settings.random_seed)
    device = pick_device()
    started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.base_model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.base_model_revision, dtype=torch.float32
    )
    lora = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGET_MODULES),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora).to(device)
    trainable, total = count_parameters(model)
    log(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%) on {device}")

    examples = load_training_files(settings.training_files)
    encoded = [
        encode_example(tokenizer, ex.context, ex.question, ex.answer, settings.max_sequence_length)
        for ex in examples
    ]

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=settings.learning_rate, weight_decay=0.01
    )
    order_rng = random.Random(settings.random_seed)
    epoch_losses: list[float] = []
    model.train()
    for epoch in range(1, settings.train_epochs + 1):
        order = list(range(len(encoded)))
        order_rng.shuffle(order)
        running = 0.0
        for idx in order:  # batch size 1: no padding needed
            batch = encoded[idx]
            input_ids = torch.tensor([batch["input_ids"]], device=device)
            labels = torch.tensor([batch["labels"]], device=device)
            loss = model(input_ids=input_ids, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running += loss.item()
        epoch_losses.append(running / len(encoded))
        log(f"epoch {epoch}/{settings.train_epochs}  mean loss {epoch_losses[-1]:.4f}")

    out: Path = settings.adapter_path
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # saves only adapter weights + adapter_config.json

    summary = {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "training_files": [p.name for p in settings.training_files],
        "training_sha256": files_sha256(settings.training_files),
        "num_abstention_examples": sum("approved material is insufficient" in e.answer.lower() for e in examples),
        "num_examples": len(examples),
        "prompt_format": "tokenizer chat template: system + user('Context:\\n[source-id] text\\n\\nQuestion: ...'), "
        "assistant answer; loss on answer tokens only",
        "lora": {
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": list(LORA_TARGET_MODULES),
        },
        "max_sequence_length": settings.max_sequence_length,
        "longest_example_tokens": max(len(e["input_ids"]) for e in encoded),
        "epochs": settings.train_epochs,
        "learning_rate": settings.learning_rate,
        "optimizer": "AdamW(weight_decay=0.01), batch size 1",
        "random_seed": settings.random_seed,
        "device": device,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "epoch_mean_loss": [round(x, 4) for x in epoch_losses],
        "duration_seconds": round(time.perf_counter() - started, 1),
        "adapter_path": str(out.relative_to(PROJECT_ROOT)) if out.is_relative_to(PROJECT_ROOT) else str(out),
    }
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"adapter saved to {out}")
    return summary


def load_training_summary(settings: Settings) -> dict:
    """Read the adapter's provenance and refuse a stale or mismatched adapter."""
    path = settings.adapter_path / SUMMARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"no adapter at {settings.adapter_path}; run `python -m src train` first")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["base_model"] != settings.base_model or summary["base_model_revision"] != settings.base_model_revision:
        raise ValueError("adapter was trained on a different base model/revision; retrain it")
    if summary["training_sha256"] != files_sha256(settings.training_files):
        raise ValueError("training data changed since the adapter was trained; retrain it")
    return summary
