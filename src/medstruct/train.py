"""Unified LoRA & QLoRA supervised fine-tuning trainer with MLflow & VRAM telemetry."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medstruct.config import ExperimentConfig, load_config
from medstruct.dataset import load_jsonl


def resolve_torch_dtype(dtype_name: str):
    """Map config dtype string to torch.dtype, guarding bf16 on pre-Ampere GPUs."""
    import torch

    if dtype_name == "bf16":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major < 8:
                raise RuntimeError(
                    f"bf16 requires Ampere+ (SM >= 8.0), detected SM {major}.x. Use dtype: fp16."
                )
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    return torch.float32


def tokenize_sft_example(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Tokenize a chat example and mask non-assistant tokens with -100 in labels."""
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_enc = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


@dataclass
class SFTDataCollator:
    """Right-pads input_ids, attention_mask, and labels (-100) to batch max length."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids, batch_mask, batch_labels = [], [], []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def _collect_peak_vram_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    total_bytes = sum(
        torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
    )
    return round(total_bytes / (1024.0 * 1024.0), 2)


def _count_parameters(model: Any) -> tuple[int, int, float]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = round(100.0 * trainable / max(total, 1), 4)
    return trainable, total, pct


def run_training(cfg: ExperimentConfig) -> dict[str, Any]:
    """Execute LoRA or QLoRA training and log parameters/metrics to MLflow."""
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg.training.seed)
    torch_dtype = resolve_torch_dtype(cfg.dtype)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if cfg.quantization in ("nf4", "fp4"):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.quantization,
            bnb_4bit_use_double_quant=cfg.double_quant,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quant_config,
        torch_dtype=torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map=cfg.device_map,
        trust_remote_code=False,
    )
    model.config.use_cache = False

    if cfg.quantization in ("nf4", "fp4"):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.training.gradient_checkpointing
        )
    elif cfg.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    trainable_params, total_params, trainable_pct = _count_parameters(model)

    train_rows = load_jsonl(cfg.data.train_path)
    val_rows = load_jsonl(cfg.data.val_path)

    train_ds = Dataset.from_list(
        [tokenize_sft_example(r["messages"], tokenizer, cfg.data.max_seq_length) for r in train_rows]
    )
    val_ds = Dataset.from_list(
        [tokenize_sft_example(r["messages"], tokenizer, cfg.data.max_seq_length) for r in val_rows]
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = cfg.output_dir / "adapter"

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        optim=cfg.training.optim,
        fp16=(cfg.dtype == "fp16"),
        bf16=(cfg.dtype == "bf16"),
        logging_steps=cfg.training.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.training.eval_steps,
        save_strategy="steps",
        save_steps=cfg.training.save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=["mlflow"],
        remove_unused_columns=False,
        seed=cfg.training.seed,
    )

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    with mlflow.start_run(run_name=cfg.run_name) as active_run:
        mlflow.log_params(
            {
                "model_name": cfg.model_name,
                "quantization": cfg.quantization,
                "double_quant": cfg.double_quant,
                "dtype": cfg.dtype,
                "lora_r": cfg.lora.r,
                "lora_alpha": cfg.lora.alpha,
                "lora_dropout": cfg.lora.dropout,
                "learning_rate": cfg.training.learning_rate,
                "optim": cfg.training.optim,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": trainable_pct,
                "num_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            }
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=SFTDataCollator(pad_token_id=tokenizer.pad_token_id),
        )

        t0 = time.perf_counter()
        train_result = trainer.train()
        wall_time = round(time.perf_counter() - t0, 2)
        eval_metrics = trainer.evaluate()

        peak_vram_mb = _collect_peak_vram_mb()
        summary = {
            "run_name": cfg.run_name,
            "mlflow_run_id": active_run.info.run_id,
            "model_name": cfg.model_name,
            "quantization": cfg.quantization,
            "dtype": cfg.dtype,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": trainable_pct,
            "peak_vram_mb": peak_vram_mb,
            "wall_time_sec": wall_time,
            "train_loss": round(float(train_result.training_loss), 4),
            "eval_loss": round(float(eval_metrics["eval_loss"]), 4),
            "adapter_dir": str(adapter_dir),
        }

        mlflow.log_metrics(
            {
                "peak_vram_mb": peak_vram_mb,
                "wall_time_sec": wall_time,
                "final_train_loss": summary["train_loss"],
                "final_eval_loss": summary["eval_loss"],
            }
        )

        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        (cfg.output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(cfg.output_dir / "run_summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a LoRA or QLoRA adapter with MLflow logging.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
