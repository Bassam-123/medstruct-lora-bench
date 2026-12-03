"""Typed YAML configuration loader for LoRA and QLoRA experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class LoRAConfig(BaseModel):
    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class DataConfig(BaseModel):
    train_path: Path = Path("data/processed/train.jsonl")
    val_path: Path = Path("data/processed/val.jsonl")
    test_path: Path = Path("data/processed/test.jsonl")
    max_seq_length: int = Field(default=1024, ge=128)


class TrainingConfig(BaseModel):
    seed: int = 42
    num_train_epochs: int = Field(default=3, ge=1)
    per_device_train_batch_size: int = Field(default=2, ge=1)
    per_device_eval_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0)
    optim: str = "adamw_torch"
    gradient_checkpointing: bool = True
    logging_steps: int = Field(default=10, ge=1)
    eval_steps: int = Field(default=25, ge=1)
    save_steps: int = Field(default=25, ge=1)


class ExperimentConfig(BaseModel):
    experiment_name: str = "medstruct-lora-vs-qlora"
    run_name: str
    model_name: str
    output_dir: Path
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    quantization: Literal["none", "nf4", "fp4"] = "none"
    double_quant: bool = True
    dtype: Literal["fp16", "bf16", "fp32"] = "fp16"
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    device_map: str = "auto"

    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @model_validator(mode="after")
    def validate_quant_and_optim(self) -> "ExperimentConfig":
        if self.quantization == "none" and "8bit" in self.training.optim:
            raise ValueError(
                "8-bit optimizer configured without quantization; use adamw_torch for standard LoRA."
            )
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(raw)
