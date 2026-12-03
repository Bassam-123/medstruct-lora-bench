"""Unit tests for YAML configs, dataset generation, and SFT label masking."""

from __future__ import annotations

from pathlib import Path

import pytest

from medstruct.config import ExperimentConfig, load_config
from medstruct.dataset import build_synthetic_splits, load_jsonl
from medstruct.schema import ClinicalExtraction, build_messages
from medstruct.train import tokenize_sft_example

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "config_name",
    [
        "lora_fp16_3b.yaml",
        "qlora_nf4_3b.yaml",
        "qlora_nf4_7b.yaml",
        "lora_fp16_7b_2gpu.yaml",
    ],
)
def test_all_configs_load_and_stay_turing_pascal_safe(config_name: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / config_name)
    assert cfg.dtype == "fp16"
    assert cfg.attn_implementation == "sdpa"
    assert cfg.lora.r == 16
    assert cfg.lora.alpha == 32


def test_rejects_8bit_optimizer_without_quantization() -> None:
    with pytest.raises(ValueError, match="8-bit optimizer"):
        ExperimentConfig(
            run_name="invalid",
            model_name="Qwen/Qwen2.5-3B-Instruct",
            output_dir=Path("runs/invalid"),
            quantization="none",
            training={"optim": "paged_adamw_8bit"},
        )


def test_build_synthetic_splits_produces_valid_targets(tmp_path: Path) -> None:
    counts = build_synthetic_splits(tmp_path, num_total=40, num_ood=10, seed=123)
    assert counts == {"train": 30, "val": 5, "test": 5, "test_ood": 10}

    seen_ids = set()
    for split in ("train", "val", "test", "test_ood"):
        rows = load_jsonl(tmp_path / f"{split}.jsonl")
        assert len(rows) == counts[split]
        for row in rows:
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            ClinicalExtraction.model_validate(row["target"])
            assert len(row["messages"]) == 3
            assert row["messages"][2]["role"] == "assistant"


def test_build_messages_with_few_shot_examples() -> None:
    msgs = build_messages(
        "Current note.",
        few_shot_examples=[("Shot note 1.", '{"ok": 1}'), ("Shot note 2.", '{"ok": 2}')],
    )
    assert len(msgs) == 6
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Current note." in msgs[-1]["content"]


class _DummyTokenizer:
    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "|".join(parts)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        tokens = [ord(ch) for ch in text]
        if truncation and max_length is not None:
            tokens = tokens[:max_length]
        return {"input_ids": tokens, "attention_mask": [1] * len(tokens)}


def test_tokenize_sft_example_masks_prompt_tokens() -> None:
    tok = _DummyTokenizer()
    msgs = build_messages("Patient has mild cough.", target_json='{"ok": true}')
    encoded = tokenize_sft_example(msgs, tok, max_seq_length=2048)

    assert len(encoded["input_ids"]) == len(encoded["labels"])
    assert encoded["labels"][0] == -100
    assert any(lbl != -100 for lbl in encoded["labels"])
    unmasked = [lbl for lbl in encoded["labels"] if lbl != -100]
    decoded_tail = "".join(chr(c) for c in unmasked)
    assert '{"ok": true}' in decoded_tail
