# MedStruct: Controlled LoRA vs. QLoRA & Multi-LoRA Serving Benchmark

[![CI](https://github.com/Bassam-123/medstruct-lora-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Bassam-123/medstruct-lora-bench/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Pydantic v2](https://img.shields.io/badge/schema-Pydantic%20v2-e92063.svg)](https://docs.pydantic.dev/)

Production-oriented fine-tuning, evaluation, and multi-LoRA serving benchmark for **structured clinical extraction** (`raw clinical/radiology note -> strict Pydantic JSON`), built to run a **controlled ablation** of **fp16 LoRA** vs. **4-bit NF4 QLoRA** under identical hyperparameters and serve multiple adapters behind an OpenAI-compatible API.

> **Key Takeaway (`Qwen2.5-3B-Instruct`, `r=16`, single 16 GB `Quadro P5000`):**
> **4-bit NF4 QLoRA** reduces peak training VRAM by **38.9%** (`5,550.67 MB` vs. `9,081.21 MB`) at only **+7.9%** training time (`1751.93s` vs. `1623.65s`), while outperforming both **fp16 LoRA** (`0.9910` vs. `0.9437` strict F1) and **2-shot Base** (`0.8224` strict F1, `2.3x` slower inference, `5.33%` unsupported hallucinations) with **100.0% schema compliance** and **0.00% unsupported hallucinations** across both held-out and out-of-distribution (`test_ood`) splits.

---

## Architecture

```mermaid
flowchart LR
    A["Disjoint Clinical Note Generator\n(train / val / test / test_ood)"] --> B["SFT Chat Tokenization\n(Prompt Masked with -100)"]
    B --> C["fp16 LoRA\n(adamw_torch)"]
    B --> D["4-bit NF4 QLoRA\n(Double Quant + paged_adamw_8bit)"]
    C --> E["MLflow Telemetry\n(Loss, VRAM, Wall Time)"]
    D --> E
    C --> F["Multi-LoRA Serving\n(vLLM / FastAPI PEFT)"]
    D --> F
    F --> G["Concurrency Benchmark\n(tok/s, P50/P95 Latency)"]
    C --> H["Evaluation Harness\n(Pydantic, Strict/Canonical F1,\nUnsupported Hallucinations)"]
    D --> H
```

---

## Engineering Highlights

- **Disjoint Generalization Splits (`medstruct.dataset`):** Generates reproducible splits (`450 train / 75 val / 75 test / 40 test_ood` at `--num-synthetic 600 --seed 42`) where `val` and `test` use **unseen phrasing templates** and `test_ood` uses **bulleted/shorthand clinical syntax** to test generalization rather than template memorization.
- **Assistant-Only SFT Loss Masking (`medstruct.train`):** Masks all system and user prompt tokens with `-100` so cross-entropy loss optimizes strictly over target JSON assistant tokens (verified by unit tests).
- **Grounded Error Decomposition (`medstruct.evaluate`):** Separates **JSON parse rate**, **Pydantic schema compliance**, **Strict Finding F1**, **Canonical Finding F1** (normalizing severity prefixes), and **Unsupported Hallucination Sample Rate** (flagging predictions present in neither gold labels nor the source note).
- **Typed Configs & Hardware Guardrails (`medstruct.config`, `medstruct.train`):** Pydantic-validated YAML configs reject invalid `quantization: none` + `8bit` optimizer combinations at load time, enforce pre-Ampere `bf16` compute-capability checks (`SM >= 8.0`), and pin `CUDA_DEVICE_ORDER=PCI_BUS_ID` to keep GPU indices aligned with `nvidia-smi`.
- **Multi-LoRA OpenAI-Compatible Serving (`medstruct.serve_vllm.sh`, `medstruct.serve_hf`, `medstruct.benchmark_vllm`):** Supports **vLLM** (`--enable-lora`) on Volta/Turing+ GPUs (`SM >= 7.0`) and includes a **FastAPI + PEFT** hot-swapping multi-adapter server for Pascal (`SM 6.1`) hardware, paired with an `asyncio` concurrency benchmarker.

---

## Measured Results (`Qwen2.5-3B-Instruct`, 1x `Quadro P5000`, `r=16`)

All metrics below are persisted in [`results/`](results/) for reproducibility.

### 1. Held-Out Test Split (`75` Notes, Disjoint Phrasing Templates)

| Variant | Peak Train VRAM | Train Time | Schema Pass | Strict F1 | Canonical F1 | Unsupported Hallucination | Follow-up Acc | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (0-Shot, `fp16`)** | — | — | `94.67%` | `0.2151` | `0.6613` | `4.00%` | `80.00%` | `8.24s` |
| **Base (2-Shot, `fp16`)** | — | — | `93.33%` | `0.8224` | `0.8224` | `5.33%` | `76.00%` | `21.09s` |
| **LoRA (`fp16`, 0-Shot)** | `9081.21 MB` | `1623.65s` | `98.67%` | `0.9437` | `0.9437` | **`0.00%`** | `98.67%` | `8.87s` |
| **QLoRA (`4-bit NF4`, 0-Shot)** | **`5550.67 MB`** (`-38.9%`) | `1751.93s` (`+7.9%`) | **`100.0%`** | **`0.9910`** | **`0.9910`** | **`0.00%`** | **`100.0%`** | `9.28s` |

### 2. Out-of-Distribution Stress Test (`40` Unseen Bullet & Shorthand Notes, `test_ood.jsonl`)

| Variant | Schema Pass | Strict / Canonical F1 | Unsupported Hallucination | Follow-up Acc | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (2-Shot, `fp16`)** | `95.00%` | `0.8053` | `7.50%` | `92.50%` | `19.73s` |
| **LoRA (`fp16`, 0-Shot)** | **`100.0%`** | `0.9516` | **`0.00%`** | **`100.0%`** | `8.51s` |
| **QLoRA (`4-bit NF4`, 0-Shot)** | **`100.0%`** | **`0.9799`** | **`0.00%`** | **`100.0%`** | `8.93s` |

### 3. Multi-LoRA Serving Benchmark (`concurrency=4`, `8` Requests, `1x Quadro P5000`, `fp16` Base)

| Adapter | Throughput | Mean Latency | P95 Latency | Schema Compliance |
| :--- | :---: | :---: | :---: | :---: |
| `extraction-qlora` | `11.69 tok/s` | `34.47s` | `46.49s` | **`100.0%`** |
| `extraction-lora` | `11.98 tok/s` | `36.33s` | `51.79s` | `87.50%` |

---

## Repository Layout

```text
├── .github/workflows/ci.yml   # Python 3.10 & 3.12 unit tests + dataset smoke test
├── configs/                   # Typed YAML configs (3B single-GPU & 7B 1-GPU/2-GPU)
├── results/                   # Persisted JSON summaries for train, eval, OOD, and serving
├── src/medstruct/
│   ├── schema.py              # Strict Pydantic schema, chat prompt builder, JSON extractor
│   ├── dataset.py             # Deterministic synthetic split & OOD stress-test generator
│   ├── config.py              # YAML loader + quantization/optimizer cross-validation
│   ├── train.py               # Unified LoRA/QLoRA SFT trainer with MLflow & VRAM telemetry
│   ├── evaluate.py            # Local & OpenAI-API eval harness (F1, severity, hallucination)
│   ├── serve_vllm.sh          # Multi-LoRA vLLM launcher (SM >= 7.0)
│   ├── serve_hf.py            # OpenAI-compatible FastAPI + PEFT fallback (SM 6.1 Pascal)
│   └── benchmark_vllm.py      # Async concurrent throughput, P50/P95 latency & schema check
├── tests/                     # Unit tests (no GPU required)
├── Dockerfile                 # Reproducible CUDA 12.1 container
└── Makefile                   # End-to-end prepare, train, eval, serve, and bench targets
```

---

## Quickstart

### Lightweight CPU Setup (Tests & Dataset Pipeline)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps

make prepare
make test
```

### Full GPU Training & Serving Setup

```bash
# 1. Install CUDA 12.1 PyTorch + training/serving stack
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu121 "torch==2.5.1"
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Generate dataset splits and run unit tests
make prepare
make test

# 3. Controlled LoRA vs QLoRA ablation (Qwen2.5-3B on 1x 16GB GPU)
make train-lora-3b
make train-qlora-3b

# 4. Scale to 7B QLoRA (1x 16GB GPU) or 7B fp16 LoRA (2x 16GB GPUs)
make train-qlora-7b
make train-lora-7b

# 5. Evaluate Base vs LoRA vs QLoRA on held-out & OOD splits
make eval-base-3b
make eval-lora-3b && make eval-lora-3b-ood
make eval-qlora-3b && make eval-qlora-3b-ood

# 6. Inspect MLflow experiments & serve multi-LoRA adapters
make mlflow-ui
make serve-hf   # or: make serve-vllm (on SM 7.0+ GPUs)
make bench-vllm
```

---

## Hardware & Environment Notes (`2x NVIDIA Quadro P5000`)

- **GPU topology:** PCI 0 (`Quadro P400`, 2 GB display) excluded; PCI 1 & PCI 2 (`2x Quadro P5000`, 16 GB each, Pascal `SM 6.1`, driver `535.309.01` / CUDA 12.2 max).
- **Device ordering:** `Makefile` and `serve_vllm.sh` set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so PyTorch device indices match `nvidia-smi`.
- **Precision & attention:** Configs default to `dtype: fp16` and `attn_implementation: sdpa` (`bf16` and FlashAttention-2 require Ampere `SM >= 8.0`).
- **Serving backend:** Use `make serve-vllm` on Volta/Turing+ GPUs (`SM >= 7.0`), or `make serve-hf` on Pascal `Quadro P5000` (`SM 6.1`).
