.PHONY: test prepare train-lora-3b train-qlora-3b train-qlora-7b train-lora-7b eval-base-3b eval-qlora-3b eval-lora-3b serve-vllm serve-hf bench-vllm mlflow-ui

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# PCI_BUS_ID ensures GPU indices match nvidia-smi (0=P400 2GB display, 1&2=P5000 16GB)
GPU_ENV = CUDA_DEVICE_ORDER=PCI_BUS_ID
SINGLE_GPU ?= 1
MULTI_GPU ?= 1,2

test:
	PYTHONPATH=src $(PYTHON) -m pytest

prepare:
	PYTHONPATH=src $(PYTHON) -m medstruct.dataset --output-dir data/processed --num-synthetic 600 --seed 42

train-lora-3b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.train --config configs/lora_fp16_3b.yaml

train-qlora-3b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.train --config configs/qlora_nf4_3b.yaml

train-qlora-7b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.train --config configs/qlora_nf4_7b.yaml

train-lora-7b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(MULTI_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.train --config configs/lora_fp16_7b_2gpu.yaml

eval-base-3b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/qlora_nf4_3b.yaml --skip-adapter --output results/base_3b.json

eval-base-3b-2shot:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/lora_fp16_3b.yaml --skip-adapter --num-shots 2 --output results/base_3b_2shot.json

eval-base-3b-ood:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/lora_fp16_3b.yaml --skip-adapter --num-shots 2 --test-path data/processed/test_ood.jsonl --output results/base_3b_2shot_ood.json

eval-lora-3b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/lora_fp16_3b.yaml --adapter-dir runs/lora_fp16_3b/adapter --output results/lora_3b.json

eval-lora-3b-ood:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/lora_fp16_3b.yaml --adapter-dir runs/lora_fp16_3b/adapter --test-path data/processed/test_ood.jsonl --output results/lora_3b_ood.json

eval-qlora-3b:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/qlora_nf4_3b.yaml --adapter-dir runs/qlora_nf4_3b/adapter --output results/qlora_3b.json

eval-qlora-3b-ood:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.evaluate --config configs/qlora_nf4_3b.yaml --adapter-dir runs/qlora_nf4_3b/adapter --test-path data/processed/test_ood.jsonl --output results/qlora_3b_ood.json

serve-vllm:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(MULTI_GPU) bash src/medstruct/serve_vllm.sh

serve-hf:
	$(GPU_ENV) CUDA_VISIBLE_DEVICES=$(SINGLE_GPU) PYTHONPATH=src $(PYTHON) -m medstruct.serve_hf --base-model Qwen/Qwen2.5-3B-Instruct --lora-dir runs/lora_fp16_3b/adapter --qlora-dir runs/qlora_nf4_3b/adapter

bench-vllm:
	PYTHONPATH=src $(PYTHON) -m medstruct.benchmark_vllm --base-url http://localhost:8000/v1 --model extraction-qlora --concurrency 8 --num-requests 40

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
