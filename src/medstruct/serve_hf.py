"""OpenAI-compatible FastAPI multi-LoRA fallback server for Pascal (SM 6.1) GPUs."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = Field(default=384, ge=1, le=2048)


def create_app(
    base_model_name: str,
    adapter_paths: dict[str, Path],
    quantize_4bit: bool = False,
) -> FastAPI:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if quantize_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=False,
    )

    loaded_adapters: set[str] = set()
    model: Any = base
    for name, path in adapter_paths.items():
        if path.exists():
            if not loaded_adapters:
                model = PeftModel.from_pretrained(base, str(path), adapter_name=name)
            else:
                model.load_adapter(str(path), adapter_name=name)
            loaded_adapters.add(name)

    model.eval()
    gen_lock = asyncio.Lock()
    app = FastAPI(title="MedStruct Multi-LoRA Inference Server")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "base_model": base_model_name, "adapters": sorted(loaded_adapters)}

    def _generate_sync(
        req_model: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        if req_model == "base" and isinstance(model, PeftModel):
            ctx = model.disable_adapter()
        elif req_model in loaded_adapters and isinstance(model, PeftModel):
            model.set_adapter(req_model)
            ctx = None
        elif req_model == base_model_name and not isinstance(model, PeftModel):
            ctx = None
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model/adapter '{req_model}'. Loaded: {sorted(loaded_adapters)}",
            )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            if ctx is not None:
                with ctx:
                    out = model.generate(**inputs, **gen_kwargs)
            else:
                out = model.generate(**inputs, **gen_kwargs)

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_ids = out[0, prompt_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return text, prompt_len, int(len(gen_ids))

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        async with gen_lock:
            text, prompt_len, comp_len = await asyncio.to_thread(
                _generate_sync, req.model, prompt, req.max_tokens, req.temperature
            )

        return {
            "id": f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_len,
                "total_tokens": prompt_len + comp_len,
            },
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve base + LoRA/QLoRA adapters via OpenAI-compatible API.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora-dir", type=Path, default=Path("runs/lora_fp16_3b/adapter"))
    parser.add_argument("--qlora-dir", type=Path, default=Path("runs/qlora_nf4_3b/adapter"))
    parser.add_argument("--quantize-4bit", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(
        base_model_name=args.base_model,
        adapter_paths={
            "extraction-lora": args.lora_dir,
            "extraction-qlora": args.qlora_dir,
        },
        quantize_4bit=args.quantize_4bit,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
