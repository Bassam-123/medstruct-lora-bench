"""Quantitative evaluation harness for structured clinical extraction."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from medstruct.config import load_config
from medstruct.dataset import load_jsonl
from medstruct.schema import ClinicalExtraction, build_messages, parse_extraction

_SEVERITY_PREFIX_RE = re.compile(r"^(?:mild|moderate|severe)\s+", re.IGNORECASE)


def _norm_key(finding: str, site: str, negated: bool) -> tuple[str, str, bool]:
    return (finding.strip().lower(), site.strip().lower(), bool(negated))


def _canonical_finding(finding: str) -> str:
    cleaned = " ".join(finding.strip().lower().split())
    return _SEVERITY_PREFIX_RE.sub("", cleaned).strip()


def _canon_key(finding: str, site: str, negated: bool) -> tuple[str, str, bool]:
    return (_canonical_finding(finding), " ".join(site.strip().lower().split()), bool(negated))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def score_predictions(
    gold_targets: list[ClinicalExtraction],
    raw_outputs: list[str],
    latencies_sec: list[float] | None = None,
    source_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute schema compliance, strict & canonical F1, and grounded hallucination rates."""
    if len(gold_targets) != len(raw_outputs):
        raise ValueError("gold_targets and raw_outputs must have the same length")
    if source_notes is not None and len(source_notes) != len(gold_targets):
        raise ValueError("source_notes and gold_targets must have the same length")

    n = len(gold_targets)
    if n == 0:
        raise ValueError("Cannot score an empty evaluation set")

    json_valid = 0
    schema_valid = 0
    tp = fp = fn = 0
    c_tp = c_fp = c_fn = 0
    sev_correct = sev_total = 0
    follow_up_correct = 0
    samples_with_strict_fp = 0
    samples_with_unsupported_hallucination = 0

    for idx, (gold, raw) in enumerate(zip(gold_targets, raw_outputs)):
        parsed, err = parse_extraction(raw)
        if err != "json_error":
            json_valid += 1
        if parsed is None:
            fn += len(gold.findings)
            c_fn += len(gold.findings)
            continue

        schema_valid += 1
        if parsed.follow_up_recommended == gold.follow_up_recommended:
            follow_up_correct += 1

        gold_map = {_norm_key(f.finding, f.anatomical_site, f.negated): f.severity for f in gold.findings}
        pred_map = {_norm_key(f.finding, f.anatomical_site, f.negated): f.severity for f in parsed.findings}
        gold_keys, pred_keys = set(gold_map), set(pred_map)
        matched = gold_keys & pred_keys

        tp += len(matched)
        fp += len(pred_keys - gold_keys)
        fn += len(gold_keys - pred_keys)
        if pred_keys - gold_keys:
            samples_with_strict_fp += 1

        c_gold_keys = {_canon_key(f.finding, f.anatomical_site, f.negated) for f in gold.findings}
        c_pred_keys = {_canon_key(f.finding, f.anatomical_site, f.negated) for f in parsed.findings}
        c_matched = c_gold_keys & c_pred_keys
        c_tp += len(c_matched)
        c_fp += len(c_pred_keys - c_gold_keys)
        c_fn += len(c_gold_keys - c_pred_keys)

        # Unsupported hallucination: predicted canonical finding neither in gold nor mentioned in note
        gold_finding_names = {_canonical_finding(f.finding) for f in gold.findings}
        note_lower = source_notes[idx].lower() if source_notes is not None else ""
        has_unsupported = False
        for f in parsed.findings:
            cf = _canonical_finding(f.finding)
            if cf not in gold_finding_names and (source_notes is None or cf not in note_lower):
                has_unsupported = True
                break
        if has_unsupported:
            samples_with_unsupported_hallucination += 1

        for key in matched:
            sev_total += 1
            if pred_map[key] == gold_map[key]:
                sev_correct += 1

    precision, recall, f1 = _prf(tp, fp, fn)
    c_precision, c_recall, c_f1 = _prf(c_tp, c_fp, c_fn)

    metrics: dict[str, Any] = {
        "num_examples": n,
        "json_parse_rate": round(json_valid / n, 4),
        "schema_compliance_rate": round(schema_valid / n, 4),
        "finding_precision": precision,
        "finding_recall": recall,
        "finding_f1": f1,
        "canonical_finding_precision": c_precision,
        "canonical_finding_recall": c_recall,
        "canonical_finding_f1": c_f1,
        "severity_accuracy_on_matched": round(sev_correct / sev_total, 4) if sev_total else 0.0,
        "follow_up_accuracy": round(follow_up_correct / n, 4),
        "hallucination_sample_rate": round(samples_with_strict_fp / n, 4),
        "unsupported_hallucination_sample_rate": round(samples_with_unsupported_hallucination / n, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    if latencies_sec:
        sorted_lat = sorted(latencies_sec)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        metrics["mean_latency_sec"] = round(sum(sorted_lat) / len(sorted_lat), 4)
        metrics["p95_latency_sec"] = round(sorted_lat[p95_idx], 4)

    return metrics


def select_few_shot_examples(train_path: Path, num_shots: int) -> list[tuple[str, str]]:
    """Select deterministic positive+negated training examples for few-shot prompting."""
    if num_shots <= 0:
        return []
    train_rows = load_jsonl(train_path)
    selected: list[tuple[str, str]] = []
    # Prefer examples with >= 1 positive finding first so model sees severity + negation usage
    for row in train_rows:
        if any(not f["negated"] for f in row["target"]["findings"]):
            selected.append((row["note"], json.dumps(row["target"])))
            if len(selected) == num_shots:
                return selected
    for row in train_rows:
        pair = (row["note"], json.dumps(row["target"]))
        if pair not in selected:
            selected.append(pair)
            if len(selected) == num_shots:
                break
    return selected


def _generate_local(
    cfg_path: Path,
    adapter_dir: Path | None,
    rows: list[dict],
    max_new_tokens: int,
    batch_size: int = 8,
    few_shot_examples: list[tuple[str, str]] | None = None,
) -> tuple[list[str], list[float]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from medstruct.train import resolve_torch_dtype

    cfg = load_config(cfg_path)
    torch_dtype = resolve_torch_dtype(cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    outputs: list[str] = []
    latencies: list[float] = []
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(row["note"], few_shot_examples=few_shot_examples),
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        batch_dt = time.perf_counter() - t0
        per_item_dt = batch_dt / len(batch_prompts)

        for i in range(len(batch_prompts)):
            latencies.append(per_item_dt)
            new_tokens = gen[i, prompt_len:]
            outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))

    return outputs, latencies


def _generate_via_api(
    api_base: str,
    model_name: str,
    rows: list[dict],
    max_new_tokens: int,
    few_shot_examples: list[tuple[str, str]] | None = None,
) -> tuple[list[str], list[float]]:
    import httpx

    outputs: list[str] = []
    latencies: list[float] = []
    url = f"{api_base.rstrip('/')}/chat/completions"

    with httpx.Client(timeout=180.0) as client:
        for row in rows:
            msgs = build_messages(row["note"], few_shot_examples=few_shot_examples)
            t0 = time.perf_counter()
            resp = client.post(
                url,
                json={
                    "model": model_name,
                    "messages": msgs,
                    "temperature": 0.0,
                    "max_tokens": max_new_tokens,
                },
            )
            resp.raise_for_status()
            latencies.append(time.perf_counter() - t0)
            outputs.append(resp.json()["choices"][0]["message"]["content"])

    return outputs, latencies


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base, LoRA, QLoRA, or vLLM endpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--skip-adapter", action="store_true")
    parser.add_argument("--num-shots", type=int, default=0)
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--api-model", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_path = args.test_path or cfg.data.test_path
    rows = load_jsonl(eval_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    gold = [ClinicalExtraction.model_validate(r["target"]) for r in rows]
    notes = [r["note"] for r in rows]
    shots = select_few_shot_examples(cfg.data.train_path, args.num_shots)

    if args.api_base:
        model_id = args.api_model or cfg.model_name
        raw_outputs, latencies = _generate_via_api(
            args.api_base, model_id, rows, args.max_new_tokens, few_shot_examples=shots
        )
    else:
        adapter = None if args.skip_adapter else args.adapter_dir
        raw_outputs, latencies = _generate_local(
            args.config,
            adapter,
            rows,
            args.max_new_tokens,
            batch_size=args.batch_size,
            few_shot_examples=shots,
        )

    metrics = score_predictions(gold, raw_outputs, latencies, source_notes=notes)
    metrics["num_shots"] = args.num_shots
    metrics["eval_path"] = str(eval_path)
    print(json.dumps(metrics, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("w", encoding="utf-8") as fh:
            for row, raw in zip(rows, raw_outputs):
                parsed, err = parse_extraction(raw)
                fh.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "note": row["note"],
                            "gold": row["target"],
                            "raw_output": raw,
                            "parsed": parsed.model_dump() if parsed else None,
                            "error": err,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
