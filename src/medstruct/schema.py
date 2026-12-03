"""Target JSON schema, prompt builder, and deterministic JSON parser."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

SYSTEM_PROMPT = (
    "You are a clinical NLP extraction engine. Extract structured findings from the "
    "radiology/clinical note strictly as a valid JSON object matching this schema:\n"
    '{"findings": [{"finding": str, "anatomical_site": str, '
    '"severity": "mild"|"moderate"|"severe"|"unspecified", "negated": bool}], '
    '"impression": str, "follow_up_recommended": bool}\n'
    "Rules:\n"
    "1. Include both positive and explicitly negated findings (set negated=true).\n"
    "2. Do not infer conditions not mentioned in the note.\n"
    "3. Return JSON only, with no surrounding prose."
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class ClinicalFinding(BaseModel):
    finding: str = Field(min_length=1)
    anatomical_site: str = Field(min_length=1)
    severity: Literal["mild", "moderate", "severe", "unspecified"] = "unspecified"
    negated: bool = False


class ClinicalExtraction(BaseModel):
    findings: list[ClinicalFinding] = Field(default_factory=list)
    impression: str = Field(min_length=1)
    follow_up_recommended: bool = False


def build_messages(
    note_text: str,
    target_json: str | None = None,
    few_shot_examples: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for supervised fine-tuning or zero/few-shot inference."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot_examples:
        for shot_note, shot_json in few_shot_examples:
            messages.append({"role": "user", "content": f"Clinical Note:\n{shot_note.strip()}"})
            messages.append({"role": "assistant", "content": shot_json})
    messages.append({"role": "user", "content": f"Clinical Note:\n{note_text.strip()}"})
    if target_json is not None:
        messages.append({"role": "assistant", "content": target_json})
    return messages


def extract_json_from_text(raw_text: str) -> str | None:
    """Extract the first JSON object candidate from model output."""
    text = raw_text.strip()
    if not text:
        return None

    fenced = _JSON_BLOCK_RE.search(text)
    if fenced:
        return fenced.group(1).strip()

    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def parse_extraction(raw_text: str) -> tuple[ClinicalExtraction | None, str | None]:
    """Parse and validate model output against ClinicalExtraction.

    Returns (parsed_model, error_kind) where error_kind is None on success,
    or 'json_error' / 'schema_error'.
    """
    candidate = extract_json_from_text(raw_text)
    if candidate is None:
        return None, "json_error"

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return None, "json_error"

    try:
        return ClinicalExtraction.model_validate(payload), None
    except ValidationError:
        return None, "schema_error"
