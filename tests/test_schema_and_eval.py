"""Unit tests for schema extraction, scoring metrics, and benchmark aggregation."""

from __future__ import annotations

import pytest

from medstruct.benchmark_vllm import summarize_benchmark
from medstruct.evaluate import score_predictions
from medstruct.schema import ClinicalExtraction, ClinicalFinding, parse_extraction


def test_parse_extraction_handles_fences_and_surrounding_prose() -> None:
    raw = (
        "Here is the extracted JSON:\n```json\n"
        '{"findings": [{"finding": "pleural effusion", "anatomical_site": "right lung base", '
        '"severity": "mild", "negated": false}], '
        '"impression": "Mild right pleural effusion.", "follow_up_recommended": true}\n'
        "```\nDone."
    )
    parsed, err = parse_extraction(raw)
    assert err is None
    assert parsed is not None
    assert parsed.follow_up_recommended is True
    assert len(parsed.findings) == 1
    assert parsed.findings[0].severity == "mild"


def test_parse_extraction_distinguishes_json_and_schema_errors() -> None:
    parsed_bad_json, err_json = parse_extraction("not json at all")
    assert parsed_bad_json is None
    assert err_json == "json_error"

    parsed_bad_schema, err_schema = parse_extraction(
        '{"findings": [{"finding": "effusion", "anatomical_site": "base", "severity": "critical"}], "impression": "ok"}'
    )
    assert parsed_bad_schema is None
    assert err_schema == "schema_error"


def test_score_predictions_computes_f1_and_hallucinations() -> None:
    gold = [
        ClinicalExtraction(
            findings=[
                ClinicalFinding(
                    finding="pleural effusion",
                    anatomical_site="right lung base",
                    severity="mild",
                    negated=False,
                ),
                ClinicalFinding(
                    finding="pneumothorax",
                    anatomical_site="lungs",
                    severity="unspecified",
                    negated=True,
                ),
            ],
            impression="Mild right pleural effusion.",
            follow_up_recommended=True,
        ),
        ClinicalExtraction(
            findings=[
                ClinicalFinding(
                    finding="cardiomegaly",
                    anatomical_site="cardiac silhouette",
                    severity="moderate",
                    negated=False,
                )
            ],
            impression="Moderate cardiomegaly.",
            follow_up_recommended=False,
        ),
    ]

    # Sample 1: 1 TP + 1 hallucinated FP + 1 FN; follow-up right.
    # Sample 2: 1 TP with wrong severity; follow-up wrong.
    preds = [
        (
            '{"findings": ['
            '{"finding": "Pleural Effusion", "anatomical_site": "Right Lung Base", "severity": "mild", "negated": false}, '
            '{"finding": "rib fracture", "anatomical_site": "left rib", "severity": "mild", "negated": false}'
            '], "impression": "Effusion", "follow_up_recommended": true}'
        ),
        (
            '{"findings": ['
            '{"finding": "cardiomegaly", "anatomical_site": "cardiac silhouette", "severity": "severe", "negated": false}'
            '], "impression": "Cardiomegaly", "follow_up_recommended": true}'
        ),
    ]

    metrics = score_predictions(gold, preds, latencies_sec=[0.4, 0.8])
    assert metrics["json_parse_rate"] == 1.0
    assert metrics["schema_compliance_rate"] == 1.0
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["finding_precision"] == pytest.approx(2 / 3, rel=1e-3)
    assert metrics["finding_recall"] == pytest.approx(2 / 3, rel=1e-3)
    assert metrics["finding_f1"] == pytest.approx(2 / 3, rel=1e-3)
    assert metrics["severity_accuracy_on_matched"] == 0.5
    assert metrics["follow_up_accuracy"] == 0.5
    assert metrics["hallucination_sample_rate"] == 0.5
    assert metrics["mean_latency_sec"] == 0.6


def test_canonical_f1_and_grounded_hallucination_rate() -> None:
    gold = [
        ClinicalExtraction(
            findings=[
                ClinicalFinding(
                    finding="atelectasis",
                    anatomical_site="left lung base",
                    severity="severe",
                    negated=False,
                )
            ],
            impression="Severe atelectasis.",
            follow_up_recommended=True,
        ),
        ClinicalExtraction(
            findings=[
                ClinicalFinding(
                    finding="cardiomegaly",
                    anatomical_site="cardiac silhouette",
                    severity="mild",
                    negated=False,
                )
            ],
            impression="Mild cardiomegaly.",
            follow_up_recommended=False,
        ),
    ]
    notes = [
        "Imaging demonstrates severe atelectasis involving the left lung base.",
        "Noted mild cardiomegaly in the cardiac silhouette.",
    ]
    preds = [
        # Formatting-only difference ("severe atelectasis"): strict FP, canonical TP, NOT unsupported!
        '{"findings": [{"finding": "severe atelectasis", "anatomical_site": "left lung base", "severity": "severe", "negated": false}], "impression": "ok", "follow_up_recommended": true}',
        # True hallucination ("pneumothorax" not in note or gold)
        '{"findings": [{"finding": "cardiomegaly", "anatomical_site": "cardiac silhouette", "severity": "mild", "negated": false}, {"finding": "pneumothorax", "anatomical_site": "left apex", "severity": "mild", "negated": false}], "impression": "ok", "follow_up_recommended": false}',
    ]
    metrics = score_predictions(gold, preds, source_notes=notes)
    assert metrics["finding_f1"] < metrics["canonical_finding_f1"]
    assert metrics["canonical_finding_recall"] == 1.0
    assert metrics["hallucination_sample_rate"] == 1.0
    assert metrics["unsupported_hallucination_sample_rate"] == 0.5


def test_summarize_benchmark() -> None:
    summary = summarize_benchmark(
        latencies=[0.5, 1.0, 1.5, 2.0],
        completion_tokens=[50, 50, 50, 50],
        valid_flags=[True, True, True, False],
        wall_time_sec=2.0,
        concurrency=4,
        model="extraction-qlora",
    )
    assert summary["requests_per_sec"] == 2.0
    assert summary["output_tokens_per_sec"] == 100.0
    assert summary["schema_compliance_rate"] == 0.75
    assert summary["max_latency_sec"] == 2.0
