"""Synthetic clinical extraction dataset builder and JSONL loader."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from medstruct.schema import ClinicalExtraction, ClinicalFinding, build_messages

_POSITIVE_BANK = [
    ("pleural effusion", ["right lung base", "left hemithorax", "bilateral costophrenic angles"]),
    ("consolidation", ["right upper lobe", "left lower lobe", "right middle lobe"]),
    ("pneumothorax", ["left apex", "right hemithorax"]),
    ("cardiomegaly", ["cardiac silhouette"]),
    ("pulmonary nodule", ["right lower lobe", "left upper lobe"]),
    ("interstitial opacity", ["bilateral lung fields", "left lower zone"]),
    ("atelectasis", ["left lung base", "right basilar lung"]),
    ("hilar lymphadenopathy", ["right hilum", "bilateral hila"]),
    ("bronchiectasis", ["bilateral lower lobes", "right middle lobe"]),
    ("rib fracture", ["right lateral 6th rib", "left anterior 5th rib"]),
]

_NEGATED_BANK = [
    ("pneumothorax", ["bilateral hemithoraces", "lungs"]),
    ("pleural effusion", ["pleural spaces", "costophrenic angles"]),
    ("consolidation", ["lung parenchyma", "bilateral lung fields"]),
    ("acute osseous abnormality", ["thoracic cage"]),
    ("mediastinal widening", ["mediastinum"]),
    ("pulmonary edema", ["bilateral lungs"]),
]

_SEVERITIES = ["mild", "moderate", "severe", "unspecified"]

_TRAIN_INTROS = [
    "INDICATION: Cough and fever. CHEST RADIOGRAPH PA/LAT:",
    "EXAM: Portable chest X-ray for dyspnea evaluation.",
    "CLINICAL HISTORY: Screening follow-up. FINDINGS:",
    "STUDY: Chest CT without contrast. OBSERVATIONS:",
]

_EVAL_INTROS = [
    "HISTORY: Persistent chest discomfort and fatigue. RADIOLOGY REPORT:",
    "PROCEDURE: Frontal and lateral chest imaging. INTERPRETATION:",
]

_FOLLOWUP_PHRASES = [
    "Clinical correlation and repeat chest imaging in 4-6 weeks recommended.",
    "Recommend pulmonology follow-up and dedicated CT chest for further evaluation.",
    "Follow-up CT recommended to confirm resolution.",
]

_NO_FOLLOWUP_PHRASES = [
    "No acute follow-up imaging required at this time.",
    "Routine clinical monitoring only.",
]


def _render_positive(rng: random.Random, finding: str, site: str, severity: str, eval_style: bool) -> str:
    sev_prefix = "" if severity == "unspecified" else f"{severity} "
    if eval_style:
        templates = [
            f"Imaging demonstrates {sev_prefix}{finding} involving the {site}.",
            f"There is evidence of {sev_prefix}{finding} localized to the {site}.",
        ]
    else:
        templates = [
            f"Noted {sev_prefix}{finding} in the {site}.",
            f"{sev_prefix.capitalize()}{finding} is seen at the {site}.",
        ]
    return rng.choice(templates)


def _render_negated(rng: random.Random, finding: str, site: str, eval_style: bool) -> str:
    if eval_style:
        templates = [
            f"No convincing evidence of {finding} within the {site}.",
            f"The {site} are free of {finding}.",
        ]
    else:
        templates = [
            f"No {finding} identified in the {site}.",
            f"Negative for {finding} in the {site}.",
        ]
    return rng.choice(templates)


def generate_example(idx: int, rng: random.Random, eval_style: bool = False) -> dict:
    """Generate one synthetic clinical note and validated target extraction."""
    num_pos = rng.randint(0, 3)
    num_neg = rng.randint(1, 2)

    pos_choices = rng.sample(_POSITIVE_BANK, k=num_pos)
    pos_names = {name for name, _ in pos_choices}
    neg_pool = [item for item in _NEGATED_BANK if item[0] not in pos_names]
    neg_choices = rng.sample(neg_pool, k=min(num_neg, len(neg_pool)))

    findings: list[ClinicalFinding] = []
    sentences: list[str] = []

    for finding, sites in pos_choices:
        site = rng.choice(sites)
        severity = rng.choice(_SEVERITIES)
        findings.append(
            ClinicalFinding(
                finding=finding,
                anatomical_site=site,
                severity=severity,
                negated=False,
            )
        )
        sentences.append(_render_positive(rng, finding, site, severity, eval_style))

    for finding, sites in neg_choices:
        site = rng.choice(sites)
        findings.append(
            ClinicalFinding(
                finding=finding,
                anatomical_site=site,
                severity="unspecified",
                negated=True,
            )
        )
        sentences.append(_render_negated(rng, finding, site, eval_style))

    rng.shuffle(sentences)
    intro = rng.choice(_EVAL_INTROS if eval_style else _TRAIN_INTROS)

    has_severe = any(f.severity == "severe" and not f.negated for f in findings)
    follow_up = has_severe or (num_pos > 0 and rng.random() < 0.55)
    closing = rng.choice(_FOLLOWUP_PHRASES if follow_up else _NO_FOLLOWUP_PHRASES)

    if num_pos == 0:
        impression = "No acute cardiopulmonary abnormality."
    else:
        pos_summary = ", ".join(
            f"{f.severity + ' ' if f.severity != 'unspecified' else ''}{f.finding} ({f.anatomical_site})"
            for f in findings
            if not f.negated
        )
        impression = f"Findings consistent with {pos_summary}."

    note = f"{intro} {' '.join(sentences)} IMPRESSION: {impression} {closing}"
    target = ClinicalExtraction(
        findings=findings,
        impression=impression,
        follow_up_recommended=follow_up,
    )
    target_json = target.model_dump_json()

    return {
        "id": f"case_{idx:05d}",
        "note": note,
        "target": target.model_dump(),
        "messages": build_messages(note, target_json=target_json),
    }


def _render_ood_positive(rng: random.Random, finding: str, site: str, severity: str) -> str:
    sev_clause = "" if severity == "unspecified" else f" ({severity})"
    templates = [
        f"The {site} reveals {finding}{sev_clause}.",
        f"Suspicion for {finding}{sev_clause} centered at {site}.",
        f"- {site.capitalize()}: {finding}{sev_clause} present.",
    ]
    return rng.choice(templates)


def _render_ood_negated(rng: random.Random, finding: str, site: str) -> str:
    templates = [
        f"Without {finding} across the {site}.",
        f"- {site.capitalize()}: {finding} ruled out.",
        f"Interval exam shows absence of {finding} in {site}.",
    ]
    return rng.choice(templates)


def generate_ood_example(idx: int, rng: random.Random) -> dict:
    """Generate an out-of-distribution clinical note with unseen shorthand/bullet phrasing."""
    num_pos = rng.randint(0, 3)
    num_neg = rng.randint(1, 2)

    pos_choices = rng.sample(_POSITIVE_BANK, k=num_pos)
    pos_names = {name for name, _ in pos_choices}
    neg_pool = [item for item in _NEGATED_BANK if item[0] not in pos_names]
    neg_choices = rng.sample(neg_pool, k=min(num_neg, len(neg_pool)))

    findings: list[ClinicalFinding] = []
    clauses: list[str] = []

    for finding, sites in pos_choices:
        site = rng.choice(sites)
        severity = rng.choice(_SEVERITIES)
        findings.append(
            ClinicalFinding(
                finding=finding,
                anatomical_site=site,
                severity=severity,
                negated=False,
            )
        )
        clauses.append(_render_ood_positive(rng, finding, site, severity))

    for finding, sites in neg_choices:
        site = rng.choice(sites)
        findings.append(
            ClinicalFinding(
                finding=finding,
                anatomical_site=site,
                severity="unspecified",
                negated=True,
            )
        )
        clauses.append(_render_ood_negated(rng, finding, site))

    rng.shuffle(clauses)
    header = rng.choice(
        [
            "REFERRAL: Outpatient dyspnea workup.\nFINDINGS:\n",
            "CHEST IMAGING SUMMARY:\n",
        ]
    )

    has_severe = any(f.severity == "severe" and not f.negated for f in findings)
    follow_up = has_severe or (num_pos > 0 and rng.random() < 0.55)
    closing = rng.choice(
        [
            "Advise repeat radiograph in 1 month."
            if follow_up
            else "No further imaging indicated.",
            "Outpatient specialist review and follow-up scan advised."
            if follow_up
            else "Continue conservative management; no repeat scan needed.",
        ]
    )

    if num_pos == 0:
        impression = "Normal cardiopulmonary exam."
    else:
        pos_summary = "; ".join(
            f"{f.finding} at {f.anatomical_site}" for f in findings if not f.negated
        )
        impression = f"Primary findings: {pos_summary}."

    note = f"{header}{' '.join(clauses)}\nIMPRESSION: {impression} {closing}"
    target = ClinicalExtraction(
        findings=findings,
        impression=impression,
        follow_up_recommended=follow_up,
    )
    return {
        "id": f"ood_{idx:05d}",
        "note": note,
        "target": target.model_dump(),
        "messages": build_messages(note, target_json=target.model_dump_json()),
    }


def build_synthetic_splits(
    output_dir: Path,
    num_total: int = 600,
    num_ood: int = 40,
    seed: int = 42,
) -> dict[str, int]:
    """Generate train/val/test/test_ood JSONL splits with disjoint phrasing styles."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    n_train = int(num_total * 0.75)
    n_val = int(num_total * 0.125)
    n_test = num_total - n_train - n_val

    ood_rng = random.Random(seed + 999)
    splits = {
        "train": [generate_example(i, rng, eval_style=False) for i in range(n_train)],
        "val": [generate_example(n_train + i, rng, eval_style=True) for i in range(n_val)],
        "test": [generate_example(n_train + n_val + i, rng, eval_style=True) for i in range(n_test)],
        "test_ood": [generate_ood_example(i, ood_rng) for i in range(num_ood)],
    }

    for split_name, rows in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {k: len(v) for k, v in splits.items()}


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL dataset file into a list of dicts."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clinical structured-extraction dataset splits.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--num-synthetic", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = build_synthetic_splits(args.output_dir, num_total=args.num_synthetic, seed=args.seed)
    print(f"Generated splits in {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
