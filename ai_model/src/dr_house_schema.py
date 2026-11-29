"""Unified Dr. House record schema.

Model inputs (``input.*``) are strictly separated from reference answers
(``target.*``).  Nothing in a loader is allowed to place an answer-bearing
string inside ``input``.

Design rules
------------
* Unknown / unavailable values stay ``None`` or ``[]`` -- never invented.
* ``obvious_hypothesis`` holds candidate labels that a *shallow* reading of the
  case would suggest.  A candidate is not a claim that it is wrong.
* ``hidden_root_cause`` carries an explicit ``status`` so that "no root cause
  identifiable from available evidence" is representable.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

SCHEMA_VERSION = "1.0.0"

DATASETS = (
    "medcasereasoning",
    "diagnosisarena",
    "augmented_clinical_notes",
    "ddxplus",
    "medtext",
    "medical_medicine_dataset",
    "synthetic_dr_house",
)

# Primary case corpora that own train/val/test splits.
PRIMARY_DATASETS = (
    "medcasereasoning",
    "diagnosisarena",
    "augmented_clinical_notes",
    "ddxplus",
)

# Auxiliary reference material: never patient cases, never supervised eval.
REFERENCE_DATASETS = ("medical_medicine_dataset", "medtext")

RECORD_TYPES = (
    "patient_case",  # full case with an input block
    "auxiliary_case",  # case-like row without a usable supervised target
    "reference",  # drug / Q&A reference material
)

SPLITS = ("train", "val", "test", "reference")

# How certain we are that a cause is the root cause.
STATUS_VALUES = ("confirmed", "suspected", "unconfirmed", "none")

INPUT_FIELDS = (
    "patient_profile",
    "symptoms",
    "medical_history",
    "medications",
    "lifestyle",
    "environmental_factors",
    "weekly_timeline",
    "medical_tests",
    "additional_observations",
)

# Everything in ``input`` must be free text or abstract codes.  These keys are
# flattened by the validator and searched for target strings.
INPUT_LIST_FIELDS = (
    "symptoms",
    "medical_history",
    "medications",
    "lifestyle",
    "environmental_factors",
    "additional_observations",
)

TARGET_FIELDS = (
    "obvious_hypothesis",
    "final_diagnosis",
    "hidden_root_cause",
    "evidence_for",
    "evidence_against",
    "contradictions",
    "missing_information",
    "diagnostic_reasoning",
)

TOP_LEVEL_FIELDS = (
    "case_id",
    "source_dataset",
    "source_id",
    "source_url",
    "is_synthetic",
    "split",
    "record_type",
    "input",
    "target",
    "provenance",
)

PROVENANCE_FIELDS = (
    "license",
    "source_kind",  # real_patient_narrative | synthetic | published_literature | reference_text
    "synthetic_components",
    "notes",
)

PATIENT_PROFILE_KEYS = (
    "age",
    "age_unit",
    "sex",
    "weight_kg",
    "height_cm",
    "bmi",
    "ethnicity",
    "occupation",
    "socioeconomic_context",
    "family_history",
    "recent_travel",
    "pregnancy",
)

# Strings that mean "no value" in these corpora.  Matched case-insensitively
# after stripping.
_NULLISH = frozenset(
    {
        "",
        "-",
        "--",
        "n/a",
        "n.a.",
        "na",
        "none",
        "null",
        "nil",
        "not available",
        "not reported",
        "not specified",
        "unknown",
        "no data",
        "nan",
    }
)

_WS = re.compile(r"\s+")


def is_nullish(value: Any) -> bool:
    """True when ``value`` carries no clinical information."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _NULLISH
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def clean_str(value: Any, max_len: Optional[int] = None) -> Optional[str]:
    """Normalise a scalar to a trimmed string, or ``None`` when nullish."""
    if value is None:
        return None
    if isinstance(value, str):
        text = _WS.sub(" ", value).strip()
    else:
        text = str(value).strip()
    if text.lower() in _NULLISH:
        return None
    if max_len is not None and len(text) > max_len:
        text = text[:max_len].rstrip()
    return text or None


def clean_list(values: Any, max_items: Optional[int] = None) -> list[str]:
    """Normalise an iterable of scalars to a de-duplicated list of strings."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        text = clean_str(raw, max_len=600)
        if text is None:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def clean_number(value: Any) -> Optional[float]:
    """Parse a numeric value, returning ``None`` when it is not a number."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def empty_patient_profile() -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for key in PATIENT_PROFILE_KEYS:
        if key in ("family_history", "recent_travel"):
            profile[key] = []
        elif key == "age_unit":
            profile[key] = None
        else:
            profile[key] = None
    return profile


def empty_input() -> dict[str, Any]:
    payload: dict[str, Any] = {"patient_profile": empty_patient_profile()}
    for key in INPUT_LIST_FIELDS:
        payload[key] = []
    payload["weekly_timeline"] = []
    payload["medical_tests"] = []
    return payload


def empty_target() -> dict[str, Any]:
    return {
        "obvious_hypothesis": [],
        "final_diagnosis": None,
        "hidden_root_cause": None,
        "evidence_for": [],
        "evidence_against": [],
        "contradictions": [],
        "missing_information": [],
        "diagnostic_reasoning": None,
    }


def hypothesis_entry(
    label: Any,
    rationale: Any = None,
    status: str = "unconfirmed",
    rank: Optional[int] = None,
    probability: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Build one ``obvious_hypothesis`` entry."""
    text = clean_str(label, max_len=300)
    if text is None:
        return None
    if status not in STATUS_VALUES:
        status = "unconfirmed"
    entry: dict[str, Any] = {
        "label": text,
        "rationale": clean_str(rationale, max_len=1200),
        # A candidate hypothesis is never asserted as wrong unless a loader
        # explicitly says so; default is "candidate".
        "status": "candidate",
        "confidence": status,
        "rank": rank,
        "probability": probability,
    }
    return entry


def root_cause(
    cause: Any,
    status: str,
    rationale: Any = None,
    evidence_for: Optional[Iterable[Any]] = None,
    evidence_against: Optional[Iterable[Any]] = None,
    alternatives_considered: Optional[Iterable[Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build the ``hidden_root_cause`` block.

    ``status='none'`` is the honest representation of "evidence is insufficient
    to identify a root cause"; the cause text may stay ``None`` in that case.
    """
    if status not in STATUS_VALUES:
        raise ValueError(f"invalid root-cause status: {status!r}")
    cause_text = clean_str(cause, max_len=400)
    if status == "none" and cause_text is not None:
        # Keep the record honest: a "none" status must not carry a cause string.
        cause_text = None
    if status != "none" and cause_text is None:
        raise ValueError("a root cause other than 'none' requires a cause label")
    return {
        "cause": cause_text,
        "status": status,
        "rationale": clean_str(rationale, max_len=1500),
        "evidence_for": clean_list(evidence_for, max_items=12),
        "evidence_against": clean_list(evidence_against, max_items=12),
        "alternatives_considered": clean_list(alternatives_considered, max_items=12),
        "verified": False,
    }


def timeline_entry(
    day: Any,
    offset_days: Optional[int],
    event: Any,
    context: Any = None,
) -> Optional[dict[str, Any]]:
    label = clean_str(day, max_len=60)
    text = clean_str(event, max_len=400)
    if text is None:
        return None
    return {
        "day": label,
        "offset_days": offset_days,
        "event": text,
        "context": clean_str(context, max_len=300),
    }


def test_entry(name: Any, result: Any = None, details: Any = None) -> Optional[dict[str, Any]]:
    label = clean_str(name, max_len=200)
    result_text = clean_str(result, max_len=900)
    if label is None and result_text is None:
        return None
    return {
        "name": label,
        "result": result_text,
        "details": clean_str(details, max_len=600),
    }


def make_case(
    *,
    case_id: str,
    source_dataset: str,
    source_id: Optional[str],
    split: str,
    record_type: str = "patient_case",
    source_url: Optional[str] = None,
    is_synthetic: Optional[bool] = None,
    input_payload: Optional[dict[str, Any]] = None,
    target_payload: Optional[dict[str, Any]] = None,
    license_text: Optional[str] = None,
    source_kind: Optional[str] = None,
    synthetic_components: Optional[Iterable[Any]] = None,
    notes: Optional[Iterable[Any]] = None,
) -> dict[str, Any]:
    """Assemble a record with every schema field present."""
    if source_dataset not in DATASETS:
        raise ValueError(f"unknown source_dataset: {source_dataset!r}")
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split!r}")
    if record_type not in RECORD_TYPES:
        raise ValueError(f"unknown record_type: {record_type!r}")

    merged_input = empty_input()
    if input_payload:
        for key, value in input_payload.items():
            if key not in merged_input:
                raise ValueError(f"unknown input field: {key!r}")
            if key == "patient_profile":
                merged_input["patient_profile"].update(
                    {k: v for k, v in value.items() if k in PATIENT_PROFILE_KEYS}
                )
            else:
                merged_input[key] = value

    merged_target = empty_target()
    if target_payload:
        for key, value in target_payload.items():
            if key not in merged_target:
                raise ValueError(f"unknown target field: {key!r}")
            merged_target[key] = value

    return {
        "case_id": case_id,
        "source_dataset": source_dataset,
        "source_id": clean_str(source_id, max_len=200),
        "source_url": clean_str(source_url, max_len=500),
        "is_synthetic": is_synthetic,
        "split": split,
        "record_type": record_type,
        "input": merged_input,
        "target": merged_target,
        "provenance": {
            "license": clean_str(license_text, max_len=120),
            "source_kind": clean_str(source_kind, max_len=80),
            "synthetic_components": clean_list(synthetic_components, max_items=10),
            "notes": clean_list(notes, max_items=20),
            "schema_version": SCHEMA_VERSION,
        },
    }


def flatten_input_text(payload: dict[str, Any]) -> str:
    """Flatten everything under ``input`` into one searchable string.

    Used by the validator to prove that reference answers never reach the model
    input, and by the dedup guard to compare content fingerprints.
    """
    parts: list[str] = []

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, dict):
            for key, value in node.items():
                parts.append(str(key))
                _walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        else:
            parts.append(str(node))

    _walk(payload)
    return " ".join(parts)


def normalize_for_match(text: Any) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    lowered = str(text).casefold()
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return _WS.sub(" ", lowered).strip()


def contains_phrase(haystack: str, needle: str, min_chars: int = 4) -> bool:
    """Whole-phrase containment on already-normalised strings."""
    if not needle or len(needle) < min_chars:
        return False
    return f" {needle} " in f" {haystack} "
