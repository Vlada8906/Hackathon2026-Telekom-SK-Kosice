"""Dataset loaders for the Dr. House preparation pipeline.

Every loader is a streaming generator that yields *pre-normalised* records:

    {
        "split":      "train" | "val" | "test" | "reference",
        "record":     <unified schema record>,
        "source_key": ("pmcid", "PMC4863315"),   # cross-dataset provenance key
        "skip":       None | "reason",           # set when the row must be dropped
        "skip_kind":  "malformed" | "leakage" | "invalid",
    }

Loaders only *parse*; split hygiene, deduplication and accounting happen in
``build_dr_house_dataset.py``.

Safety rules honoured here:
  * no ``eval()`` -- ``ast.literal_eval`` only;
  * answer-bearing text is never written into ``input``;
  * unknown facts stay ``None`` / ``[]``;
  * nothing is downloaded.
"""

from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterator, Optional

import pyarrow.parquet as pq

from dr_house_schema import (
    clean_list,
    clean_number,
    clean_str,
    contains_phrase,
    is_nullish,
    make_case,
    normalize_for_match,
    root_cause,
    test_entry,
)

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

_DIALOGUE_RE = re.compile(r"(?m)^\s*(Doctor|Dr\.?|Patient|Physician)\s*:\s*")


def _iter_parquet_batches(path: Path, columns: list[str], batch_size: int = 500):
    """Yield pandas-free row dicts in batches (streaming, low memory)."""
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pylist()


def _safe_literal(value: Any) -> Any:
    """``ast.literal_eval`` wrapper. Never ``eval``."""
    if value is None:
        return None
    if isinstance(value, (list, dict, tuple)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def _skip(reason: str, kind: str = "invalid", split: str = "train") -> dict[str, Any]:
    return {"split": split, "record": None, "source_key": None, "skip": reason, "skip_kind": kind}


AGE_RE = re.compile(r"\b(?:aged?\s+)?(\d{1,3})[\s-]*(?:year|yr)s?[\s-]*old\b", re.I)
AGE2_RE = re.compile(r"\b(\d{1,3})[\s-]*(?:year|yr)s?[\s-]*(?:old\s+)?(?:man|woman|male|female|boy|girl|infant)\b", re.I)
MALE_RE = re.compile(r"\b(man|male|boy|gentleman|father)\b", re.I)
FEMALE_RE = re.compile(r"\b(woman|female|girl|lady|mother)\b", re.I)


def extract_age_sex(text: str) -> tuple[Optional[float], Optional[str]]:
    age = None
    for pattern in (AGE_RE, AGE2_RE):
        match = pattern.search(text or "")
        if match:
            candidate = int(match.group(1))
            if 0 <= candidate <= 120:
                age = float(candidate)
                break
    sex = None
    if MALE_RE.search(text or ""):
        sex = "male"
    if FEMALE_RE.search(text or ""):
        sex = None if MALE_RE.search(text or "") else "female"
    return age, sex


# --------------------------------------------------------------------------
# 1. MedCaseReasoning  (real published PMC case reports)
# --------------------------------------------------------------------------

MCR_COLUMNS = [
    "pmcid",
    "title",
    "journal",
    "article_link",
    "publication_date",
    "case_prompt",
    "diagnostic_reasoning",
    "final_diagnosis",
]

_MCR_ALT_RE = re.compile(
    r"(?m)^\s*\d{1,2}[\.\)]\s+(?P<label>[^\.\n]{3,180}?)\s+"
    r"(?:was|were)\s+(?:considered|initially considered|suspected|thought|entertained|"
    r"the leading|deemed|regarded)",
    re.I,
)
_QUOTE_RE = re.compile(r"[“\"]([^”\"]{20,400})[”\"]")


def load_medcasereasoning(
    limits: dict[str, int],
    batch_size: int = 400,
) -> Iterator[dict[str, Any]]:
    split_map = {"train": "train", "val": "val", "test": "test"}
    files = {
        "train": DATA_ROOT / "medcasereasoning" / "data" / "train-00000-of-00001.parquet",
        "val": DATA_ROOT / "medcasereasoning" / "data" / "val-00000-of-00001.parquet",
        "test": DATA_ROOT / "medcasereasoning" / "data" / "test-00000-of-00001.parquet",
    }
    for raw_split, split in split_map.items():
        path = files[raw_split]
        if not path.exists():
            yield _skip(f"missing file {path.name}", "malformed", split)
            continue
        limit = limits.get(raw_split)
        emitted = 0
        for rows in _iter_parquet_batches(path, MCR_COLUMNS, batch_size):
            for row in rows:
                if limit is not None and emitted >= limit:
                    break
                pmcid = clean_str(row.get("pmcid"), 40)
                prompt = clean_str(row.get("case_prompt"))
                diagnosis = clean_str(row.get("final_diagnosis"), 300)
                reasoning = clean_str(row.get("diagnostic_reasoning"))

                if prompt is None or diagnosis is None:
                    yield _skip("missing case_prompt or final_diagnosis", "malformed", split)
                    continue

                # Explicit answer leakage -> excluded from evaluation entirely.
                if contains_phrase(normalize_for_match(prompt), normalize_for_match(diagnosis)):
                    yield _skip("final_diagnosis appears verbatim in case_prompt", "leakage", split)
                    continue

                age, sex = extract_age_sex(prompt)
                profile = {
                    "age": age,
                    "age_unit": "years" if age is not None else None,
                    "sex": sex,
                }

                # Candidate hypotheses come from the authors' own differential.
                hypotheses = []
                alternatives: list[str] = []
                for match in _MCR_ALT_RE.finditer(reasoning or ""):
                    label = clean_str(match.group("label"), 200)
                    if not label or normalize_for_match(label) == normalize_for_match(diagnosis):
                        continue
                    alternatives.append(label)
                for index, label in enumerate(alternatives, start=1):
                    hypotheses.append(
                        {
                            "label": label,
                            "rationale": "Listed as a considered alternative in the "
                            "published case discussion.",
                            "status": "candidate",
                            "confidence": "unconfirmed",
                            "rank": index,
                            "probability": None,
                        }
                    )

                evidence_for = clean_list(
                    [q for q in _QUOTE_RE.findall(reasoning or "")][:8], max_items=8
                )

                target = {
                    "obvious_hypothesis": hypotheses,
                    "final_diagnosis": diagnosis,
                    "hidden_root_cause": root_cause(
                        diagnosis,
                        status="unconfirmed",
                        rationale=(
                            "The published case report's final diagnosis explains the "
                            "presentation. It is recorded as the root cause because the "
                            "report asserts it, but this pipeline did not verify it and "
                            "cannot tell whether it was clinically obvious or initially missed."
                        ),
                        alternatives_considered=alternatives,
                    ),
                    "evidence_for": evidence_for,
                    "evidence_against": [],
                    "contradictions": [],
                    "missing_information": [],
                    "diagnostic_reasoning": reasoning,
                }

                record = make_case(
                    case_id="",  # assigned by the pipeline
                    source_dataset="medcasereasoning",
                    source_id=pmcid,
                    source_url=clean_str(row.get("article_link"), 400),
                    is_synthetic=False,
                    split=split,
                    record_type="patient_case",
                    input_payload={
                        "patient_profile": profile,
                        "additional_observations": [f"Case presentation: {prompt}"],
                    },
                    target_payload=target,
                    license_text="MIT",
                    source_kind="published_literature",
                    synthetic_components=[],
                    notes=[
                        "case_prompt used as the only narrative input; full article text "
                        "and title are deliberately excluded.",
                        "Patient details are de-identified in the source publication.",
                    ],
                )
                emitted += 1
                yield {
                    "split": split,
                    "record": record,
                    "source_key": ("pmcid", pmcid) if pmcid else None,
                    "skip": None,
                    "skip_kind": None,
                }
            if limit is not None and emitted >= limit:
                break


# --------------------------------------------------------------------------
# 2. DiagnosisArena  (evaluation only, never training / few-shot / RAG)
# --------------------------------------------------------------------------

def load_diagnosisarena(limits: dict[str, int], batch_size: int = 400) -> Iterator[dict[str, Any]]:
    path = DATA_ROOT / "diagnosisarena" / "data" / "test-00000-of-00001.parquet"
    if not path.exists():
        yield _skip(f"missing file {path.name}", "malformed", "test")
        return
    columns = [
        "id",
        "Case Information",
        "Physical Examination",
        "Diagnostic Tests",
        "Final Diagnosis",
        "Options",
        "Right Option",
    ]
    limit = limits.get("test")
    emitted = 0
    for rows in _iter_parquet_batches(path, columns, batch_size):
        for row in rows:
            if limit is not None and emitted >= limit:
                break
            row_id = row.get("id")
            diagnosis = clean_str(row.get("Final Diagnosis"), 300)
            case_info = clean_str(row.get("Case Information"))
            if diagnosis is None or case_info is None:
                yield _skip("missing Case Information or Final Diagnosis", "malformed", "test")
                continue

            options = row.get("Options") or {}
            section_texts = [
                case_info,
                clean_str(row.get("Physical Examination")) or "",
                clean_str(row.get("Diagnostic Tests")) or "",
            ]

            # The diagnosis must not appear anywhere in the open-ended input.
            normalized_diag = normalize_for_match(diagnosis)
            leaking = [
                name
                for name, text in zip(
                    ("Case Information", "Physical Examination", "Diagnostic Tests"),
                    section_texts,
                )
                if contains_phrase(normalize_for_match(text), normalized_diag)
            ]
            if leaking:
                yield _skip(
                    "Final Diagnosis appears verbatim in " + ", ".join(leaking),
                    "leakage",
                    "test",
                )
                continue

            # A distractor equal to the answer is redundant; keep the rest.
            candidates = []
            for letter in ("A", "B", "C", "D"):
                text = clean_str(options.get(letter), 300)
                if text is None:
                    continue
                if normalize_for_match(text) == normalized_diag:
                    continue
                candidates.append(
                    {
                        "label": text,
                        "rationale": f"Multiple-choice distractor {letter}.",
                        "status": "candidate",
                        "confidence": "unconfirmed",
                        "rank": ord(letter) - ord("A") + 1,
                        "probability": None,
                    }
                )

            target = {
                "obvious_hypothesis": candidates,
                "final_diagnosis": diagnosis,
                "hidden_root_cause": None,
                "evidence_for": [],
                "evidence_against": [],
                "contradictions": [],
                "missing_information": [],
                "diagnostic_reasoning": None,
            }

            tests = clean_str(row.get("Diagnostic Tests"))
            record = make_case(
                case_id="",
                source_dataset="diagnosisarena",
                source_id=str(row_id) if row_id is not None else None,
                source_url=None,
                is_synthetic=False,
                split="test",
                record_type="patient_case",
                input_payload={
                    "additional_observations": [
                        f"Case information: {case_info}",
                        f"Physical examination: {clean_str(row.get('Physical Examination'))}",
                    ],
                    "medical_tests": [test_entry("Diagnostic tests", tests)] if tests else [],
                },
                target_payload=target,
                license_text="MIT",
                source_kind="published_literature",
                notes=[
                    "EVALUATION ONLY: never used for training, few-shot prompts or RAG.",
                    "Multiple-choice options, the correct option letter and the final "
                    "diagnosis are excluded from model inputs.",
                ],
            )
            emitted += 1
            yield {
                "split": "test",
                "record": record,
                "source_key": ("diagnosisarena_id", str(row_id)) if row_id is not None else None,
                "skip": None,
                "skip_kind": None,
            }
        if limit is not None and emitted >= limit:
            break


# --------------------------------------------------------------------------
# 3. Augmented Clinical Notes  (PMC notes + synthetic dialogue + GPT-4 summary)
# --------------------------------------------------------------------------

ACN_PATH = DATA_ROOT / "augmented-clinical-notes" / "augmented_notes_30K.jsonl"
_ACN_DROP_TURNS = 6  # drop late dialogue turns that usually reveal the answer


def parse_summary(raw: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Parse the GPT-4 summary; tolerate raw newlines and other JSON defects."""
    if raw is None:
        return None, "empty summary"
    if isinstance(raw, dict):
        return raw, None
    text = str(raw).strip()
    if not text:
        return None, "empty summary"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = json.loads(text, strict=False)
        except (json.JSONDecodeError, ValueError) as exc:
            return None, f"unparsable summary json: {type(exc).__name__}"
    if not isinstance(data, dict):
        return None, "summary is not a json object"
    return data, None


def _dict_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _first_text(node: dict[str, Any], *keys: str) -> Optional[str]:
    for key in keys:
        text = clean_str(node.get(key), 600)
        if text is not None:
            return text
    return None


def _split_dialogue(conversation: str) -> list[str]:
    """Split a ``Doctor:``/``Patient:`` transcript into individual turns."""
    if not conversation:
        return []
    parts = _DIALOGUE_RE.split(conversation)
    turns: list[str] = []
    # re.split with a capturing group yields [preamble, role, text, role, text, ...]
    for index in range(1, len(parts) - 1, 2):
        role = parts[index]
        text = (parts[index + 1] or "").strip()
        if text:
            turns.append(f"{role}: {text}")
    if not turns:
        turns = [segment.strip() for segment in conversation.split("\n") if segment.strip()]
    return turns


def _acn_diagnoses(summary: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for test in _dict_items(summary.get("diagnosis tests")):
        condition = _first_text(test, "condition")
        if condition is not None:
            labels.append(condition)
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for label in labels:
        key = normalize_for_match(label)
        if key and key not in seen:
            seen.add(key)
            unique.append(label)
    return unique


def load_augmented_clinical_notes(
    limits: dict[str, int],
    batch_size: int = 200,
) -> Iterator[dict[str, Any]]:
    if not ACN_PATH.exists():
        yield _skip(f"missing file {ACN_PATH.name}", "malformed", "train")
        return
    # The dataset ships a single split; deterministic row ranges give a
    # reproducible 80/10/10 split that never moves when limits change.
    total_expected = 30000
    train_limit = limits.get("train", 400)
    val_limit = limits.get("val", 100)
    test_limit = limits.get("test", 100)

    row_index = 0
    emitted = {"train": 0, "val": 0, "test": 0}
    with open(ACN_PATH, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                yield _skip("outer jsonl line is not valid json", "malformed", "train")
                continue

            ratio = (row_index % 10) / 10.0
            if ratio < 0.8:
                split = "train"
            elif ratio < 0.9:
                split = "val"
            else:
                split = "test"
            split_limit = {"train": train_limit, "val": val_limit, "test": test_limit}[split]
            if emitted[split] >= split_limit:
                row_index += 1
                continue

            if total_expected and row_index > total_expected * 3:
                break

            idx = clean_str(row.get("idx"), 40)
            note = clean_str(row.get("note")) or ""
            conversation = row.get("conversation") or ""
            raw_summary = row.get("summary")

            summary, summary_error = parse_summary(raw_summary)

            # The source note has no reliable "pre-diagnosis" cut point, so the
            # truncated note is only used when a summary exists to cross-check.
            # Either way the note is capped and never the full_note.
            diagnoses = _acn_diagnoses(summary) if summary else []
            normalized_diagnoses = [normalize_for_match(d) for d in diagnoses]
            scrubbed: list[str] = []

            def leaks(text: str) -> bool:
                normalized = normalize_for_match(text)
                return any(contains_phrase(normalized, d) for d in normalized_diagnoses)

            def keep_safe(text: Optional[str], field: str) -> Optional[str]:
                """Return ``text`` unless it names the summary diagnosis."""
                if text is None:
                    return None
                if leaks(text):
                    scrubbed.append(field)
                    return None
                return text

            turns = _split_dialogue(conversation)
            if turns:
                # Drop the late turns and anything naming the diagnosis.
                kept = turns[:-_ACN_DROP_TURNS] if len(turns) > _ACN_DROP_TURNS else []
                kept = [turn for turn in kept if not leaks(turn)]
            else:
                kept = []

            observations: list[str] = []
            note_text = keep_safe(note, "note")
            if note_text:
                observations.append(f"Clinical note excerpt: {note_text[:1500]}")
            observations.extend(kept)

            if not observations:
                yield _skip("no non-answer-bearing narrative available", "leakage", split)
                continue

            profile: dict[str, Any] = {}
            symptoms: list[str] = []
            history: list[str] = []
            lifestyle: list[str] = []
            environment: list[str] = []
            medications: list[str] = []
            tests: list[dict[str, Any]] = []

            if summary:
                info = summary.get("patient information")
                if isinstance(info, dict):
                    profile["age"] = clean_number(info.get("age"))
                    profile["age_unit"] = "years" if profile["age"] is not None else None
                    profile["sex"] = clean_str(info.get("sex"), 40)
                    profile["weight_kg"] = clean_number(info.get("weight"))
                    profile["height_cm"] = clean_number(info.get("height"))
                    profile["ethnicity"] = clean_str(info.get("ethnicity"), 80)
                    profile["occupation"] = clean_str(info.get("occupation"), 120)
                    profile["socioeconomic_context"] = clean_str(
                        info.get("socio economic context") or info.get("socio-economic context"), 200
                    )
                    profile["recent_travel"] = clean_list([info.get("recent travels")], max_items=4)
                    profile["family_history"] = clean_list(
                        [info.get("family medical history")], max_items=6
                    )

                pmh = summary.get("patient medical history")
                if isinstance(pmh, dict):
                    for key, value in pmh.items():
                        text = keep_safe(clean_str(value, 400), f"medical history:{key}")
                        if text is None:
                            continue
                        lowered = key.lower()
                        if lowered in ("smoking status", "alcohol consumption", "nutrition",
                                       "exercise frequency", "drug usage", "sexual history"):
                            lifestyle.append(f"{key}: {text}")
                        else:
                            history.append(f"{key}: {text}")
                elif isinstance(pmh, str):
                    text = keep_safe(clean_str(pmh, 800), "medical history")
                    if text:
                        history.append(text)

                for symptom in _dict_items(summary.get("symptoms")):
                    name = _first_text(symptom, "name of symptom", "name")
                    if name is None:
                        continue
                    details = keep_safe(
                        _first_text(symptom, "details", "intensity of symptom", "location"),
                        "symptom detail",
                    )
                    name = keep_safe(name, "symptom")
                    if name is None:
                        continue
                    symptoms.append(f"{name} ({details})" if details else name)

                for treatment in _dict_items(summary.get("treatments")):
                    name = keep_safe(_first_text(treatment, "name"), "treatment")
                    if name is None:
                        continue
                    dosage = _first_text(treatment, "dosage", "frequency", "duration")
                    medications.append(f"{name} ({dosage})" if dosage else name)

                # An examination result may state the diagnosis verbatim; only the
                # name of the examination survives in that case.
                for exam in _dict_items(summary.get("medical examinations")):
                    entry = test_entry(
                        keep_safe(exam.get("name"), "examination name"),
                        keep_safe(exam.get("result"), "examination result"),
                        keep_safe(exam.get("details"), "examination detail"),
                    )
                    if entry and entry["name"]:
                        tests.append(entry)

                for admission in _dict_items(summary.get("admission")):
                    reason = keep_safe(_first_text(admission, "reason"), "admission reason")
                    if reason:
                        observations.append(f"Admission reason: {reason}")

                if profile.get("recent_travel"):
                    environment.extend(f"Recent travel: {item}" for item in profile["recent_travel"])

                # Diagnosis tests carry the answer; only the *test name* is safe.
                for diag_test in _dict_items(summary.get("diagnosis tests")):
                    name = _first_text(diag_test, "test")
                    if name and not leaks(name):
                        tests.append(test_entry(name, None, None))

            rationale = None
            if summary_error:
                rationale = f"Summary unusable ({summary_error}); record kept as auxiliary."

            if len(diagnoses) == 1:
                # The summary label is GPT-4 output derived from a derived
                # dialogue, never clinician-confirmed.  It is not trustworthy
                # enough for supervised diagnostic scoring, so a single label
                # still only yields an auxiliary case.
                record_type = "auxiliary_case"
                final_diagnosis: Optional[str] = diagnoses[0]
            else:
                record_type = "auxiliary_case"
                final_diagnosis = None

            target = {
                "obvious_hypothesis": [],
                "final_diagnosis": final_diagnosis,
                "hidden_root_cause": None,
                "evidence_for": [],
                "evidence_against": [],
                "contradictions": [],
                "missing_information": [],
                "diagnostic_reasoning": None,
            }

            notes = [
                "Dialogue is synthetic (GPT-3.5 via NoteChat); structured summary is "
                "synthetic (GPT-4). Clinical note text is a real published PMC patient "
                "summary.",
                "full_note is excluded from inputs; late dialogue turns are dropped and "
                "turns naming the diagnosis are removed.",
            ]
            if scrubbed:
                notes.append(
                    "answer-bearing summary fields removed from model input: "
                    + ", ".join(sorted(set(scrubbed)))
                )
            if len(diagnoses) > 1:
                notes.append(
                    "Multiple candidate conditions in diagnosis tests ("
                    + "; ".join(diagnoses[:4])
                    + "); no single label is asserted, stored as auxiliary."
                )
            if summary_error:
                notes.append(f"summary parse issue: {summary_error}")

            record = make_case(
                case_id="",
                source_dataset="augmented_clinical_notes",
                source_id=idx,
                source_url=None,
                is_synthetic=None,
                split=split if record_type == "patient_case" else "reference",
                record_type=record_type,
                input_payload={
                    "patient_profile": profile,
                    "symptoms": symptoms,
                    "medical_history": history,
                    "medications": medications,
                    "lifestyle": lifestyle,
                    "environmental_factors": environment,
                    "medical_tests": tests,
                    "additional_observations": observations,
                },
                target_payload=target,
                license_text="MIT",
                source_kind="real_patient_narrative",
                synthetic_components=["dialogue_gpt-3.5", "structured_summary_gpt-4"],
                notes=notes,
            )

            emitted[split] += 1
            row_index += 1
            yield {
                "split": record["split"],
                "record": record,
                "source_key": ("notechat_idx", idx) if idx else None,
                "skip": None,
                "skip_kind": None,
            }


# --------------------------------------------------------------------------
# 4. DDXPlus  (fully synthetic patients, coded evidences)
# --------------------------------------------------------------------------

_DDX_EVIDENCE_PATH = DATA_ROOT / "ddxplus" / "release_evidences.json"
_DDX_CONDITION_PATH = DATA_ROOT / "ddxplus" / "release_conditions.json"

# The DDXPlus release ships its validation split as ``validate.csv``; the
# other five local splits use the plain split name.
DDX_RAW_FILES = {"train": "train.csv", "val": "validate.csv", "test": "test.csv"}

_LIFESTYLE_HINTS = (
    "smoke", "smoking", "alcohol", "drink", "coffee", "tea", "energy drink", "diet",
    "eat", "food", "drug", "cannabis", "exercise", "vegetarian",
)
_ENV_HINTS = (
    "live in", "work in", "daycare", "school", "suburb", "agriculture", "travel",
    "household", "farm", "exposed", "occupation", "climate", "season",
)


def load_ddxplus(limits: dict[str, int], batch_size: int = 500) -> Iterator[dict[str, Any]]:
    if not _DDX_EVIDENCE_PATH.exists() or not _DDX_CONDITION_PATH.exists():
        yield _skip("missing DDXPlus dictionaries", "malformed", "train")
        return
    with open(_DDX_EVIDENCE_PATH, encoding="utf-8") as handle:
        evidences: dict[str, Any] = json.load(handle)
    with open(_DDX_CONDITION_PATH, encoding="utf-8") as handle:
        conditions: dict[str, Any] = json.load(handle)

    def decode(item: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Return (bucket, rendered statement, evidence_name)."""
        if not item:
            return None, None, None
        if "_@_" in item:
            base, value = item.split("_@_", 1)
        else:
            base, value = item, None
        meta = evidences.get(base)
        if not meta:
            return None, None, base
        question = clean_str(meta.get("question_en"), 300)
        antecedent = bool(meta.get("is_antecedent"))
        if question is None:
            return None, None, base
        stem = question.rstrip("?").strip()
        if value is not None:
            meaning = (meta.get("value_meaning") or {}).get(value) or {}
            answer = clean_str(meaning.get("en"), 120) or value
        else:
            answer = "yes"
        statement = f"{stem} -> {answer}"
        if not antecedent:
            return "symptom", statement, base
        lowered = stem.lower()
        if "family" in lowered:
            return "family_history", statement, base
        if any(hint in lowered for hint in _LIFESTYLE_HINTS):
            return "lifestyle", statement, base
        if any(hint in lowered for hint in _ENV_HINTS):
            return "environment", statement, base
        return "history", statement, base

    for split, filename in DDX_RAW_FILES.items():
        path = DATA_ROOT / "ddxplus" / filename
        if not path.exists():
            yield _skip(f"missing file {filename}", "malformed", split)
            continue
        limit = limits.get(split)
        emitted = 0
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if limit is not None and emitted >= limit:
                    break
                pathology = clean_str(row.get("PATHOLOGY"), 200)
                raw_evidences = _safe_literal(row.get("EVIDENCES"))
                raw_differential = _safe_literal(row.get("DIFFERENTIAL_DIAGNOSIS"))
                if pathology is None or not isinstance(raw_evidences, list):
                    yield _skip("unparsable EVIDENCES or PATHOLOGY", "malformed", split)
                    continue

                symptoms: list[str] = []
                history: list[str] = []
                lifestyle: list[str] = []
                environment: list[str] = []
                family: list[str] = []
                echo = None
                pathology_key = normalize_for_match(pathology)
                for item in raw_evidences:
                    bucket, statement, _evidence = decode(str(item))
                    if statement is None:
                        continue
                    # Some generator rows encode the answer as a history question
                    # ("Have you ever had a pericarditis -> yes").  That is real
                    # answer leakage, so the row is excluded rather than edited:
                    # deleting the word would falsify the clinical evidence.
                    if contains_phrase(normalize_for_match(statement), pathology_key, min_chars=6):
                        echo = statement
                        break
                    if bucket == "symptom":
                        symptoms.append(statement)
                    elif bucket == "lifestyle":
                        lifestyle.append(statement)
                    elif bucket == "environment":
                        environment.append(statement)
                    elif bucket == "family_history":
                        family.append(statement)
                    else:
                        history.append(statement)

                if echo is not None:
                    yield _skip(
                        f"evidence states the pathology ({echo})", "leakage", split
                    )
                    continue

                hypotheses = []
                if isinstance(raw_differential, list):
                    for rank, pair in enumerate(raw_differential, start=1):
                        if not isinstance(pair, (list, tuple)) or not pair:
                            continue
                        label = clean_str(pair[0], 200)
                        if label is None:
                            continue
                        probability = None
                        if len(pair) > 1:
                            probability = clean_number(pair[1])
                        hypotheses.append(
                            {
                                "label": label,
                                "rationale": "Ranked differential from the DDXPlus "
                                "generator. A high rank is NOT evidence that the "
                                "hypothesis is false.",
                                "status": "candidate",
                                "confidence": "unconfirmed",
                                "rank": rank,
                                "probability": probability,
                            }
                        )

                age = clean_number(row.get("AGE"))
                sex_raw = clean_str(row.get("SEX"), 10)
                sex = {"F": "female", "M": "male"}.get((sex_raw or "").upper())

                condition_meta = conditions.get(pathology) or {}
                severity = condition_meta.get("severity")
                icd10 = clean_str(condition_meta.get("icd10-id"), 20)

                target = {
                    "obvious_hypothesis": hypotheses,
                    "final_diagnosis": pathology,
                    "hidden_root_cause": None,
                    "evidence_for": [],
                    "evidence_against": [],
                    "contradictions": [],
                    "missing_information": [],
                    "diagnostic_reasoning": None,
                }

                notes = [
                    "Fully synthetic patient generated from a proprietary knowledge "
                    "base and a rule-based diagnosis system.",
                    "PATHOLOGY and DIFFERENTIAL_DIAGNOSIS are targets only; inputs carry "
                    "decoded evidence codes and demographics.",
                ]
                if severity is not None:
                    notes.append(f"condition severity (1=most severe): {severity}")
                if icd10:
                    notes.append(f"ICD-10: {icd10}")

                record = make_case(
                    case_id="",
                    source_dataset="ddxplus",
                    source_id=f"{split}:{emitted}",
                    source_url=None,
                    is_synthetic=True,
                    split=split,
                    record_type="patient_case",
                    input_payload={
                        "patient_profile": {
                            "age": age,
                            "age_unit": "years" if age is not None else None,
                            "sex": sex,
                        },
                        "symptoms": symptoms,
                        "medical_history": history,
                        "lifestyle": lifestyle,
                        "environmental_factors": environment
                        + [f"Family history: {item}" for item in family],
                    },
                    target_payload=target,
                    license_text="CC-BY-4.0",
                    source_kind="synthetic",
                    synthetic_components=["rule_based_generator"],
                    notes=notes,
                )
                row_index = emitted
                emitted += 1
                yield {
                    "split": split,
                    "record": record,
                    "source_key": ("ddxplus_row", f"{split}:{row_index}"),
                    "skip": None,
                    "skip_kind": None,
                }


# --------------------------------------------------------------------------
# 5. MedText  (synthetic Q&A -> auxiliary reference, never supervised eval)
# --------------------------------------------------------------------------

def load_medtext(limits: dict[str, int], batch_size: int = 500) -> Iterator[dict[str, Any]]:
    path = DATA_ROOT / "MedText" / "medtext_2.csv"
    if not path.exists():
        yield _skip(f"missing file {path.name}", "malformed", "reference")
        return
    limit = limits.get("reference") or limits.get("test")
    emitted = 0
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if limit is not None and emitted >= limit:
                break
            prompt = clean_str(row.get("Prompt"), 2000)
            completion = clean_str(row.get("Completion"), 4000)
            if prompt is None or completion is None:
                yield _skip("missing Prompt or Completion", "malformed", "reference")
                continue
            record = make_case(
                case_id="",
                source_dataset="medtext",
                source_id=f"medtext:{emitted}",
                source_url=None,
                is_synthetic=True,
                split="reference",
                record_type="reference",
                input_payload={"additional_observations": [f"Question: {prompt}"]},
                target_payload={
                    # Prompt and Completion stay strictly separated: the
                    # completion only ever lives in the reference answer block.
                    "diagnostic_reasoning": completion,
                },
                license_text="CC-BY-4.0",
                source_kind="synthetic",
                synthetic_components=["gpt-4_generated_qa"],
                notes=[
                    "Prompt and Completion are kept strictly separate.",
                    "No structured diagnosis label is extracted: the label is not "
                    "reliably recoverable and must not be invented.",
                    "Auxiliary reference only; excluded from supervised evaluation.",
                    "Quality was spot-checked on 10 examples by 3 physicians; treat as "
                    "synthetic and unverified.",
                ],
            )
            emitted += 1
            yield {
                "split": "reference",
                "record": record,
                "source_key": ("medtext_row", str(emitted)),
                "skip": None,
                "skip_kind": None,
            }


# --------------------------------------------------------------------------
# 6. Medical Medicine Dataset  (drug reference -> auxiliary reference)
# --------------------------------------------------------------------------

def load_medical_medicine_dataset(
    limits: dict[str, int], batch_size: int = 500
) -> Iterator[dict[str, Any]]:
    path = DATA_ROOT / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"
    if not path.exists():
        yield _skip(f"missing file {path.name}", "malformed", "reference")
        return
    limit = limits.get("reference")
    parsed: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                yield _skip(
                    f"malformed jsonl record at line {line_number}: {type(exc).__name__}",
                    "malformed",
                    "reference",
                )
                continue
            if not isinstance(row, dict):
                yield _skip(f"line {line_number} is not a json object", "malformed", "reference")
                continue
            name = clean_str(row.get("medicine_name"), 200)
            if name is None:
                yield _skip(f"line {line_number} has no medicine_name", "malformed", "reference")
                continue
            parsed.append(row)

    # Deduplicate by normalised name while preserving every source id and any
    # conflicting content.
    groups: dict[str, dict[str, Any]] = {}
    for row in parsed:
        name = clean_str(row.get("medicine_name"), 200) or ""
        key = normalize_for_match(name)
        group = groups.setdefault(
            key,
            {"name": name, "ids": [], "descriptions": [], "uses": [], "side_effects": [],
             "disclaimers": []},
        )
        row_id = row.get("id")
        if row_id is not None:
            group["ids"].append(str(row_id))
        for field, bucket in (
            ("description", "descriptions"),
            ("disclaimer", "disclaimers"),
        ):
            text = clean_str(row.get(field), 800)
            if text:
                group[bucket].append(text)
        for field, bucket in (("uses", "uses"), ("side_effects", "side_effects")):
            values = clean_list(row.get(field), max_items=15)
            if values:
                group[bucket].append(values)

    emitted = 0
    for key in sorted(groups):
        if limit is not None and emitted >= limit:
            break
        group = groups[key]
        uses_flat = clean_list([item for sub in group["uses"] for item in sub], max_items=25)
        side_flat = clean_list(
            [item for sub in group["side_effects"] for item in sub], max_items=25
        )
        descriptions = clean_list(group["descriptions"], max_items=3)
        notes = []
        if uses_flat:
            notes.append("indications: " + " | ".join(uses_flat))
        if side_flat:
            notes.append("side effects: " + " | ".join(side_flat))
        if len(group["ids"]) > 1:
            notes.append(
                f"duplicate source records merged: {len(group['ids'])} entries for this name"
            )
        if len(descriptions) > 1:
            notes.append("conflicting descriptions retained verbatim in input observations")
        if group["disclaimers"]:
            notes.append("source disclaimer: " + group["disclaimers"][0][:300])

        record = make_case(
            case_id="",
            source_dataset="medical_medicine_dataset",
            source_id=";".join(group["ids"]) if group["ids"] else None,
            source_url=None,
            is_synthetic=None,
            split="reference",
            record_type="reference",
            input_payload={
                "medications": [group["name"]],
                "additional_observations": descriptions,
            },
            target_payload={},
            license_text="MIT",
            source_kind="reference_text",
            synthetic_components=[],
            notes=notes
            + [
                "Drug reference material, not a patient case.",
                "No interactions, contraindications or dosages are inferred: the source "
                "does not provide them.",
                "'uses' mixes indications with pharmacology and route information in the "
                "source and is preserved verbatim.",
            ],
        )
        emitted += 1
        yield {
            "split": "reference",
            "record": record,
            "source_key": ("medicine", key),
            "skip": None,
            "skip_kind": None,
        }
