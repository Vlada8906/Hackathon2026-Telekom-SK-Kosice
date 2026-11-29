#!/usr/bin/env python3
"""Build the Dr. House dataset for Hackathon 2026 (Telekom SK Kosice).

Goal of the corpus: teach a model to challenge the *obvious* first explanation
for a symptom cluster and surface the *hidden root cause* that lives in weekly
lifestyle/context (sleep, alcohol, hydration, renovation, environment) and in
medications/supplements.

Sources read from data/ (download via scripts/download_data.py):
  - ddxplus/                  train.csv / validate.csv + release_evidences.json
  - medcasereasoning/         data/train|val-*.parquet
  - augmented-clinical-notes/ augmented_notes_30K.jsonl
  - medical_medicine_dataset/ medical_medicine_dataset.jsonl
  - MedText/                  medtext_2.csv
  - diagnosisarena/           data/test-*.parquet   (EVAL ONLY, never train)

Outputs:
  data/dr_house_train.jsonl
  data/dr_house_val.jsonl
  data/dr_house_sample.jsonl   (compact ~25 rows, safe to commit)

Run from anywhere:  .venv/bin/python src/build_dr_house_dataset.py
"""

from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

SEED = 42
RNG = random.Random(SEED)

TRAIN_OUT = DATA_DIR / "dr_house_train.jsonl"
VAL_OUT = DATA_DIR / "dr_house_val.jsonl"
SAMPLE_OUT = DATA_DIR / "dr_house_sample.jsonl"
SAMPLE_SIZE = 25

# Per-source caps so no single dataset floods the corpus.
TRAIN_QUOTAS = {
    "ddxplus": 900,
    "medcasereasoning": 900,
    "augmented-clinical-notes": 500,
    "medical_medicine_dataset": 300,
    "MedText": 200,
}
VAL_QUOTAS = {
    "ddxplus": 400,
    "medcasereasoning": 250,
}
DDX_TRAIN_READ = 6000      # rows to read from the 670 MB train.csv
DDX_VAL_READ = 500
AUG_SCAN_LINES = 4000      # how many lines of the 30K jsonl to scan
DDX_PER_PATHOLOGY_CAP = 22

FIELDS = [
    "id",
    "source",
    "source_file",
    "split_policy",
    "example_type",
    "patient_presentation",
    "weekly_context_and_meds",
    "obvious_hypothesis",
    "hidden_root_cause",
    "contradictions_and_red_flags",
    "follow_up_questions",
    "clinical_reasoning",
]

DEFAULT_FOLLOW_UPS = [
    "What changed in the last 7 days - sleep, alcohol, hydration, diet, travel, or home/renovation work?",
    "Any new medications, OTC drugs, supplements - or anything you stopped taking - this week?",
]

MED_HINT = re.compile(
    r"\b(taking|treat(ed|ing)? with|prescribed|medication|supplement|vitamin|"
    r"alcohol|smoking|smokes|cigarette|drinks|daily|mg\b|pill|dose|overdose)\b",
    re.I,
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def clamp(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def clean(value: Any) -> str:
    """Normalise raw cell values; drop the pervasive 'None'/nan placeholder strings."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null", "n/a"}:
        return ""
    return text


def parse_maybe_literal(value: Any) -> Any:
    """CSV cells often hold stringified Python literals ('[[..]]', \"{'A': ..}\")."""
    if isinstance(value, (list, dict, tuple)):
        return value
    try:
        return ast.literal_eval(str(value))
    except Exception:
        return None


def parse_list(value: Any) -> list:
    out = parse_maybe_literal(value)
    if isinstance(out, (list, tuple)):
        return list(out)
    return re.findall(r"'([^']*)'", str(value)) if value is not None else []


def parse_dict(value: Any) -> dict:
    out = parse_maybe_literal(value)
    return out if isinstance(out, dict) else {}


def sentence_context(text: str, limit: int = 3) -> list[str]:
    """Pull the sentences that mention meds/lifestyle from free text."""
    hits = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if MED_HINT.search(s)]
    return hits[:limit]


def tokens(text: str) -> set[str]:
    return {t for t in re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split() if len(t) > 3}


def looks_confirmed(obvious: str, final: str) -> bool:
    """True when the first consideration actually matches the final diagnosis."""
    a, b = tokens(obvious), tokens(final)
    if not a or not b:
        return False
    if final.strip().lower() in (obvious or "").lower():
        return True
    # how much of the final diagnosis is echoed by the first consideration
    return len(b & a) / len(b) >= 0.6


def make_record(
    *,
    id: str,
    source: str,
    source_file: str,
    split_policy: str,
    example_type: str,
    patient_presentation: str,
    weekly_context_and_meds: str,
    obvious_hypothesis: str,
    hidden_root_cause: str,
    contradictions_and_red_flags: list[str],
    follow_up_questions: list[str],
    clinical_reasoning: str,
) -> dict:
    follow_ups = [f for f in follow_up_questions if f][:4] or list(DEFAULT_FOLLOW_UPS)
    return {
        "id": id,
        "source": source,
        "source_file": source_file,
        "split_policy": split_policy,
        "example_type": example_type,
        "patient_presentation": clamp(patient_presentation, 1500),
        "weekly_context_and_meds": clamp(weekly_context_and_meds, 800)
        or "Not explicitly provided in raw record.",
        "obvious_hypothesis": clamp(obvious_hypothesis, 500) or clamp(hidden_root_cause, 500) or "See clinical reasoning",
        "hidden_root_cause": clamp(hidden_root_cause, 500) or "See clinical reasoning",
        "contradictions_and_red_flags": [clamp(f, 300) for f in contradictions_and_red_flags[:5]],
        "follow_up_questions": [clamp(f, 220) for f in follow_ups],
        "clinical_reasoning": clamp(clinical_reasoning, 1500),
    }


def compact(record: dict) -> dict:
    """Shorter copy of a record for the Git-committed sample file."""
    out = dict(record)
    out["patient_presentation"] = clamp(record["patient_presentation"], 650)
    out["weekly_context_and_meds"] = clamp(record["weekly_context_and_meds"], 420)
    out["obvious_hypothesis"] = clamp(record["obvious_hypothesis"], 220)
    out["hidden_root_cause"] = clamp(record["hidden_root_cause"], 220)
    out["contradictions_and_red_flags"] = [clamp(f, 170) for f in record["contradictions_and_red_flags"][:3]]
    out["follow_up_questions"] = [clamp(f, 160) for f in record["follow_up_questions"][:3]]
    out["clinical_reasoning"] = clamp(record["clinical_reasoning"], 480)
    return out


# --------------------------------------------------------------------------- #
# Source 1: DDXplus - coded triage evidences, differential vs ground truth
# --------------------------------------------------------------------------- #
class DdxEvidenceMap:
    def __init__(self, path: Path):
        self.raw: dict[str, dict] = {}
        if path.exists():
            self.raw = json.loads(path.read_text(encoding="utf-8"))

    def decode(self, code: str) -> tuple[str, bool]:
        """Return (human sentence, is_antecedent) for one evidence code."""
        base = code.split("_@_", 1)[0]
        info = self.raw.get(base, {})
        question = info.get("question_en") or info.get("name") or base
        is_antecedent = bool(info.get("is_antecedent"))
        if "_@_" in code:
            raw_val = code.split("_@_", 1)[1]
            vm = info.get("value_meaning") or {}
            entry = vm.get(raw_val) if isinstance(vm, dict) else None
            label = entry.get("en", raw_val) if isinstance(entry, dict) else raw_val
            return f"{question} -> {label}", is_antecedent
        return f"{question} -> yes", is_antecedent


def normalize_ddx(row: dict, idx: int, evmap: DdxEvidenceMap, split: str, source_file: str) -> dict | None:
    codes = [str(c) for c in parse_list(row.get("EVIDENCES"))]
    decoded = [evmap.decode(c) for c in codes]
    antecedents = [text for text, ant in decoded if ant]
    symptoms = [text for text, ant in decoded if not ant]
    initial = evmap.decode(str(row.get("INITIAL_EVIDENCE") or ""))[0] if clean(row.get("INITIAL_EVIDENCE")) else ""

    diff = parse_list(row.get("DIFFERENTIAL_DIAGNOSIS"))
    diff_names = [str(d[0]) for d in diff if isinstance(d, (list, tuple)) and d]
    diff_probs = [float(d[1]) for d in diff if isinstance(d, (list, tuple)) and len(d) > 1]
    pathology = clean(row.get("PATHOLOGY"))
    if not pathology or not diff_names:
        return None

    rank = diff_names.index(pathology) + 1 if pathology in diff_names else None
    top = diff_names[0]
    mismatch = rank is not None and rank > 1

    age, sex = clean(row.get("AGE")), clean(row.get("SEX"))
    who = "man" if sex.upper() == "M" else "woman" if sex.upper() == "F" else "patient"
    presentation = f"A {age or '??'}-year-old {who} presents."
    if initial:
        presentation += f" Chief complaint: {initial.rstrip('.')}."
    if symptoms:
        presentation += " Triage findings: " + " ; ".join(symptoms[:8]) + "."

    context = "; ".join(antecedents[:5]) if antecedents else ""
    example_type = "differential_mismatch" if mismatch else "differential_confirmed"
    if mismatch:
        top_p = diff_probs[0] if diff_probs else None
        p_txt = f" (p={top_p:.2f})" if top_p is not None else ""
        contradictions = [
            f"Confirmed answer '{pathology}' ranks #{rank} of {len(diff_names)} in the differential, below top pick '{top}'{p_txt}",
            "Chief-complaint anchoring: the presenting evidence steers straight toward the top pick",
        ]
    else:
        contradictions = [
            f"Anchoring risk even when the top pick '{top}' is right: confirm antecedents and red flags before committing",
        ]
    if antecedents:
        contradictions.append("History/antecedent factors on file: " + "; ".join(antecedents[:3]))

    top3 = ", ".join(f"{n} ({p:.2f})" for n, p in zip(diff_names[:3], diff_probs[:3]))
    reasoning = (
        f"Differential with probabilities: {top3}. "
        + (
            f"Ground-truth pathology '{pathology}' sits at rank #{rank} - the obvious top pick is not the cause."
            if mismatch
            else f"Ground-truth pathology '{pathology}' is the top-ranked hypothesis."
        )
        + " Recreate the visit by asking the unasked triage questions below before settling on the chief complaint."
    )

    unused = [
        info.get("question_en") or base
        for base, info in evmap.raw.items()
        if base not in {c.split("_@_")[0] for c in codes} and (info.get("is_antecedent") or re.search(r"alcohol|smok|sleep|diet|exercis|drug|stress|travel|activit|occupat", (info.get("question_en") or "").lower()))
    ]
    fallback_unused = [info.get("question_en") or base for base, info in evmap.raw.items() if base not in {c.split("_@_")[0] for c in codes}]
    rng = random.Random(f"{SEED}-{idx}")
    if len(unused) >= 3:
        follow_ups = rng.sample(unused, 3)
    elif fallback_unused:
        follow_ups = rng.sample(fallback_unused, min(3, len(fallback_unused)))
    else:
        follow_ups = list(DEFAULT_FOLLOW_UPS)

    return make_record(
        id=f"ddxplus_{split}_{idx}",
        source="ddxplus",
        source_file=source_file,
        split_policy="train_or_val",
        example_type=example_type,
        patient_presentation=presentation,
        weekly_context_and_meds=context,
        obvious_hypothesis=top,
        hidden_root_cause=pathology,
        contradictions_and_red_flags=contradictions,
        follow_up_questions=follow_ups,
        clinical_reasoning=reasoning,
    )


def load_ddx(evmap: DdxEvidenceMap) -> tuple[list[dict], list[dict]]:
    train_rows: list[dict] = []
    val_rows: list[dict] = []

    train_csv = DATA_DIR / "ddxplus" / "train.csv"
    if train_csv.exists():
        df = pd.read_csv(train_csv, nrows=DDX_TRAIN_READ)
        bucket: dict[str, list[dict]] = {}
        for idx, row in enumerate(df.to_dict(orient="records")):
            rec = normalize_ddx(row, idx, evmap, "train", "ddxplus/train.csv")
            if rec:
                bucket.setdefault(rec["hidden_root_cause"], []).append(rec)
        # pass 1 takes mismatches (the House signal), pass 2 fills with confirmed tops
        per_cap = DDX_PER_PATHOLOGY_CAP
        for pass_mismatch in (True, False):
            for recs in bucket.values():
                room = per_cap - sum(1 for r in recs if r.get("_taken"))
                if room <= 0:
                    continue
                want = [r for r in recs if (r["example_type"] == "differential_mismatch") == pass_mismatch and not r.get("_taken")]
                RNG.shuffle(want)
                for r in want[:room]:
                    r["_taken"] = True
        train_rows = [r for recs in bucket.values() for r in recs if r.pop("_taken", None)]
        RNG.shuffle(train_rows)
        train_rows = train_rows[: TRAIN_QUOTAS["ddxplus"]]

    val_csv = DATA_DIR / "ddxplus" / "validate.csv"
    if val_csv.exists():
        df = pd.read_csv(val_csv, nrows=DDX_VAL_READ)
        for idx, row in enumerate(df.to_dict(orient="records")):
            rec = normalize_ddx(row, idx, evmap, "val", "ddxplus/validate.csv")
            if rec:
                val_rows.append(rec)
        val_rows = val_rows[: VAL_QUOTAS["ddxplus"]]

    return train_rows, val_rows


# --------------------------------------------------------------------------- #
# Source 2: MedCaseReasoning - first consideration vs final diagnosis
# --------------------------------------------------------------------------- #
def first_considered(reasoning: str) -> str:
    m = re.search(r"^\s*1[\.\)]\s*(.+?)(?=\n\s*2[\.\)]|\Z)", reasoning or "", re.S | re.M)
    if not m:
        return ""
    item = m.group(1).strip()
    # keep only the hypothesis phrase; drop the trailing supporting quote
    item = re.split(r"\s+[—–-]\s+|\s*“", item, maxsplit=1)[0].strip()
    return re.split(r"\s+was considered\b", item, maxsplit=1)[0].strip()


def normalize_medcase(row: dict, idx: int, split: str) -> dict | None:
    prompt = clean(row.get("case_prompt"))
    final = clean(row.get("final_diagnosis"))
    if not prompt or not final:
        return None
    reasoning = clean(row.get("diagnostic_reasoning"))
    obvious = first_considered(reasoning)
    mismatch = bool(obvious) and not looks_confirmed(obvious, final)

    ctx_sents = sentence_context(prompt)
    context = " ".join(ctx_sents) if ctx_sents else "No explicit medication/lifestyle context in case_prompt; see full case text."

    if mismatch:
        contradictions = [
            f"First consideration on record was '{obvious}', yet the confirmed diagnosis is '{final}'",
            "Premature closure: treatment failure or odd details were explained away instead of re-tested",
        ]
    else:
        contradictions = ["First consideration matched the final diagnosis - still verify with the tests below"]

    return make_record(
        id=f"medcasereasoning_{split}_{idx}",
        source="medcasereasoning",
        source_file=f"medcasereasoning/data/{split}-00000-of-00001.parquet",
        split_policy="train_or_val",
        example_type="reasoning_mismatch" if mismatch else "reasoning_confirmed",
        patient_presentation=prompt,
        weekly_context_and_meds=context,
        obvious_hypothesis=obvious or "First working diagnosis from the case narrative",
        hidden_root_cause=final,
        contradictions_and_red_flags=contradictions,
        follow_up_questions=list(DEFAULT_FOLLOW_UPS),
        clinical_reasoning=reasoning or f"Confirmed diagnosis: {final}.",
    )


def load_medcase() -> tuple[list[dict], list[dict]]:
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    specs = (("train", TRAIN_QUOTAS["medcasereasoning"], train_rows), ("val", VAL_QUOTAS["medcasereasoning"], val_rows))
    for split, quota, out_rows in specs:
        path = DATA_DIR / "medcasereasoning" / "data" / f"{split}-00000-of-00001.parquet"
        if not path.exists():
            continue
        cols = ["case_prompt", "diagnostic_reasoning", "final_diagnosis"]
        df = pd.read_parquet(path, columns=cols)
        rows = df.to_dict(orient="records")
        RNG.shuffle(rows)
        for idx, row in enumerate(rows):
            if len(out_rows) >= quota:
                break
            rec = normalize_medcase(row, idx, split)
            if rec:
                out_rows.append(rec)
    return train_rows, val_rows


# --------------------------------------------------------------------------- #
# Source 3: Augmented clinical notes - structured lifestyle/treatment context
# --------------------------------------------------------------------------- #
def summary_records(value: Any) -> list[dict]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    return []


def hidden_condition_from_summary(summary: dict) -> str:
    for test in summary_records(summary.get("diagnosis tests")):
        cond = clean(test.get("condition"))
        if cond:
            return cond
    for treat in summary_records(summary.get("treatments")):
        cond = clean(treat.get("related condition"))
        if cond:
            return cond
    return ""


def context_from_summary(summary: dict) -> tuple[str, list[str]]:
    pi = summary.get("patient information") or {}
    pmh = summary.get("patient medical history") or {}
    parts: list[str] = []
    for key in ("occupation", "socio economic context", "recent travels"):
        v = clean(pi.get(key))
        if v:
            parts.append(f"{key}: {v}")
    for key in ("alcohol consumption", "smoking status", "drug usage", "exercise frequency", "nutrition", "allergies"):
        v = clean(pmh.get(key))
        if v:
            parts.append(f"{key}: {v}")
    for treat in summary_records(summary.get("treatments")):
        name = clean(treat.get("name"))
        if not name:
            continue
        dose = clean(treat.get("dosage"))
        freq = clean(treat.get("frequency"))
        cond = clean(treat.get("related condition"))
        parts.append(f"medication: {name}" + (f" {dose}" if dose else "") + (f", {freq}" if freq else "") + (f" (for {cond})" if cond else ""))
    flags = [p for p in parts if any(k in p for k in ("alcohol", "smoking", "drug usage", "nutrition", "exercise"))]
    return "; ".join(parts[:6]), flags


def load_augmented() -> tuple[list[dict], int]:
    path = DATA_DIR / "augmented-clinical-notes" / "augmented_notes_30K.jsonl"
    rows: list[dict] = []
    skipped = 0
    if not path.exists():
        return rows, skipped
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if len(rows) >= TRAIN_QUOTAS["augmented-clinical-notes"] or idx >= AUG_SCAN_LINES:
                break
            try:
                raw = json.loads(line)
            except Exception:
                skipped += 1
                continue
            try:
                summary = json.loads(raw["summary"])
                if not isinstance(summary, dict):
                    raise ValueError("summary is not an object")
            except Exception:
                skipped += 1
                continue
            hidden = hidden_condition_from_summary(summary)
            note = clean(raw.get("note")) or clean(raw.get("full_note"))
            if not hidden or not note:
                skipped += 1
                continue

            visit = clean(summary.get("visit motivation")) or "unclear presenting complaint"
            symptoms = summary_records(summary.get("symptoms"))
            symptom_bits = [clean(s.get("name of symptom")) for s in symptoms][:3]
            presentation = note + (f" | Recorded symptoms: {'; '.join(b for b in symptom_bits if b)}" if any(symptom_bits) else "")
            context, lifestyle_flags = context_from_summary(summary)

            contradictions = [f"Presenting complaint alone suggests: {visit}"]
            contradictions.extend(lifestyle_flags[:2])
            if hidden:
                contradictions.append(f"Structured summary ties the episode to: {hidden}")

            rows.append(
                make_record(
                    id=f"augmentednotes_{idx}",
                    source="augmented-clinical-notes",
                    source_file="augmented-clinical-notes/augmented_notes_30K.jsonl",
                    split_policy="train_or_val",
                    example_type="context_extracted" if context else "clinical_note",
                    patient_presentation=presentation,
                    weekly_context_and_meds=context,
                    obvious_hypothesis=f"Surface read of the visit motivation: {visit}",
                    hidden_root_cause=hidden,
                    contradictions_and_red_flags=contradictions,
                    follow_up_questions=list(DEFAULT_FOLLOW_UPS),
                    clinical_reasoning=f"Structured summary links the visit to '{hidden}'. Re-check lifestyle/medication fields before locking the first impression.",
                )
            )
    return rows, skipped


# --------------------------------------------------------------------------- #
# Source 4: Medical medicine dataset - medication masking examples
# --------------------------------------------------------------------------- #
def load_medicine() -> list[dict]:
    path = DATA_DIR / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        raw_rows = []
        for line in fh:
            if not line.strip():
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 1/700 lines is malformed (unescaped quotes in '"Off" episodes')
    RNG.shuffle(raw_rows)
    for idx, row in enumerate(raw_rows):
        if len(rows) >= TRAIN_QUOTAS["medical_medicine_dataset"]:
            break
        name = clean(row.get("medicine_name"))
        uses = [clean(u) for u in parse_list(row.get("uses")) if clean(u)]
        effects = [clean(e) for e in parse_list(row.get("side_effects")) if clean(e)]
        if not name or not uses or not effects:
            continue
        rows.append(
            make_record(
                id=f"medicine_{idx}",
                source="medical_medicine_dataset",
                source_file="medical_medicine_dataset/medical_medicine_dataset.jsonl",
                split_policy="train_or_val",
                example_type="medication_masking",
                patient_presentation=(
                    f"Patient has been taking {name} (indication: {', '.join(uses[:3])}). "
                    f"Now complains of: {'; '.join(effects[:4])}."
                ),
                weekly_context_and_meds=f"Active medication: {name}, taken for {uses[0]}. No dose change reported yet.",
                obvious_hypothesis=f"'It's just the {uses[0]} acting up' - escalate or switch the treatment for the original condition",
                hidden_root_cause=f"Adverse drug effect of {name}: {'; '.join(effects[:3])}",
                contradictions_and_red_flags=[
                    f"Complaints match the documented side-effect profile of {name}",
                    "Onset tracks the medication, not the natural course of the treated disease",
                ],
                follow_up_questions=[
                    f"When did you start {name}, at what dose, and has anything else changed (OTC drugs, alcohol, supplements)?",
                    "Did these complaints exist before the medication was started?",
                ],
                clinical_reasoning=(
                    f"Before adding therapy for {uses[0]}, correlate symptom onset with {name} initiation and review its side-effect profile "
                    f"({' / '.join(effects[:3])}). Consider dose adjustment, substitution or deprescribing first."
                ),
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# Source 5: MedText - prompt/completion with medication-lifestyle prompts
# --------------------------------------------------------------------------- #
def load_medtext() -> list[dict]:
    path = DATA_DIR / "MedText" / "medtext_2.csv"
    rows: list[dict] = []
    if not path.exists():
        return rows
    df = pd.read_csv(path)
    records = df.to_dict(orient="records")
    RNG.shuffle(records)
    # rows whose Prompt mentions meds/lifestyle are the House signal - take those first
    records.sort(key=lambda r: 0 if MED_HINT.search(str(r.get("Prompt") or "")) else 1)
    for idx, row in enumerate(records):
        if len(rows) >= TRAIN_QUOTAS["MedText"]:
            break
        prompt = clean(row.get("Prompt"))
        completion = clean(row.get("Completion"))
        if not prompt or not completion:
            continue
        first_sentence = re.split(r"(?<=[.!?])\s+", completion)[0]
        ctx_sents = sentence_context(prompt)
        has_ctx = bool(ctx_sents)
        rows.append(
            make_record(
                id=f"medtext_{idx}",
                source="MedText",
                source_file="MedText/medtext_2.csv",
                split_policy="train_or_val",
                example_type="medication_context" if has_ctx else "clinical_qa",
                patient_presentation=prompt,
                weekly_context_and_meds=" ".join(ctx_sents) if has_ctx else "No explicit medication/lifestyle context in the prompt.",
                obvious_hypothesis=(
                    "Blame the treated condition: attribute every new complaint to a flare of the primary disease"
                    if has_ctx
                    else first_sentence
                ),
                hidden_root_cause=first_sentence,
                contradictions_and_red_flags=(
                    ["Prompt explicitly mentions a medication/supplement/lifestyle factor tied to the onset"]
                    if has_ctx
                    else ["Standard presentation - confirm the obvious diagnosis with the suggested workup"]
                ),
                follow_up_questions=list(DEFAULT_FOLLOW_UPS),
                clinical_reasoning=completion,
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# Source 6: DiagnosisArena - EVAL ONLY multiple-choice cases
# --------------------------------------------------------------------------- #
def load_diagnosisarena() -> list[dict]:
    path = DATA_DIR / "diagnosisarena" / "data" / "test-00000-of-00001.parquet"
    rows: list[dict] = []
    if not path.exists():
        return rows
    df = pd.read_parquet(path)
    for idx, row in enumerate(df.to_dict(orient="records")):
        case_info = clean(row.get("Case Information"))
        final = clean(row.get("Final Diagnosis"))
        if not case_info or not final:
            continue
        exam = clean(row.get("Physical Examination"))
        tests = clean(row.get("Diagnostic Tests"))
        options = parse_dict(row.get("Options"))
        right = clean(row.get("Right Option"))
        option_txt = "; ".join(f"{k}={v}" for k, v in sorted(options.items())) if options else "n/a"
        rows.append(
            make_record(
                id=f"diagnosisarena_{idx}",
                source="diagnosisarena",
                source_file="diagnosisarena/data/test-00000-of-00001.parquet",
                split_policy="eval_only",
                example_type="mcq_eval",
                patient_presentation=(case_info + (" | " + exam if exam else ""))[:1500],
                weekly_context_and_meds="Evaluation case: no lifestyle/medication field is provided; quiz the model on follow-up questions instead.",
                obvious_hypothesis=f"Best guess from the case narrative alone (MCQ options: {option_txt})",
                hidden_root_cause=f"{right}: {final}" if right else final,
                contradictions_and_red_flags=[
                    "Distractor options share the surface features of the narrative; only the full workup separates them",
                ],
                follow_up_questions=[
                    "Which single test would most efficiently separate the leading options?",
                    *DEFAULT_FOLLOW_UPS,
                ],
                clinical_reasoning=tests or f"Confirmed answer: {final}.",
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# Curated flagship examples (incl. the two required scenarios)
# --------------------------------------------------------------------------- #
def curated_examples() -> list[dict]:
    raw = [
        {
            "patient_presentation": "34-year-old presents with persistent tachycardia (HR 112), blurred vision, abdominal cramps, and fatigue over 5 days.",
            "weekly_context_and_meds": "Spent the past 10 days sanding and stripping pre-1970s peeling paint in an unventilated apartment without a respirator; takes no regular cardiac meds.",
            "obvious_hypothesis": "Viral myocarditis or primary supraventricular arrhythmia",
            "hidden_root_cause": "Acute-on-subacute heavy-metal (lead) toxicity from inhaling old lead-based paint dust during home renovation",
            "contradictions_and_red_flags": [
                "No fever or upper respiratory prodrome typical of viral illness",
                "Concurrent neurological (blurred vision) and GI (cramps) symptoms point to a systemic toxin exposure",
            ],
            "follow_up_questions": [
                "Have you been renovating an older building or sanding old paint without a P100 mask?",
                "Are you experiencing metallic taste, constipation, or tingling in your fingers?",
            ],
            "clinical_reasoning": "Tachycardia and blurred vision look like a cardiac or viral issue in isolation, but the weekly environmental history reveals unventilated old-paint stripping. Order venous blood lead level (BLL) and CBC with peripheral smear (basophilic stippling).",
        },
        {
            "patient_presentation": "26-year-old complains of sore throat, dry cough, throbbing headache, and severe fatigue since morning.",
            "weekly_context_and_meds": "Stayed out until 3:00 AM drinking 7+ alcoholic drinks in a loud bar, shouted over music for hours, slept 3.5 hours, drank almost no water.",
            "obvious_hypothesis": "Streptococcal pharyngitis or acute viral URI",
            "hidden_root_cause": "Severe dehydration, acute sleep deprivation, alcohol-induced headache, and mechanical vocal-cord strain",
            "contradictions_and_red_flags": [
                "Afebrile, no tonsillar exudates, no cervical lymphadenopathy (Centor score low)",
                "Symptom onset aligns exactly with the late-night alcohol and vocal overuse",
            ],
            "follow_up_questions": [
                "How much sleep and water did you get in the last 24 hours?",
                "Were you shouting in a loud environment or drinking alcohol late last night?",
            ],
            "clinical_reasoning": "Prescribing antibiotics for presumed strep is the false-positive trap. The lifestyle timeline fully explains mucosal dryness, vocal strain, and dehydration headache. Oral rehydration, voice rest, reassess only if fever develops.",
        },
        {
            "patient_presentation": "58-year-old presents with dizziness upon standing, muscle weakness, and intermittent confusion.",
            "weekly_context_and_meds": "Started a strict low-carb diet and heavy sauna sessions this week while taking hydrochlorothiazide and lisinopril for hypertension.",
            "obvious_hypothesis": "Transient ischemic attack (TIA) or early neurodegenerative decline",
            "hidden_root_cause": "Medication-amplified volume depletion and hyponatremia/hypokalemia from thiazide diuretic + sauna dehydration",
            "contradictions_and_red_flags": [
                "Symptoms are orthostatic and diffuse rather than focal neurological deficits",
                "Recent heat/sweat loss combined with diuretic therapy",
            ],
            "follow_up_questions": [
                "Did you recently change fluids, diet, or heat exposure while on your blood pressure pills?",
                "Do the dizzy spells happen specifically when standing up?",
            ],
            "clinical_reasoning": "Check orthostatic vitals and a basic metabolic panel (Na+, K+, creatinine) before escalating to an expensive neuro workup.",
        },
        {
            "patient_presentation": "29-year-old software engineer with palpitations, tremor, insomnia, and chest tightness for 4 days.",
            "weekly_context_and_meds": "Hackathon week: 4 energy drinks daily (~650 mg caffeine), pseudoephedrine OTC cold tablets, and 4 hours of sleep per night.",
            "obvious_hypothesis": "Generalized anxiety disorder / panic attacks or hyperthyroidism",
            "hidden_root_cause": "Sympathomimetic overload from stacking high-dose caffeine with OTC pseudoephedrine and sleep deprivation",
            "contradictions_and_red_flags": [
                "No prior psychiatric history or chronic weight loss/heat intolerance",
                "Clear temporal link to OTC decongestant + energy drink stacking",
            ],
            "follow_up_questions": [
                "How many caffeinated drinks or pre-workout/energy products have you had daily this week?",
                "Are you taking any OTC cold or sinus medications containing pseudoephedrine or phenylephrine?",
            ],
            "clinical_reasoning": "Combined alpha/beta adrenergic stimulation mimics panic disorder and thyrotoxicosis. Stop the decongestant and caffeine, check ECG to rule out arrhythmia, reassess in 48 hours.",
        },
        {
            "patient_presentation": "47-year-old non-smoker with 3 weeks of persistent dry night-time cough, treated twice for 'post-viral bronchitis' without benefit.",
            "weekly_context_and_meds": "Started lisinopril 6 weeks ago after a hypertension diagnosis; cough is worse when lying flat; no fever, no sputum.",
            "obvious_hypothesis": "Post-viral bronchitis or new-onset cough-variant asthma",
            "hidden_root_cause": "ACE-inhibitor (lisinopril) induced dry cough - bradykinin-mediated airway irritation",
            "contradictions_and_red_flags": [
                "Two antibiotic courses changed nothing - infection was never the frame",
                "Cough onset follows the new antihypertensive, not any respiratory illness",
            ],
            "follow_up_questions": [
                "Which new medications were started in the last 2 months, and did the cough begin after that?",
                "Is the cough dry, nocturnal, and worse lying down, without fever or sputum?",
            ],
            "clinical_reasoning": "Stop the ARB/ACE-i trial: switch lisinopril to an ARB or another class and recheck in 2 weeks before any asthma workup. Bronchoscopy/CT would be the expensive wrong turn.",
        },
        {
            "patient_presentation": "Whole family presents across one week with dull headaches, nausea, and unusual tiredness; the dog is lethargic too.",
            "weekly_context_and_meds": "First cold snap of the season; the gas furnace was switched on and the flue has not been inspected since renovation sealed the windows tighter.",
            "obvious_hypothesis": "Viral illness 'going around the school/workplace' (flu-like wave)",
            "hidden_root_cause": "Chronic low-level carbon monoxide exposure from a blocked/poorly vented furnace flue",
            "contradictions_and_red_flags": [
                "No fever, no rhinorrhea; symptoms improve outdoors or away from home and worsen overnight",
                "Multiple household members AND the pet are affected simultaneously - infections do not hit the dog",
            ],
            "follow_up_questions": [
                "Do symptoms improve when you leave the house and return when you come back?",
                "When was the heating system/flue last serviced, and is there a CO alarm in the home?",
            ],
            "clinical_reasoning": "Check carboxyhemoglobin (CO-oximetry or venous COHb) and send someone to inspect the heating system before labelling this a viral cluster. Hyperbaric O2 if COHb is high or neurological signs.",
        },
        {
            "patient_presentation": "71-year-old on chronic warfarin (mechanical mitral valve) reports bleeding gums, one large bruise, and dark stools for 3 days.",
            "weekly_context_and_meds": "Started a 'detox' month of daily green smoothies (kale/spinach), and takes OTC ibuprofen daily for knee pain; missed one INR check.",
            "obvious_hypothesis": "Dental gingivitis plus benign bruising of older age; treat gums, ignore the rest",
            "hidden_root_cause": "Warfarin destabilisation: vitamin K intake swings from green-smoothie 'detox' + NSAID-induced gastric bleeding on anticoagulation",
            "contradictions_and_red_flags": [
                "Melena plus gum bleeding in an anticoagulated patient is a bleeding event, not a dental issue",
                "Diet change and NSAID use both alter INR control and mucosal bleeding risk",
            ],
            "follow_up_questions": [
                "Any big changes in leafy-greens/vitamin K foods, supplements, or OTC painkillers this month?",
                "When was the last INR, and what was it?",
            ],
            "clinical_reasoning": "Urgent INR, CBC, and faecal occult blood; hold ibuprofen, stabilise vitamin K intake, GI evaluation for the melena. Gingivitis is the decoy.",
        },
        {
            "patient_presentation": "31-year-old with 2 months of morning cough, wheeze, and 'recurrent chest infections' since moving flats; inhalers help only partially.",
            "weekly_context_and_meds": "Renovation in the flat above left a damp, unheated bedroom with visible condensation on the window every morning; symptoms are worst at home, clear on holiday.",
            "obvious_hypothesis": "New-onset adult asthma or a string of viral chest infections",
            "hidden_root_cause": "Damp/mould (Aspergillus/Penicillium) exposure in the bedroom driving hypersensitivity and airway irritation",
            "contradictions_and_red_flags": [
                "Symptoms track the home environment, not seasons or sick contacts",
                "Partial inhaler response and resolution away from home argue against pure intrinsic asthma",
            ],
            "follow_up_questions": [
                "Is there damp, mould, or condensation in the bedroom? Do symptoms ease when you travel?",
                "Was there recent renovation or water damage in the building?",
            ],
            "clinical_reasoning": "Assess the home (moisture, visible mould), consider total IgE/Aspergillus sensitisation, treat the environment (dry, heat, remediate) before stacking asthma therapy.",
        },
    ]
    out = []
    for i, ex in enumerate(raw, start=1):
        out.append(
            make_record(
                id=f"curated_house_{i:02d}",
                source="curated_dr_house",
                source_file="src/build_dr_house_dataset.py (curated)",
                split_policy="train_or_val",
                example_type="curated_house_scenario",
                follow_up_questions=list(ex["follow_up_questions"]),
                **{k: ex[k] for k in ("patient_presentation", "weekly_context_and_meds", "obvious_hypothesis", "hidden_root_cause", "contradictions_and_red_flags", "clinical_reasoning")},
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")


def source_counts(rows: list[dict]) -> Counter:
    return Counter(r["source"] for r in rows)


def main() -> None:
    print("=" * 72)
    print("DR. HOUSE DATASET BUILDER (Hackathon 2026 - Telekom SK Kosice)")
    print("=" * 72)

    evmap = DdxEvidenceMap(DATA_DIR / "ddxplus" / "release_evidences.json")

    print("\n=== 1. READING SOURCES ===")
    ddx_train, ddx_val = load_ddx(evmap)
    print(f"- ddxplus                  : train={len(ddx_train)} val={len(ddx_val)} (differential vs PATHOLOGY, evidence codes decoded)")

    mc_train, mc_val = load_medcase()
    print(f"- medcasereasoning         : train={len(mc_train)} val={len(mc_val)} (first consideration vs final diagnosis)")

    aug_rows, aug_skipped = load_augmented()
    print(f"- augmented-clinical-notes : train={len(aug_rows)} (skipped {aug_skipped} rows: unparseable summary JSON or no diagnosis field)")

    med_rows = load_medicine()
    print(f"- medical_medicine_dataset : train={len(med_rows)} (side-effect masking examples)")

    mt_rows = load_medtext()
    print(f"- MedText                  : train={len(mt_rows)} (medication/lifestyle prompt-completion)")

    arena_rows = load_diagnosisarena()
    print(f"- diagnosisarena           : val={len(arena_rows)} (EVAL ONLY per dataset README)")

    curated = curated_examples()
    print(f"- curated_dr_house         : train={len(curated)} (flagship scenarios incl. lead-paint renovation & late-night lifestyle)")

    train_rows = curated + ddx_train + mc_train + aug_rows + med_rows + mt_rows
    val_rows = ddx_val + mc_val + arena_rows
    RNG.shuffle(train_rows)
    RNG.shuffle(val_rows)

    # ---- sample: curated + a deterministic spread across sources ----
    sample = list(curated)
    by_source: dict[str, list[dict]] = {}
    for r in train_rows:
        by_source.setdefault(r["source"], []).append(r)
    for source in ("ddxplus", "medcasereasoning", "augmented-clinical-notes", "medical_medicine_dataset", "MedText"):
        sample.extend(by_source.get(source, [])[:3])
    sample.extend(val_rows[:2])
    sample_ids = {r["id"] for r in sample}
    fill_pool = [r for r in train_rows if r["id"] not in sample_ids]
    while len(sample) < SAMPLE_SIZE and fill_pool:
        sample.append(fill_pool.pop(0))
    sample = sample[:SAMPLE_SIZE]
    RNG.shuffle(sample)

    write_jsonl(TRAIN_OUT, train_rows)
    write_jsonl(VAL_OUT, val_rows)
    write_jsonl(SAMPLE_OUT, [compact(r) for r in sample])

    print("\n=== 2. OUTPUT STATISTICS ===")
    print(f"train : {len(train_rows):>5} rows -> {TRAIN_OUT.relative_to(ROOT)}  ({TRAIN_OUT.stat().st_size/1e6:.1f} MB)")
    print(f"        {dict(source_counts(train_rows))}")
    print(f"val   : {len(val_rows):>5} rows -> {VAL_OUT.relative_to(ROOT)}  ({VAL_OUT.stat().st_size/1e6:.1f} MB)")
    print(f"        {dict(source_counts(val_rows))}")
    print(f"sample: {len(sample):>5} rows -> {SAMPLE_OUT.relative_to(ROOT)}  ({SAMPLE_OUT.stat().st_size/1e3:.0f} KB, safe to commit)")
    print(f"fields: {FIELDS}")
    print(f"example types (train): {dict(Counter(r['example_type'] for r in train_rows))}")
    print(f"example types (val)  : {dict(Counter(r['example_type'] for r in val_rows))}")

    print("\n=== 3. TWO FULL EXAMPLE RECORDS ===")
    pick = [sample[0]]
    mismatch = next((r for r in sample if r["example_type"] == "differential_mismatch"), None)
    if mismatch and mismatch["id"] != pick[0]["id"]:
        pick.append(mismatch)
    if len(pick) < 2:
        pick = sample[:2]
    for i, ex in enumerate(pick[:2], start=1):
        print(f"\n--- Example {i} ({ex['source']} / {ex['example_type']}) ---")
        print(json.dumps({k: ex[k] for k in FIELDS}, indent=2, ensure_ascii=False))

    print("\n=== SCHEMA QUIRKS HANDLED ===")
    print("- ddxplus: stringified list/dict cells; evidence codes need release_evidences.json; split codes on '_@_' (not '@_');")
    print("  PATHOLOGY is NOT always the top-1 differential (~26% of rows rank lower) - that gap is the House signal;")
    print("  antecedent evidences are used as lifestyle/history context.")
    print("- augmented-clinical-notes: 'summary' is a JSON *string* and ~1/3 of rows fail to parse (skipped); values use")
    print("  'None' placeholder strings; 'treatments' is sometimes a plain dict instead of a list; notes contain typos ('A a sixteen...').")
    print("- medcasereasoning: same cases stored 3x (csv/pqt/parquet) - only parquet train/val splits are read; diagnostic_reasoning")
    print("  is a numbered list whose item 1 is the 'first/obvious' consideration; giant unused 'text' column is not loaded.")
    print("- diagnosisarena: 'Options' is a stringified dict; EVAL ONLY - never mixed into training.")
    print("- medical_medicine_dataset: uses/side_effects are JSON lists; 1/700 lines is malformed (unescaped quotes in '\"Off\" episodes') and is skipped; 'disclaimer' boilerplate is dropped.")
    print("- MedText: no labels - the diagnosis is recovered from the first sentence of 'Completion'; only ~6% of rows mention meds/lifestyle.")


if __name__ == "__main__":
    main()
