"""DDXPlus loader.

DDXPlus stores everything as codes (`E_54_@_V_161`). The codebook in
`release_evidences.json` maps those to English questions and value meanings,
which is what makes the synthetic data usable as readable clinical text.
"""

from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from drhouse.config import DDXPLUS_DIR


@dataclass
class DDXCase:
    """One synthetic patient rendered as readable clinical text."""

    age: int
    sex: str
    pathology: str
    evidences: list[str]
    initial_evidence: str
    differential: list[tuple[str, float]]
    raw_evidences: str = ""
    narrative: str = ""
    #: Top-1 of the ground-truth differential, i.e. the "obvious" answer.
    obvious: str = ""
    #: True when the obvious answer is wrong — the contrast the demo needs.
    is_trap: bool = False
    meta: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def evidences() -> dict:
    with open(DDXPLUS_DIR / "release_evidences.json", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def conditions() -> dict:
    with open(DDXPLUS_DIR / "release_conditions.json", encoding="utf-8") as f:
        return json.load(f)


def _value_en(ev_code: str, value_code: str) -> str:
    """Translate `V_161` to its English meaning for this evidence."""
    ev = evidences().get(ev_code) or {}
    meaning = (ev.get("value_meaning") or {}).get(value_code) or {}
    text = meaning.get("en") or value_code
    # DDXPlus encodes presence/absence as bare Y/N; spell them out.
    normalised = text.strip().lower()
    if normalised == "n":
        return "absent"
    if normalised == "y":
        return "present"
    return text


def render_evidence(raw: str) -> str:
    """Render one raw evidence token as English prose.

    `E_91`                  -> "Do you have a fever...?"  -> "fever"
    `E_54_@_V_161`          -> "pain: chest"
    Unknown codes fall back to the raw token so nothing is silently lost.
    """
    if "_@_" in raw:
        ev_code, value_code = raw.split("_@_", 1)
        ev = evidences().get(ev_code) or {}
        label = _group_label(ev)
        return f"{label}: {_value_en(ev_code, value_code)}"

    ev = evidences().get(raw) or {}
    return _group_label(ev)


def _group_label(ev: dict) -> str:
    """Short human label for an evidence, derived from its English question."""
    question = (ev.get("question_en") or "").strip()
    if not question:
        return ev.get("name") or "unknown"

    cleaned = re.sub(r"\([^)]*\)", " ", question)  # drop parentheticals
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Strip interrogative scaffolding so only the clinical concept remains.
    cleaned = re.sub(r"^(do|did|does|are|is|have|has|was|were|can|could)\s+(you|there|he|she|it|the patient)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^(do|did|does|are|is|have|has|was|were|can|could)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*\b(you|your)\b\s*", " ", cleaned, flags=re.I)
    cleaned = cleaned.strip().rstrip("?:").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    if not cleaned:
        return ev.get("name") or "unknown"
    return cleaned[0].lower() + cleaned[1:]


def _split_evidences(raw: str) -> tuple[list[str], list[str]]:
    """Split raw evidences into (antecedents, symptoms), both rendered."""
    try:
        codes = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        codes = []

    antecedents: list[str] = []
    symptoms: list[str] = []
    for code in codes:
        base = code.split("_@_", 1)[0]
        ev = evidences().get(base) or {}
        target = antecedents if ev.get("is_antecedent") else symptoms
        text = render_evidence(code)
        if text not in target:
            target.append(text)
    return antecedents, symptoms


def _split_differential(raw: str) -> list[tuple[str, float]]:
    try:
        pairs = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    out: list[tuple[str, float]] = []
    for item in pairs:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                out.append((str(item[0]), float(item[1])))
            except (TypeError, ValueError):
                continue
    return out


#: Meta-descriptors that add noise without clinical signal in a short vignette.
_NOISE_LABELS = re.compile(
    r"characteri[sz]e|intense|precisel|radiate|how fast|what else|anything else|"
    r"other symptom|frequency|duration of the pain|where is|what color",
    re.I,
)
_BARE_NUMBER = re.compile(r"^[\d.]+$")

#: Fragments left behind when an interrogative stem is stripped imperfectly.
#: DDXPlus questions are machine-templated, so some strip cleanly ("a fever")
#: and others leave "noticed any new fatigue..." which is not a clinical finding.
_QUESTION_RESIDUE = re.compile(
    r"^(noticed|notice|had|have|has|been|felt|feel|experienced|experience|ever|"
    r"any|lived|live|used|use|were|was|taken|took|undergone|received|"
    r"do|does|did|is|are|was|were|still|currently)\b",
    re.I,
)

_SEX = {"M": "male", "F": "female"}


def _quality_ok(rendered: str) -> bool:
    """Reject renders that read as questionnaire artefacts, not findings."""
    if not rendered or "?" in rendered:
        return False
    if _NOISE_LABELS.search(rendered):
        return False

    tail = rendered.rsplit(":", 1)[-1].strip()
    if _BARE_NUMBER.match(tail):
        return False

    # `label: value` — both halves must be meaningful.
    label = rendered.split(":", 1)[0].strip()
    if len(label.split()) > 9:
        return False
    if _QUESTION_RESIDUE.match(label):
        return False
    return True


def _clean(rendered: str) -> str:
    """Tidy a surviving render for list display."""
    text = re.sub(r"\s+", " ", rendered).strip()
    return text[0].lower() + text[1:] if text else text


def _is_noise(rendered: str) -> bool:
    """Drop pain-scaling / questionnaire artefacts from the narrative."""
    if _NOISE_LABELS.search(rendered):
        return True
    tail = rendered.rsplit(":", 1)[-1].strip()
    return bool(_BARE_NUMBER.match(tail))



def build_narrative(case: DDXCase) -> str:
    """Compose a structured intake vignette from the coded fields.

    Rendered as labelled sections rather than free prose: the DDXPlus question
    texts do not grammatically compose ("presents with had increased
    sweating"), while `label: value` lines read cleanly and stay faithful.
    """
    antecedents, symptoms = _split_evidences(case.raw_evidences)
    primary = render_evidence(case.initial_evidence)
    others = [_clean(s) for s in symptoms if s != primary and _quality_ok(s)]
    history = [_clean(a) for a in antecedents if _quality_ok(a)]

    head = (
        f"Patient: {case.age}-year-old {_SEX.get(case.sex, 'adult')}.\n"
        f"Presenting complaint: {primary}."
    )
    blocks = [head]
    if others:
        blocks.append("Additional symptoms:\n" + "\n".join(f"- {s}" for s in others))
    if history:
        blocks.append("Medical history / risk factors:\n" + "\n".join(f"- {a}" for a in history))
    return "\n\n".join(blocks)


def iter_cases(
    split: str = "train",
    limit: int | None = None,
    traps_only: bool = False,
    min_differential: int = 2,
) -> Iterator[DDXCase]:
    """Yield DDXPlus cases, optionally only the diagnostic-contrast ones.

    `traps_only` keeps rows where the top-1 differential is *not* the true
    pathology. Those are exactly the "obvious but wrong" cases Stage 1 needs.
    """
    path: Path = DDXPLUS_DIR / f"{split}.csv"
    seen = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            diff = _split_differential(row["DIFFERENTIAL_DIAGNOSIS"])
            if len(diff) < min_differential:
                continue
            obvious = diff[0][0] if diff else ""
            is_trap = obvious != row["PATHOLOGY"]
            if traps_only and not is_trap:
                continue

            case = DDXCase(
                age=int(row["AGE"]),
                sex=row["SEX"],
                pathology=row["PATHOLOGY"],
                evidences=[],
                initial_evidence=row["INITIAL_EVIDENCE"],
                differential=diff,
                obvious=obvious,
                is_trap=is_trap,
                raw_evidences=row["EVIDENCES"],
            )
            case.narrative = build_narrative(case)
            yield case

            seen += 1
            if limit and seen >= limit:
                return
