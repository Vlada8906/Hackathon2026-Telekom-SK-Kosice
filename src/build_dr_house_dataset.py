#!/usr/bin/env python3
"""Build the Dr. House dataset.

Dr. House ("Build a working prototype that uncovers the hidden root cause where
the first explanation seems obvious") needs data that teaches a model to
distrust the obvious first diagnosis and instead weigh lifestyle, weekly
context, medication and environmental exposure evidence.

This script reads the six raw datasets in ``data/``, normalizes them into one
stable record schema, injects a hand-authored set of "obvious hypothesis vs.
hidden root cause" cases, and writes::

    data/dr_house_train.jsonl                # training split
    data/dr_house_val.jsonl                  # validation split
    data/dr_house_sample.jsonl               # compact ~25-row sample, safe to commit
    data/dr_house_eval_diagnosisarena.jsonl  # eval-only, never trained on

Design goals: standard library only (no pandas / pyarrow / datasets needed),
deterministic output for a given ``--seed``, tolerant of the messy real-world
files, and loud about anything it has to skip.

Ground rule for every generated field: it must be backed by the source data.
Nothing here claims *why* a diagnosis was missed unless the data shows it.

Usage::

    python3 src/build_dr_house_dataset.py
    python3 src/build_dr_house_dataset.py --max-per-dataset ddxplus=500 --no-remote
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = "1.2"
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / ".cache"

VAL_FRACTION = 0.12
SAMPLE_SIZE = 25

DEFAULT_MAX_PER_DATASET = {
    "ddxplus": 3000,
    "medcasereasoning": 2000,
    "augmented_clinical_notes": 1500,
    "medtext": 800,
    "medicine_kb": 700,
    "diagnosisarena": 915,
}

# Raw directories whose content is git-LFS gated.
LFS_GATED_DIRS = [
    "ddxplus",
    "medcasereasoning",
    "augmented-clinical-notes",
    "diagnosisarena",
]

# --------------------------------------------------------------------------- #
# Unified record schema
# --------------------------------------------------------------------------- #

RECORD_SKELETON: dict[str, Any] = {
    "id": "",
    "schema_version": SCHEMA_VERSION,
    "source_dataset": "",
    "source_split": None,
    "task": "",
    "eval_only": False,
    "split": None,
    "patient": {
        "age": None,  # int, years (0 for infants); raw text kept in provenance.age_raw
        "sex": None,
        "occupation": None,
        "context": None,
        "medical_history": [],  # past conditions, allergies, family history
    },
    "presentation": {
        "chief_complaint": None,
        "symptoms": [],
        # Findings explicitly denied in the intake (e.g. "does the pain radiate
        # to another location? -> nowhere"). Kept apart from ``symptoms`` so a
        # readable list of positive findings is not diluted by negatives, and
        # kept at all because a documented absence is clinical information.
        "negative_findings": [],
        "vitals": {},
        "physical_exam": None,
        "diagnostic_tests": None,  # lab / imaging results available at presentation
        "dialogue": None,
        "notes": None,
    },
    "obvious_hypothesis": {
        "diagnosis": None,
        "why_it_looks_obvious": None,
        "supporting_evidence": [],
    },
    "hidden_root_cause": {
        "diagnosis": None,
        "why_it_was_missed": None,
        "supporting_evidence": [],
    },
    "differential": [],
    "lifestyle_context": {},
    "weekly_context": {},
    "medications": [],
    "exposures": [],
    "reasoning_steps": [],
    "followup_questions": [],
    "red_flags": [],
    "ground_truth_diagnosis": None,
    "tags": [],
    "provenance": {},
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge *override* into a copy of *base*, rejecting unknown keys."""
    unknown = sorted(set(override) - set(base))
    if unknown:
        raise KeyError(f"unknown record field(s): {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for key, default in base.items():
        if key in override:
            value = override[key]
            if isinstance(default, dict) and isinstance(value, dict):
                nested = json.loads(json.dumps(default))
                nested.update(value)
                out[key] = nested
            else:
                out[key] = value
        else:
            out[key] = json.loads(json.dumps(default))
    return out


def new_record(source: str, task: str, rid: str, **fields: Any) -> dict[str, Any]:
    fields.setdefault("source_dataset", source)
    fields.setdefault("task", task)
    fields["id"] = rid
    return _merge(RECORD_SKELETON, fields)


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec"


def is_lfs_pointer(path: Path) -> bool:
    """True when *path* is still an unmaterialized git-LFS pointer file."""
    try:
        if path.stat().st_size > 512:
            return False
        with path.open("rb") as fh:
            return fh.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def log(msg: str = "") -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"  ! {msg}", flush=True)


class DatasetUnavailable(RuntimeError):
    """A dataset file is absent or is still a git-LFS pointer.

    Raised by the loaders instead of returning an empty list, so the build can
    tell "this dataset is not checked out" apart from "this dataset has no
    usable rows" and refuse to write a silently smaller dataset.
    """


def truncate(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[: limit - 1].rstrip() + "…"
    return value


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def split_for(rid: str) -> str:
    return "val" if stable_hash(rid) / 2**64 < VAL_FRACTION else "train"


def parse_py_literal(raw: Any) -> Any:
    """Parse ddxplus-style python-repr cells; returns None instead of raising."""
    if not isinstance(raw, str):
        return raw
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None


CURLY_QUOTES = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u00ab": '"',
    "\u00bb": '"',
}

NULLISH = {"", "none", "null", "n/a", "na", "nan", "-", "not mentioned", "unknown"}


def clean(value: Any) -> str | None:
    """Normalize the many flavors of null-ish strings used by the sources."""
    if not isinstance(value, str):
        return value
    value = value.strip()
    return None if value.lower() in NULLISH else value


def _add_missing_commas(text: str) -> str:
    """Insert commas between a closing value and the next quoted key.

    The source JSON is line-per-key, so a line that starts with ``"key":`` while
    the previous line ends in a value (and not a comma) is a missing comma.
    """
    out: list[str] = []
    for line in text.split("\n"):
        if out and _KEY_LINE.match(line):
            prev = out[-1]
            if _VALUE_END.search(prev) and not prev.rstrip().endswith(","):
                out[-1] = prev.rstrip() + ","
        out.append(line)
    return "\n".join(out)


_KEY_LINE = re.compile(r'\s*"')
_VALUE_END = re.compile(r'("|\]|\}|\d)\s*$')


def lenient_json(raw: Any) -> dict[str, Any] | None:
    """Parse the frequently-slightly-broken JSON blobs in augmented-clinical-notes.

    Roughly 30% of ``summary`` fields are not strict JSON. The observed defects
    are curly quotes, raw control characters, a doubled ``""word""`` inside a
    string, and a missing comma after a value. Each repair is tried in turn.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None

    text = raw
    for bad, good in CURLY_QUOTES.items():
        text = text.replace(bad, good)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    undoubled = text.replace('""', '"')

    for candidate in (raw, text, undoubled, _add_missing_commas(text), _add_missing_commas(undoubled)):
        try:
            parsed = json.loads(candidate, strict=False)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def loose_field(raw: str, key: str) -> str | None:
    """Regex-scrape a single string field out of otherwise-unparseable JSON."""
    match = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % re.escape(key), raw or "")
    if not match:
        return None
    return clean(match.group(1))


def _dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
# Longest words first so "sixteen" is not read as "six".
_NUMBER_ALT = "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
_AGE_RE = re.compile(
    r"(?P<num>\b\d+(?:\.\d+)?|\b(?:%s)\b(?:[\s-]+(?:%s)\b)?)\s*[- ]?\s*(?P<unit>year|yr|y\b|month|mo\b|week|wk|day)?"
    % (_NUMBER_ALT, _NUMBER_ALT),
    re.IGNORECASE,
)


def parse_age(raw: Any) -> int | None:
    """Turn '58', 'Sixteen years old', 'six year-old', '18 months' into whole years."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw) if 0 <= raw < 130 else None
    if not isinstance(raw, str):
        return None
    match = _AGE_RE.search(raw)
    if not match:
        return None
    num_text = match.group("num").lower()
    if num_text[0].isdigit():
        number = float(num_text)
    else:
        number = float(sum(_NUMBER_WORDS[w] for w in re.split(r"[\s-]+", num_text) if w in _NUMBER_WORDS))
    unit = (match.group("unit") or "year").lower()
    if unit.startswith("mo"):
        number /= 12
    elif unit.startswith(("w", "d")):
        number = 0
    years = int(number)
    return years if 0 <= years < 130 else None


# --------------------------------------------------------------------------- #
# 1. ddxplus
# --------------------------------------------------------------------------- #

# Antecedent evidence codes -> (lifestyle_context key, human-readable fact).
# These are the only ddxplus fields that encode *context* rather than acute
# symptoms, which is exactly the signal Dr. House is supposed to surface.
#
# Invariant: ONE KEY == ONE FACT, i.e. no two codes may share a key. ddxplus
# asks several separate yes/no questions per theme (current smoker? former
# smoker? second-hand smoke?), and collapsing them into a single "smoking" entry
# used to emit impossible strings such as "current cigarette smoker; former
# smoker" and silently dropped whichever answer came second. Keys are therefore
# split per question and never concatenated. Two guards enforce this: a
# duplicated key raises at import time (below), and ``assert_one_key_one_fact``
# raises in ``main`` before any file is written.
LIFESTYLE_ANTECEDENTS = {
    # alcohol
    "E_78": ("alcohol", "drinks alcohol excessively / alcohol dependence"),
    # smoking -- three independent questions, three independent facts
    "E_79": ("smoking_current", "current cigarette smoker"),
    "E_191": ("smoking_former", "former smoker"),
    "E_222": ("smoking_secondhand", "daily second-hand smoke exposure"),
    # diet / exercise
    "E_143": ("exercise", "exercises 4+ times per week"),
    "E_7": ("nutrition", "poor diet"),
    # stimulants -- coffee, energy drinks, stimulant drugs and decongestants are
    # different exposures with different half-lives, so they stay apart
    "E_60": ("energy_drinks", "regular energy-drink consumption"),
    "E_35": ("caffeine", "regular coffee/tea consumption"),
    "E_62": ("stimulant_drugs", "regular stimulant drug use"),
    "E_213": ("decongestants", "recent decongestants / stimulant-like substances"),
    "E_61": ("substance_use", "current intravenous drug use"),
    # sleep / mobility
    "E_186": ("sleep_apnoea", "known obstructive sleep apnoea"),
    "E_110": ("immobility", "bed-bound / immobile >3 consecutive days in last 4 weeks"),
    # body habitus -- overweight and underweight are separate findings, not one
    # "body" bucket
    "E_70": ("overweight", "significantly overweight for height"),
    "E_208": ("underweight", "underweight (BMI < 18.5)"),
    # occupation -- each sector is a distinct exposure (dust, silica, pesticides)
    "E_199": ("occupation_construction", "works in construction"),
    "E_200": ("occupation_mining", "works in the mining sector"),
    "E_198": ("occupation_agriculture", "works in agriculture"),
    # Categorical: the value is the region, and the default V_10 means "N" (no
    # travel). Only non-default values count -- see DdxplusMetadata.answer_state.
    # The region travels inside the value, so this key still holds a single fact.
    "E_204": ("travel", "travelled out of the country in the last 4 weeks"),
    # household / environment -- urban, suburban and rural are exclusive answers
    "E_48": ("household", "lives with 4+ people"),
    "E_207": ("environment_city", "lives in a big city"),
    "E_195": ("environment_suburbs", "lives in the suburbs"),
    "E_183": ("environment_rural", "lives in a rural area"),
    # mental health -- a diagnosis, a chronic condition and a current feeling are
    # three different facts
    "E_80": ("depression", "diagnosed with depression"),
    "E_81": ("anxiety_chronic", "chronic anxiety"),
    "E_16": ("anxiety_current", "feels anxious"),
}

# Guard the invariant above: two codes sharing a key would silently overwrite
# each other (this is the bug that produced "current cigarette smoker; former
# smoker"). Fail loudly at import time instead of corrupting the dataset.
_LC_KEYS = [key for key, _ in LIFESTYLE_ANTECEDENTS.values()]
if len(_LC_KEYS) != len(set(_LC_KEYS)):
    _dupes = sorted({k for k in _LC_KEYS if _LC_KEYS.count(k) > 1})
    raise AssertionError(f"lifestyle_context keys must be unique per fact; duplicated: {_dupes}")
del _LC_KEYS

# Groups whose members exclude each other *by definition*: a patient cannot
# live in the city, the suburbs and the countryside at once, cannot be both
# overweight and underweight, and cannot be a current and a former smoker.
# ddxplus generates such combinations because the generator samples antecedents
# of a condition independently, so when both answers show up we keep both facts
# (dropping one would be inventing data) and record the contradiction as a tag.
#
# The tag is the ONLY place a data conflict may live. ``red_flags`` stays a
# clinical field -- things that are dangerous for the patient -- because a model
# trained there would learn "contradictory questionnaire == dangerous symptom".
EXCLUSIVE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("environment", ("environment_city", "environment_suburbs", "environment_rural")),
    ("body_weight", ("overweight", "underweight")),
    ("smoking_status", ("smoking_current", "smoking_former")),
)

# Splitting one logged fact into several keys must not make the rendered
# "Patient context on record" line longer: the line is cut to 6 slots, so a new
# key would push a real finding out. These groups restore the pre-split slot
# width for rendering only -- the data itself stays one-key-one-fact.
_LIFESTYLE_RENDER_GROUPS = (
    ("smoking", ("smoking_current", "smoking_former", "smoking_secondhand")),
    ("stimulants", ("energy_drinks", "caffeine", "stimulant_drugs", "decongestants")),
    ("body", ("overweight", "underweight")),
    ("occupation", ("occupation_construction", "occupation_mining", "occupation_agriculture")),
    ("environment", ("environment_city", "environment_suburbs", "environment_rural")),
    ("mental_health", ("depression", "anxiety_chronic", "anxiety_current")),
)
_RENDER_GROUP_OF = {key: group for group, keys in _LIFESTYLE_RENDER_GROUPS for key in keys}

MEDICATION_ANTECEDENTS = {
    "E_10": "NSAIDs (current or recent)",
    "E_44": "corticosteroids",
    "E_100": "hormone therapy",
    "E_146": "new oral anticoagulants (NOACs)",
    "E_149": "calcium channel blockers",
    "E_184": "vasodilating medication",
    "E_15": "antipsychotic started in the last 7 days",
    "E_153": "osteoporosis treatment",
    "E_1": "oral antibiotic for an ear infection",
    # E_104 / E_71 ask "do you have high BP / cholesterol OR take medication for
    # it", so they cannot be read as a medication; they go to medical_history.
}


class DdxplusMetadata:
    """Translates ddxplus evidence codes into human-readable English."""

    def __init__(self, data_dir: Path) -> None:
        self.evidences = json.loads((data_dir / "release_evidences.json").read_text(encoding="utf-8"))
        self.conditions = json.loads((data_dir / "release_conditions.json").read_text(encoding="utf-8"))
        # name -> evidence codes the condition is defined by (symptoms + antecedents)
        self.profiles: dict[str, set[str]] = {}
        for key, spec in self.conditions.items():
            codes = set(_as_dict(spec.get("symptoms"))) | set(_as_dict(spec.get("antecedents")))
            self.profiles[key] = codes
            self.profiles[self.condition_name(key)] = codes

    def value_text(self, base: str, value: str) -> str:
        """Human text for an answer value.

        A value the release glosses in English uses that gloss. An unglossed
        value is either a graded scale reading (``E_56_@_7``) or an ``NA``
        "question does not apply"; the first is a number and is kept verbatim,
        the second has no text at all -- ``render`` drops it. Returning the raw
        ``V_11`` code instead would leak an opaque identifier into prose.
        """
        rendered = (_dig(self.evidences.get(base), "value_meaning", value, "en") or "").strip()
        if rendered.upper() == "NA":
            return ""
        if rendered:
            return rendered
        # No gloss: a graded scale reading ("7") is content, anything else (an
        # ``NA`` code, or a binary code that unexpectedly carries a value) is
        # not, and must not be rendered as the raw ``V_<n>`` code.
        return value if value.isdigit() else ""

    def render(self, token: str) -> tuple[str | None, str | None]:
        """Return (english_text, base_code) for an evidence token.

        ``english_text`` is ``None`` for an answer that carries no readable
        content (``NA`` = the question does not apply to this patient).
        """
        base, _, value = token.partition("_@_")
        spec = self.evidences.get(base)
        if spec is None:
            return None, None
        question = (spec.get("question_en") or "").strip() or base
        if not value:
            return question, base
        value_txt = self.value_text(base, value)
        if not value_txt:
            return None, base
        return f"{question} -> {value_txt}", base

    def answer_state(self, token: str) -> str:
        """Classify a token as ``"positive"``, ``"negative"`` or ``"inapplicable"``.

        Read from the release itself (``data/ddxplus/README.md``): ``default_value``
        is "the default value of the evidence. If this value is used to
        characterize the evidence, then it is as if the evidence was not
        synthesized." So default-valued answers are absences, not findings --
        for graded scales too, where ``0`` is the default and a pathology
        emitting it is documenting that the scale does not apply (``E_136``
        "how severe is the itching?" is ``0`` in 100% of HIV, Inguinal hernia
        and Sarcoidosis rows). ``NA`` glossed answers are dropped entirely.
        """
        base, _, value = token.partition("_@_")
        spec = self.evidences.get(base) or {}
        if value:
            if self.value_text(base, value) == "":
                return "inapplicable"
            if str(value) == str(spec.get("default_value")):
                return "negative"
        return "positive"

    def condition_name(self, name: str) -> str:
        spec = self.conditions.get(name) or {}
        return (spec.get("cond-name-eng") or name).strip()

    def profile(self, name: str) -> set[str]:
        return self.profiles.get(name, set())


def _ddxplus_reservoir(
    train_csv: Path, per_pathology: int, rng: random.Random, stats: dict[str, Any]
) -> dict[str, list[tuple[int, dict[str, str]]]]:
    """One streaming pass over the whole file: a uniform reservoir per pathology.

    The file is ~1M rows / 670 MB. Reservoir sampling keeps memory bounded
    (49 pathologies x ``per_pathology`` rows) while every row in the file has the
    same chance of being picked, so the sample is spread over the full corpus.
    """
    reservoirs: dict[str, list[tuple[int, dict[str, str]]]] = {}
    seen: dict[str, int] = {}
    with train_csv.open(newline="", encoding="utf-8") as fh:
        for index, row in enumerate(csv.DictReader(fh)):
            stats["rows_scanned"] += 1
            pathology = (row.get("PATHOLOGY") or "").strip()
            n = seen.get(pathology, 0) + 1
            seen[pathology] = n
            bucket = reservoirs.setdefault(pathology, [])
            if len(bucket) < per_pathology:
                bucket.append((index, row))
            else:
                slot = rng.randrange(n)
                if slot < per_pathology:
                    bucket[slot] = (index, row)
    stats["distinct_pathologies_in_file"] = len(reservoirs)
    return reservoirs


def load_ddxplus(data_dir: Path, limit: int, seed: int = 2026) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta = DdxplusMetadata(data_dir)
    stats: dict[str, Any] = {
        "rows_scanned": 0,
        "rows_kept": 0,
        "skipped_unparsable": 0,
        "distinct_pathologies": 0,
        "with_lifestyle_context": 0,
        "top_candidate_is_not_the_pathology": 0,
    }
    train_csv = data_dir / "train.csv"
    if not train_csv.exists() or is_lfs_pointer(train_csv):
        raise DatasetUnavailable("data/ddxplus/train.csv missing or still a git-LFS pointer")

    csv.field_size_limit(1 << 30)
    rng = random.Random(seed)
    reservoirs = _ddxplus_reservoir(train_csv, max(8, limit // 12), rng, stats)

    # Balanced selection: round-robin over pathologies so rare ones are not
    # drowned out. Each queue is a seeded shuffle of its reservoir -- taking the
    # lowest row indices instead would pull the sample back to the file's start.
    queues: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for pathology in sorted(reservoirs):
        rows = sorted(reservoirs[pathology], key=lambda item: item[0])
        rng.shuffle(rows)
        queues[pathology] = rows
    selected: list[tuple[int, dict[str, str]]] = []
    while len(selected) < limit and any(queues.values()):
        for pathology in sorted(queues):
            if queues[pathology] and len(selected) < limit:
                selected.append(queues[pathology].pop(0))
    selected.sort(key=lambda item: item[0])

    records: list[dict[str, Any]] = []
    used_pathologies: set[str] = set()
    for index, row in selected:
        pathology = (row.get("PATHOLOGY") or "").strip()
        tokens = parse_py_literal(row.get("EVIDENCES"))
        differential = parse_py_literal(row.get("DIFFERENTIAL_DIAGNOSIS"))
        if not isinstance(tokens, list) or not isinstance(differential, list):
            stats["skipped_unparsable"] += 1
            continue
        differential = [(str(name), float(prob)) for name, prob in differential if prob]
        if not differential:
            stats["skipped_unparsable"] += 1
            continue

        symptoms: list[str] = []
        negative_findings: list[str] = []
        lifestyle: dict[str, str] = {}
        medications: list[str] = []
        history: list[str] = []
        positive: list[tuple[str, str]] = []  # (base_code, english_text)
        context_order: list[tuple[str, str]] = []  # (fact, render-group key)
        for token in map(str, tokens):
            text, base = meta.render(token)
            if text is None or base is None:
                continue
            spec = meta.evidences[base]
            state = meta.answer_state(token)
            if state == "inapplicable":
                continue  # "NA" answer -- the question does not apply
            if spec.get("is_antecedent"):
                if state == "negative":
                    continue  # e.g. "travelled abroad? -> N"
                positive.append((base, text))
                if base in LIFESTYLE_ANTECEDENTS:
                    key, label = LIFESTYLE_ANTECEDENTS[base]
                    _, _, value = token.partition("_@_")
                    if value:
                        label = f"{label} ({meta.value_text(base, value)})"
                    # One key == one fact: keys are unique per code, so a plain
                    # assignment never concatenates two answers into one value.
                    lifestyle[key] = label
                    context_order.append((label, _RENDER_GROUP_OF.get(key, key)))
                elif base in MEDICATION_ANTECEDENTS:
                    medications.append(MEDICATION_ANTECEDENTS[base])
                else:
                    history.append(text)
            else:
                if state == "positive":
                    symptoms.append(text)
                    positive.append((base, text))
                else:
                    # A denied finding, kept but not presented as a symptom.
                    negative_findings.append(text)

        top_name, top_prob = differential[0]
        truth = meta.condition_name(pathology)
        hidden = truth if truth != top_name else None
        truth_rank = next((i for i, (name, _) in enumerate(differential) if name == truth), None)
        truth_prob = differential[truth_rank][1] if truth_rank is not None else None

        # Evidence is grounded in the ddxplus condition definitions: a finding
        # supports a diagnosis when it is part of that condition's profile.
        top_profile = meta.profile(top_name)
        fits_top = list(dict.fromkeys(text for base, text in positive if base in top_profile))

        why_obvious = (
            f"'{top_name}' is the top-ranked candidate of the DDXPlus reference differential "
            f"(p≈{top_prob:.2f}) and it matches {len(fits_top)} of the recorded findings."
        )
        why_missed = None
        hidden_evidence: list[str] = []
        if hidden:
            stats["top_candidate_is_not_the_pathology"] += 1
            hidden_profile = meta.profile(hidden)
            hidden_evidence = list(
                dict.fromkeys(text for base, text in positive if base in hidden_profile and base not in top_profile)
            )
            rank_txt = (
                f"ranked #{truth_rank + 1} (p≈{truth_prob:.2f})" if truth_rank is not None else "absent from the differential"
            )
            why_missed = (
                f"The confirmed pathology '{hidden}' is {rank_txt}, behind '{top_name}'. "
                + (
                    f"{len(hidden_evidence)} recorded finding(s) belong to the '{hidden}' profile but not to "
                    f"'{top_name}', so a reader who stops at the top candidate ignores them."
                    if hidden_evidence
                    else f"No recorded finding is specific to '{hidden}' versus '{top_name}'; "
                    "only the full differential, not the top candidate, contains the answer."
                )
            )

        # Render-time reconstruction of the pre-split slot layout: one slot per
        # theme (smoking, stimulants, body, occupation, environment, mental
        # health), the theme's facts joined in token order. Without this the
        # split would turn one slot into three and push real findings out of the
        # 6-slot budget below.
        render_slots: dict[str, list[str]] = {}
        for fact, group in context_order:
            render_slots.setdefault(group, []).append(fact)
        context_bits = ["; ".join(facts) for facts in render_slots.values()]
        context_bits += sorted(set(medications)) + history
        steps = [
            f"Read the presenting findings: {'; '.join(symptoms[:5]) or 'none recorded'}.",
            f"Top-ranked candidate of the reference differential: '{top_name}' ({top_prob:.0%}).",
        ]
        if hidden:
            if hidden_evidence:
                steps.append(f"Findings that fit '{hidden}' but not '{top_name}': {'; '.join(hidden_evidence[:6])}.")
            if context_bits:
                steps.append(f"Patient context on record: {'; '.join(context_bits[:6])}.")
            steps.append(f"Confirmed pathology: '{hidden}', not the top-ranked candidate.")
        else:
            steps.append("The confirmed pathology is the top-ranked candidate.")

        initial = (row.get("INITIAL_EVIDENCE") or "").strip()
        initial_text = meta.render(initial)[0] if initial else None
        age_raw = str(row.get("AGE", "")).strip()

        records.append(
            new_record(
                "ddxplus",
                "differential_diagnosis",
                f"ddxplus-{index:07d}",
                source_split="train",
                patient={
                    "age": int(age_raw) if age_raw.isdigit() else None,
                    "sex": {"M": "male", "F": "female"}.get((row.get("SEX") or "").strip()),
                    "medical_history": history,
                },
                presentation={
                    "chief_complaint": initial_text or (symptoms[0] if symptoms else None),
                    "symptoms": symptoms,
                    "negative_findings": negative_findings,
                    "notes": f"Initial evidence: {initial_text or initial or 'unknown'}",
                },
                obvious_hypothesis={
                    "diagnosis": top_name,
                    "why_it_looks_obvious": why_obvious,
                    "supporting_evidence": fits_top[:5],
                },
                hidden_root_cause={
                    "diagnosis": hidden,
                    "why_it_was_missed": why_missed,
                    "supporting_evidence": hidden_evidence[:6],
                },
                differential=[{"diagnosis": n, "probability": round(p, 4)} for n, p in differential],
                lifestyle_context=lifestyle,
                medications=sorted(set(medications)),
                ground_truth_diagnosis=truth,
                reasoning_steps=steps,
                tags=[
                    "synthetic_differential",
                    "has_lifestyle_context" if (lifestyle or medications) else "symptoms_only",
                ]
                + (["top_candidate_wrong"] if hidden else [])
                # Never drop one of two recorded answers -- that would invent
                # data. Surface the contradiction as a tag instead.
                + [
                    f"source_conflict:{group}"
                    for group, members in EXCLUSIVE_GROUPS
                    if sum(1 for key in members if key in lifestyle) > 1
                ],
                provenance={
                    "file": "data/ddxplus/train.csv",
                    "row_index": index,
                    "pathology_rank_in_differential": (truth_rank + 1) if truth_rank is not None else None,
                    "license": "CC BY 4.0 (ddxplus)",
                },
            )
        )
        used_pathologies.add(pathology)
        stats["rows_kept"] += 1
        if lifestyle or medications:
            stats["with_lifestyle_context"] += 1

    stats["distinct_pathologies"] = len(used_pathologies)
    return records, stats


# --------------------------------------------------------------------------- #
# 2. medcasereasoning
# --------------------------------------------------------------------------- #


def load_medcasereasoning(data_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {
        "rows_scanned": 0,
        "rows_kept": 0,
        "skipped_unparsable": 0,
        "skipped_official_test": 0,
    }
    records: list[dict[str, Any]] = []
    core = data_dir / "medcasereasoning_core.csv"
    if not core.exists() or is_lfs_pointer(core):
        raise DatasetUnavailable("data/medcasereasoning/medcasereasoning_core.csv missing or still a git-LFS pointer")

    csv.field_size_limit(1 << 30)
    # 14,489 rows in total, 897 of them in the official test split, which is a
    # published benchmark and must never reach train/val.
    trainable = 14_489 - 897
    stride = max(1, trainable // max(limit, 1))
    with core.open(newline="", encoding="utf-8") as fh:
        for index, row in enumerate(csv.DictReader(fh)):
            stats["rows_scanned"] += 1
            if (row.get("split") or "").strip().lower() == "test":
                stats["skipped_official_test"] += 1
                continue
            if index % stride:
                continue
            final = clean(row.get("final_diagnosis"))
            prompt = clean(row.get("case_prompt")) or clean(row.get("text"))
            if not final or not prompt:
                stats["skipped_unparsable"] += 1
                continue

            reasoning = clean(row.get("diagnostic_reasoning")) or ""
            steps = [
                s.strip(" -*\t")
                for s in re.split(r"\n+|(?<=\.)\s+(?=[A-Z])", reasoning)
                if len(s.strip()) > 25
            ][:10]

            records.append(
                new_record(
                    "medcasereasoning",
                    "case_reasoning",
                    f"medcase-{clean(row.get('pmcid')) or index}",
                    source_split=clean(row.get("split")),
                    presentation={
                        "chief_complaint": truncate(prompt.split(". ")[0], 300),
                        "notes": truncate(prompt, 4000),
                    },
                    reasoning_steps=steps,
                    ground_truth_diagnosis=truncate(final, 500),
                    tags=["published_case_report", "no_lifestyle_gap_annotated"],
                    provenance={
                        "file": "data/medcasereasoning/medcasereasoning_core.csv",
                        "row_index": index,
                        "title": truncate(clean(row.get("title")), 300),
                        "journal": clean(row.get("journal")),
                        "article_link": clean(row.get("article_link")),
                        "publication_date": clean(row.get("publication_date")),
                        "license": "see dataset card (zou-lab/MedCaseReasoning)",
                    },
                )
            )
            stats["rows_kept"] += 1
            if len(records) >= limit:
                break
    return records, stats


# --------------------------------------------------------------------------- #
# 3. augmented-clinical-notes
# --------------------------------------------------------------------------- #


def load_augmented_notes(data_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {
        "rows_scanned": 0,
        "rows_kept": 0,
        "skipped_bad_jsonl_line": 0,
        "summary_json_ok": 0,
        "summary_json_repaired": 0,
        "summary_unparsable": 0,
        "with_lifestyle_fields": 0,
        "with_symptoms": 0,
    }
    records: list[dict[str, Any]] = []
    path = data_dir / "augmented_notes_30K.jsonl"
    if not path.exists() or is_lfs_pointer(path):
        raise DatasetUnavailable(
            "data/augmented-clinical-notes/augmented_notes_30K.jsonl missing or still a git-LFS pointer"
        )

    stride = max(1, 30_000 // max(limit, 1))
    with path.open(encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            stats["rows_scanned"] += 1
            if index % stride:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped_bad_jsonl_line"] += 1
                continue

            raw_summary = row.get("summary") or ""
            try:
                summary = json.loads(raw_summary)
                stats["summary_json_ok"] += 1
            except (json.JSONDecodeError, TypeError):
                summary = lenient_json(raw_summary)
                stats["summary_json_repaired" if summary else "summary_unparsable"] += 1
            summary = _as_dict(summary)

            # Template (template_definitions.json): travel, occupation and socio-
            # economic context live under "patient information"; lifestyle habits
            # AND past medical history both live under "patient medical history".
            info = _as_dict(summary.get("patient information"))
            history = _as_dict(summary.get("patient medical history"))
            if not info and not history:
                # Last resort: scrape the still-broken JSON text field by field.
                info = {
                    key: loose_field(raw_summary, key)
                    for key in (
                        "age", "sex", "occupation", "socio economic context",
                        "recent travels", "family medical history",
                    )
                }
                history = {
                    key: loose_field(raw_summary, key)
                    for key in (
                        "alcohol consumption", "smoking status", "drug usage", "exercise frequency",
                        "nutrition", "sexual history", "physiological context",
                        "psychological context", "allergies",
                    )
                }

            symptoms = [
                clean(_dig(s, "name of symptom") or _dig(s, "name") or _dig(s, "symptom"))
                for s in (summary.get("symptoms") or [])
                if isinstance(s, dict)
            ]
            symptoms = [s for s in symptoms if isinstance(s, str) and s]

            treatments = []
            for item in summary.get("treatments") or []:
                if isinstance(item, dict) and clean(item.get("name")):
                    treatments.append(
                        {
                            "name": clean(item.get("name")),
                            "dosage": clean(item.get("dosage")),
                            "frequency": clean(item.get("frequency")),
                            "duration": clean(item.get("duration")),
                            "reason": clean(item.get("reason for taking")),
                        }
                    )

            # Only habits and social context count as lifestyle. Past medical
            # history ("physiological context" = "Previously healthy", "RCC
            # 11 years ago", ...) goes to patient.medical_history instead.
            lifestyle = {
                "alcohol": clean(history.get("alcohol consumption")),
                "smoking": clean(history.get("smoking status")),
                "drug_use": clean(history.get("drug usage")),
                "exercise": clean(history.get("exercise frequency")),
                "nutrition": clean(history.get("nutrition")),
                "sexual_history": clean(history.get("sexual history")),
                "travel": clean(info.get("recent travels")),
                "occupation": clean(info.get("occupation")),
                "socioeconomic": clean(info.get("socio economic context")),
            }
            lifestyle = {k: v for k, v in lifestyle.items() if isinstance(v, str) and v}
            medical_history = [
                f"{label}: {value}"
                for label, value in (
                    ("physiological", clean(history.get("physiological context"))),
                    ("psychological", clean(history.get("psychological context"))),
                    ("allergies", clean(history.get("allergies"))),
                    ("family history", clean(info.get("family medical history"))),
                )
                if isinstance(value, str) and value
            ]
            travel = lifestyle.get("travel")

            age_raw = clean(info.get("age"))
            provenance = {
                "file": "data/augmented-clinical-notes/augmented_notes_30K.jsonl",
                "row_index": index,
                "idx": row.get("idx"),
                "license": "see dataset card (AGBonnet/augmented-clinical-notes)",
            }
            if age_raw is not None:
                provenance["age_raw"] = age_raw

            records.append(
                new_record(
                    "augmented_clinical_notes",
                    "clinical_dialogue",
                    f"augnotes-{row.get('idx') if row.get('idx') is not None else index}",
                    source_split="train",
                    patient={
                        "age": parse_age(age_raw),
                        "sex": clean(info.get("sex")),
                        "occupation": clean(info.get("occupation")),
                        "context": clean(info.get("socio economic context")),
                        "medical_history": medical_history,
                    },
                    presentation={
                        "chief_complaint": clean(summary.get("visit motivation")),
                        "symptoms": symptoms,
                        "dialogue": truncate(row.get("conversation"), 6000),
                        "notes": truncate(row.get("note"), 4000),
                    },
                    lifestyle_context=lifestyle,
                    medications=treatments,
                    exposures=[f"recent travel: {travel}"] if travel else [],
                    tags=["synthetic_dialogue", "lifestyle_rich" if lifestyle else "no_lifestyle_data"],
                    provenance=provenance,
                )
            )
            stats["rows_kept"] += 1
            if lifestyle:
                stats["with_lifestyle_fields"] += 1
            if symptoms:
                stats["with_symptoms"] += 1
            if len(records) >= limit:
                break
    return records, stats


# --------------------------------------------------------------------------- #
# 4. MedText
# --------------------------------------------------------------------------- #


def load_medtext(data_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"rows_scanned": 0, "rows_kept": 0, "skipped_unparsable": 0}
    records: list[dict[str, Any]] = []
    path = data_dir / "medtext_2.csv"
    if not path.exists():
        raise DatasetUnavailable("data/MedText/medtext_2.csv missing")

    with path.open(newline="", encoding="utf-8") as fh:
        for index, row in enumerate(csv.DictReader(fh)):
            stats["rows_scanned"] += 1
            prompt = clean(row.get("Prompt"))
            answer = clean(row.get("Completion"))
            if not prompt or not answer:
                stats["skipped_unparsable"] += 1
                continue
            records.append(
                new_record(
                    "medtext",
                    "clinical_qa",
                    f"medtext-{index:05d}",
                    source_split="train",
                    presentation={
                        "chief_complaint": truncate(prompt.split(". ")[0], 200),
                        "notes": truncate(prompt, 3000),
                    },
                    reasoning_steps=[
                        truncate(s.strip(), 600) for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 30
                    ][:8],
                    tags=["qa_pair", "misleading_presentation_risk"],
                    provenance={
                        "file": "data/MedText/medtext_2.csv",
                        "row_index": index,
                        "license": "CC BY 4.0 (BI55/MedText)",
                    },
                )
            )
            stats["rows_kept"] += 1
            if len(records) >= limit:
                break
    return records, stats


# --------------------------------------------------------------------------- #
# 5. medical_medicine_dataset (medication knowledge base)
# --------------------------------------------------------------------------- #


def load_medicine_kb(data_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"rows_scanned": 0, "rows_kept": 0, "skipped_unparsable": 0, "bad_line_numbers": []}
    records: list[dict[str, Any]] = []
    path = data_dir / "medical_medicine_dataset.jsonl"
    if not path.exists():
        raise DatasetUnavailable("data/medical_medicine_dataset/medical_medicine_dataset.jsonl missing")

    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            stats["rows_scanned"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped_unparsable"] += 1
                stats["bad_line_numbers"].append(lineno)
                continue
            name = clean(row.get("medicine_name"))
            if not name:
                stats["skipped_unparsable"] += 1
                continue
            uses = [clean(u) for u in (row.get("uses") or []) if isinstance(clean(u), str) and clean(u)]
            side_effects = [
                clean(s) for s in (row.get("side_effects") or []) if isinstance(clean(s), str) and clean(s)
            ]
            # Side effects stay with the drug. A drug reference row has no patient
            # and no diagnosis, so hidden_root_cause stays empty.
            records.append(
                new_record(
                    "medicine_kb",
                    "medication_knowledge",
                    f"medkb-{row.get('id') or lineno}",
                    source_split="train",
                    medications=[
                        {
                            "name": name,
                            "description": clean(row.get("description")),
                            "uses": uses,
                            "side_effects": side_effects,
                        }
                    ],
                    tags=["drug_reference", "side_effect_lookup"],
                    provenance={
                        "file": "data/medical_medicine_dataset/medical_medicine_dataset.jsonl",
                        "line_number": lineno,
                        "disclaimer": clean(row.get("disclaimer")),
                    },
                )
            )
            stats["rows_kept"] += 1
            if len(records) >= limit:
                break
    return records, stats


# --------------------------------------------------------------------------- #
# 6. DiagnosisArena (eval only)
# --------------------------------------------------------------------------- #

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_RETRIES = 5
HF_BACKOFF_S = 3.0


def _hf_fetch_page(dataset: str, split: str, offset: int, page: int) -> dict[str, Any]:
    """Fetch one page of rows with exponential backoff on rate limits."""
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": "default", "split": split, "offset": offset, "length": page}
    )
    last: Exception | None = None
    for attempt in range(HF_RETRIES):
        try:
            with urllib.request.urlopen(f"{HF_ROWS_URL}?{query}", timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - network is best effort
            last = exc
            if attempt == HF_RETRIES - 1:
                break
            delay = HF_BACKOFF_S * (2**attempt)
            warn(f"HF rows API {type(exc).__name__} at offset {offset}; retrying in {delay:.0f}s")
            time.sleep(delay)
    assert last is not None
    raise last


def _hf_paths(dataset: str, split: str) -> tuple[Path, Path, Path]:
    stem = f"{dataset.replace('/', '__')}__{split}"
    return CACHE_DIR / f"{stem}.jsonl", CACHE_DIR / f"{stem}.meta.json", CACHE_DIR / f"{stem}.part"


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _ensure_hf_cache(dataset: str, split: str, page: int = 100, allow_remote: bool = True) -> tuple[Path | None, bool]:
    """Materialize the HF rows API for one split under data/.cache.

    Returns ``(path, complete)``. ``path`` is ``None`` when nothing is available.
    The split is streamed into ``<stem>.part`` and only promoted to ``<stem>.jsonl``
    (plus a metadata file) once every row the server advertises has been stored,
    so a 429 mid-fetch resumes at the right offset instead of freezing a
    truncated split that later looks complete.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache, meta, part = _hf_paths(dataset, split)

    if cache.exists() and _count_lines(cache) > 0:
        log(f"  using cached HF rows: {cache.relative_to(REPO_ROOT)}")
        return cache, True
    if not allow_remote:
        saved = _count_lines(part)
        if saved:
            warn(f"--no-remote set; using the {saved} cached rows (split may be incomplete)")
            return part, False
        warn(f"--no-remote set and no cache for {dataset} ({split}) -> skipped")
        return None, False

    offset = _count_lines(part)
    if offset:
        log(f"  resuming partial HF cache at offset {offset}: {part.relative_to(REPO_ROOT)}")

    total: int | None = None
    complete = False
    with part.open("a", encoding="utf-8") as out:
        while True:
            try:
                payload = _hf_fetch_page(dataset, split, offset, page)
            except Exception as exc:  # noqa: BLE001 - keep partial progress
                warn(f"HF rows API failed at offset {offset}: {type(exc).__name__}: {exc}")
                break
            if total is None and isinstance(payload.get("num_rows_total"), int):
                total = payload["num_rows_total"]
            rows = payload.get("rows") or []
            if total is not None and offset >= total:
                complete = True
                break
            if not rows:
                complete = True
                break
            for item in rows:
                out.write(json.dumps(item.get("row", item), ensure_ascii=False) + "\n")
            out.flush()
            offset += len(rows)

    if complete:
        meta.write_text(json.dumps({"rows": offset, "num_rows_total": total}, indent=2) + "\n", encoding="utf-8")
        part.replace(cache)
        log(f"  cached {offset} HF rows -> {cache.relative_to(REPO_ROOT)}")
        return cache, True

    warn(f"kept {offset}{'/' + str(total) if total else ''} cached rows; rerun to resume")
    return (part if offset > 0 else None), False


def _read_jsonl_rows(path: Path | None) -> Iterator[dict[str, Any]]:
    if path is None:
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_diagnosisarena(data_dir: Path, limit: int, allow_remote: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {"rows_scanned": 0, "rows_kept": 0, "source": "none"}
    records: list[dict[str, Any]] = []
    rows: Iterator[dict[str, Any]] | None = None

    parquet = data_dir / "data" / "test-00000-of-00001.parquet"
    if parquet.exists() and not is_lfs_pointer(parquet):
        try:
            import pyarrow.parquet as pq  # type: ignore

            rows = iter(pq.read_table(parquet).to_pylist())
            stats["source"] = "local parquet (pyarrow)"
        except Exception:  # noqa: BLE001 - pyarrow is optional
            rows = None

    if rows is None:
        path, complete = _ensure_hf_cache("shzyk/DiagnosisArena", "test", allow_remote=allow_remote)
        rows = _read_jsonl_rows(path)
        stats["source"] = "HF datasets-server (cached)"
        stats["incomplete"] = not complete

    for row in rows:
        stats["rows_scanned"] += 1
        final = clean(row.get("Final Diagnosis"))
        case = clean(row.get("Case Information"))
        if not final or not case:
            stats["skipped_unparsable"] = stats.get("skipped_unparsable", 0) + 1
            continue
        options_obj = row.get("Options") or {}
        if isinstance(options_obj, str):
            options_obj = parse_py_literal(options_obj) or {}
        options = []
        if isinstance(options_obj, dict):
            for key in sorted(options_obj):
                text = clean(options_obj[key])
                if text:
                    # Same shape as every other differential; probability is
                    # unknown for a multiple-choice option.
                    options.append(
                        {
                            "diagnosis": text,
                            "probability": None,
                            "option": str(key).replace("Options", "").strip(" :"),
                        }
                    )
        # An eval case is only fair when it is complete: no truncation, and all
        # three sections of the benchmark (history, examination, tests) kept.
        records.append(
            new_record(
                "diagnosisarena",
                "differential_diagnosis_benchmark",
                f"dxarena-{row.get('id') or stats['rows_scanned']}",
                source_split="test",
                eval_only=True,
                split="eval",
                presentation={
                    "notes": case,
                    "physical_exam": clean(row.get("Physical Examination")),
                    "diagnostic_tests": clean(row.get("Diagnostic Tests")),
                },
                differential=options,
                ground_truth_diagnosis=final,
                tags=["eval_only", "do_not_train", "multiple_choice"],
                provenance={
                    "file": "data/diagnosisarena/data/test-00000-of-00001.parquet",
                    "right_option": row.get("Right Option"),
                    "license": "see dataset card (shzyk/DiagnosisArena)",
                },
            )
        )
        stats["rows_kept"] += 1
        if len(records) >= limit:
            break

    return records, stats


# --------------------------------------------------------------------------- #
# Curated "obvious hypothesis vs. hidden root cause" cases
# --------------------------------------------------------------------------- #

CURATED_CASES: list[dict[str, Any]] = [
    {
        "id": "cur-001-lead-paint-renovation",
        "patient": {
            "age": 41,
            "sex": "male",
            "occupation": "IT project manager",
            "context": "owner-occupier of a 1974 flat; DIY renovation on weekends",
        },
        "presentation": {
            "chief_complaint": "Palpitations and blurred vision for three weeks, plus cramping abdominal pain and fatigue.",
            "symptoms": [
                "tachycardia 108 bpm at rest",
                "blurred vision",
                "diffuse abdominal colic",
                "constipation alternating with cramps",
                "fatigue",
                "metallic taste",
                "mild wrist extensor weakness",
                "blood pressure 148/92 mmHg",
            ],
            "vitals": {"heart_rate": 108, "bp": "148/92", "temp_c": 36.6, "spo2": 98},
            "dialogue": (
                "Doctor: Your heart rate is high and you say your vision goes blurry by the afternoon. Any fever?\n"
                "Patient: No fever. It started around the time I began stripping the old paint in the hallway. "
                "I sanded the window frames for maybe six weekends, the dust gets everywhere, I eat lunch right there.\n"
                "Doctor: Any mask?\n"
                "Patient: No, it was too hot. I also drank from the old kitchen tap because the new one wasn't plumbed in yet."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Viral illness with reactive tachycardia, or paroxysmal supraventricular tachycardia",
            "why_it_looks_obvious": "Tachycardia, blurred vision, fatigue and abdominal discomfort are the classic viral/arrhythmic pattern, and the patient is young with no cardiac history.",
            "supporting_evidence": ["tachycardia", "blurred vision", "fatigue", "no fever"],
        },
        "hidden_root_cause": {
            "diagnosis": "Lead poisoning from sanding lead-based paint in a 1974 apartment, plus lead-contaminated drinking water from old pipes",
            "why_it_was_missed": "The exposure is not a symptom: it lives in the renovation timeline and the building's construction year. Lead produces a multisystem 'viral-like' picture (tachycardia, hypertension, abdominal colic, constipation, fatigue, blurred vision, extensor weakness) that mimics infection and arrhythmia.",
            "supporting_evidence": [
                "6 weekends of dry-sanding pre-1978 paint with no respirator",
                "eating lunch inside the dust zone",
                "drinking from unflushed old plumbing",
                "abdominal colic plus constipation plus metallic taste",
                "mild bilateral wrist extensor weakness",
            ],
        },
        "differential": [
            {"diagnosis": "Viral illness / post-viral tachycardia", "probability": 0.38},
            {"diagnosis": "Paroxysmal supraventricular tachycardia", "probability": 0.22},
            {"diagnosis": "Lead poisoning", "probability": 0.16},
            {"diagnosis": "Hyperthyroidism", "probability": 0.14},
            {"diagnosis": "Alcohol withdrawal", "probability": 0.10},
        ],
        "lifestyle_context": {
            "renovation": "dry-sanding and heat-gun stripping of original 1974 window frames and skirting",
            "sleep": "5-6 h per night; weekday renovation pushes work into the evening",
            "diet": "skips breakfast, lunches at the renovation site",
            "alcohol": "2 beers on Friday and Saturday, unchanged for years",
            "water": "drinks from the original kitchen tap (lead service line)",
        },
        "weekly_context": {
            "week_1": "starts sanding hallway paint, notices dust settling on surfaces",
            "week_2": "afternoon blurred vision appears, attributed to screen time",
            "week_3": "palpitations at rest, abdominal cramps, constipation; worse on Mondays after two full renovation days",
            "week_4": "metallic taste and wrist weakness; comes to the clinic",
        },
        "medications": [
            {"name": "Ibuprofen", "dosage": "400 mg", "frequency": "as needed", "reason": "lower back pain from renovation work"},
            {"name": "Omeprazole", "dosage": "20 mg", "frequency": "daily", "reason": "long-standing reflux"},
        ],
        "exposures": [
            "lead-based paint dust (pre-1978 building)",
            "lead plumbing / stagnant tap water",
            "solvent-based paint stripper fumes",
        ],
        "reasoning_steps": [
            "List the acute findings: tachycardia, blurred vision, abdominal colic, constipation, fatigue, mild hypertension.",
            "The obvious read is infective or arrhythmic, but there is no fever, no cough, no focal cardiac signs, and the tachycardia is not paroxysmal.",
            "Ask what changed in the last month: the answer is the renovation, not the season.",
            "Building year 1974 means lead-based paint is likely, and dry sanding without a respirator creates inhalable and ingestible dust.",
            "Match the full lead syndrome: abdominal colic, constipation, metallic taste, hypertension, extensor weakness, neuro-behavioural fatigue.",
            "Order blood lead level, CBC with basophilic stippling, serum creatinine, and a home dust/water sample instead of starting an antiarrhythmic.",
        ],
        "followup_questions": [
            "When was the building constructed, and which paint layers did you disturb?",
            "Did you use a respirator, wet methods or HEPA extraction while sanding?",
            "Where did you eat and drink during the work, and did you wash hands before meals?",
            "Do you have constipation, a metallic taste, or weakness in the wrists?",
            "Any other lead sources: stained glass, pottery glazes, soldering, shooting ranges, imported cosmetics or spices, battery recycling?",
        ],
        "red_flags": [
            "extensor weakness suggests neurotoxicity",
            "abdominal colic plus constipation is a lead hallmark",
            "symptoms cluster after renovation exposure",
        ],
        "tags": [
            "hidden_context",
            "environmental_exposure",
            "heavy_metal",
            "renovation",
            "mimics_infection",
            "mimics_arrhythmia",
        ],
    },
    {
        "id": "cur-002-late-night-alcohol-dehydration-vocal-strain",
        "patient": {
            "age": 29,
            "sex": "female",
            "occupation": "marketing coordinator",
            "context": "sings in a band at weekends",
        },
        "presentation": {
            "chief_complaint": "Sore throat, dry cough and headache for four days.",
            "symptoms": [
                "raw sore throat worst in the morning",
                "dry non-productive cough",
                "bitemporal headache",
                "hoarse voice",
                "dry mouth and dark urine",
                "mild fatigue",
                "no fever",
                "throat mildly erythematous without exudate",
                "no tender anterior cervical lymph nodes",
            ],
            "vitals": {"temp_c": 36.8, "heart_rate": 84, "bp": "112/70", "spo2": 99},
            "dialogue": (
                "Doctor: Any fever or body aches?\n"
                "Patient: No, just a scratchy throat that is worst when I wake up.\n"
                "Doctor: Is anyone around you ill?\n"
                "Patient: Not that I know of.\n"
                "Doctor: How much water do you drink?\n"
                "Patient: Honestly maybe half a litre on a good day. This weekend was my friend's birthday on Friday, "
                "then band rehearsal Saturday until late, and we were out again Sunday. I was up until about 3 a.m. each night, "
                "mostly talking and singing over loud music, and I had wine and cocktails.\n"
                "Doctor: How much sleep?\n"
                "Patient: Four, maybe five hours."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Streptococcal pharyngitis or viral upper respiratory tract infection",
            "why_it_looks_obvious": "Sore throat plus cough plus headache in a young adult is textbook URTI, and the throat does look mildly red.",
            "supporting_evidence": ["sore throat", "cough", "headache", "pharyngeal erythema"],
        },
        "hidden_root_cause": {
            "diagnosis": "Dehydration plus vocal strain and sleep debt after three consecutive late nights with alcohol, not an infection",
            "why_it_was_missed": "There is no fever, no exudate, no anterior cervical adenopathy and no sick contacts, and the sore throat is worst after a dry night. The driver is fluid deficit (alcohol is a diuretic), abrasive vocal load, mouth breathing through a dry airway, and 4-5 h sleep impairing mucosal recovery.",
            "supporting_evidence": [
                "alcohol until 3 a.m. on three consecutive nights",
                "fluid intake around 0.5 L/day",
                "hours of loud singing over amplified music",
                "no fever, no exudate, no adenopathy",
                "morning-predominant throat pain and dark urine",
            ],
        },
        "differential": [
            {"diagnosis": "Viral URTI", "probability": 0.40},
            {"diagnosis": "Dehydration + vocal strain", "probability": 0.30},
            {"diagnosis": "Streptococcal pharyngitis", "probability": 0.18},
            {"diagnosis": "Allergic rhinitis with post-nasal drip", "probability": 0.12},
        ],
        "lifestyle_context": {
            "alcohol": "wine and cocktails until ~3 a.m. on Fri, Sat and Sun",
            "hydration": "~0.5 L water per day; more coffee than water",
            "sleep": "4-5 h per night for four nights",
            "voice_use": "2 h band rehearsal singing over amplified instruments plus shouting in bars",
            "caffeine": "2-3 espressos daily",
            "smoking": "non-smoker, but exposed to smoke in bars",
        },
        "weekly_context": {
            "friday": "friend's birthday, wine and cocktails, home at 3 a.m.",
            "saturday": "band rehearsal 20:00-23:00 singing and shouting, then a bar until 3 a.m.",
            "sunday": "brunch cocktails, another late night",
            "monday": "wakes with a raw throat, headache and dark urine; drinks coffee instead of water",
            "tuesday_thursday": "symptoms persist; asks the clinic for antibiotics",
        },
        "medications": [
            {"name": "Paracetamol", "dosage": "1 g", "frequency": "once on Monday", "reason": "headache"},
        ],
        "exposures": ["tobacco smoke in bars", "very dry heated indoor air"],
        "reasoning_steps": [
            "Separate infection features from dehydration and voice-injury features: no fever, no exudate and no adenopathy argue against strep.",
            "Quantify the exposure: three late nights, alcohol, roughly 0.5 L fluids per day, hours of loud singing.",
            "Alcohol suppresses ADH, so the fluid deficit is larger than the patient perceives; dark urine confirms it.",
            "Morning-predominant pain is the dehydration signature, not the strep signature.",
            "Sleep debt of 4-5 h per night slows mucosal repair and amplifies perceived pain.",
            "Antibiotics would be a false-positive treatment here: rehydrate, rest the voice, saline rinses, and reserve a throat swab for high Centor scores.",
        ],
        "followup_questions": [
            "Exactly how much fluid do you drink on a normal day, and how much alcohol at the weekend?",
            "What time did you go to bed on each of the last four nights?",
            "How many hours did you sing or shout over background noise?",
            "Is the pain worse on waking, and does it ease after drinking water?",
            "Any fever, rash, or contact with someone with strep?",
        ],
        "red_flags": [
            "request for antibiotics with a low probability of bacterial cause",
            "alcohol plus dehydration can mask early sepsis, so re-check vitals",
        ],
        "tags": [
            "hidden_context",
            "lifestyle",
            "dehydration",
            "alcohol",
            "vocal_strain",
            "sleep_debt",
            "antibiotic_stewardship",
        ],
    },
    {
        "id": "cur-003-energy-drinks-pseudoephedrine-palpitations",
        "patient": {
            "age": 24,
            "sex": "male",
            "occupation": "warehouse shift worker",
            "context": "pre-workout supplement user",
        },
        "presentation": {
            "chief_complaint": "Palpitations, hand tremor and a sense of doom for two weeks.",
            "symptoms": [
                "palpitations at rest",
                "fine hand tremor",
                "insomnia",
                "anxiety",
                "resting heart rate 104 bpm",
                "no weight loss",
                "no heat intolerance",
            ],
            "vitals": {"heart_rate": 104, "bp": "138/84", "temp_c": 36.9},
            "dialogue": (
                "Doctor: How much caffeine do you take?\n"
                "Patient: I don't really drink coffee. I have maybe four energy drinks across a shift and a pre-workout before the gym.\n"
                "Doctor: Any cold medicines?\n"
                "Patient: I've had a blocked nose for a month so I take a decongestant tablet most days."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Generalised anxiety disorder or hyperthyroidism",
            "why_it_looks_obvious": "Palpitations, tremor, insomnia and anxiety in a young man map neatly onto anxiety or thyrotoxicosis.",
            "supporting_evidence": ["palpitations", "tremor", "insomnia", "anxiety"],
        },
        "hidden_root_cause": {
            "diagnosis": "Sympathomimetic load from four daily energy drinks plus a pre-workout plus daily pseudoephedrine",
            "why_it_was_missed": "The patient denies 'coffee', so caffeine is never quantified. Pseudoephedrine is sold over the counter and is not reported as a medication. Together they produce a reversible anxiety/thyrotoxic-like picture without the weight loss or heat intolerance of true thyrotoxicosis.",
            "supporting_evidence": [
                "~4 energy drinks per shift",
                "pre-workout supplement before training",
                "daily pseudoephedrine for a month",
                "no weight loss and no heat intolerance",
            ],
        },
        "differential": [
            {"diagnosis": "Anxiety disorder", "probability": 0.35},
            {"diagnosis": "Stimulant-induced tachycardia", "probability": 0.30},
            {"diagnosis": "Hyperthyroidism", "probability": 0.25},
            {"diagnosis": "Pheochromocytoma", "probability": 0.10},
        ],
        "lifestyle_context": {
            "caffeine": "~4 energy drinks per shift plus one pre-workout scoop",
            "sleep": "5 h between night shifts",
            "supplements": "pre-workout with caffeine and beta-alanine",
            "shift_work": "rotating nights",
        },
        "weekly_context": {
            "monday": "night shift, 4 energy drinks",
            "wednesday": "double shift, 5 energy drinks, no sleep",
            "saturday": "gym plus pre-workout, palpitations at rest that evening",
        },
        "medications": [
            {"name": "Pseudoephedrine", "dosage": "60 mg", "frequency": "daily for 4 weeks", "reason": "chronic nasal congestion"},
            {"name": "Pre-workout supplement", "dosage": "1 scoop", "frequency": "before training", "reason": "performance"},
        ],
        "exposures": ["chronic nasal decongestant", "high-dose caffeine"],
        "reasoning_steps": [
            "Ask about caffeine in drinks, not 'coffee': energy drinks and pre-workout carry the real dose.",
            "Count every sympathomimetic: caffeine, pre-workout, pseudoephedrine.",
            "Check for thyrotoxic negatives: no weight loss, no heat intolerance; order a thyroid panel to confirm rather than assume.",
            "Withdraw all stimulants for 10 days and re-measure heart rate and symptoms before labelling it anxiety.",
        ],
        "followup_questions": [
            "How many energy drinks, coffees, teas and pre-workout scoops per day, including night shifts?",
            "Which over-the-counter cold or allergy tablets do you take, and how often?",
            "Has anyone checked your thyroid function?",
            "Does the tremor improve on days off?",
        ],
        "red_flags": [
            "stimulant stacking raises arrhythmia risk",
            "chronic decongestant can cause rebound congestion and hypertension",
        ],
        "tags": [
            "hidden_context",
            "stimulants",
            "polypharmacy",
            "otc_medication",
            "mimics_anxiety",
            "mimics_thyrotoxicosis",
        ],
    },
    {
        "id": "cur-004-carbon-monoxide-blocked-flue",
        "patient": {
            "age": 37,
            "sex": "female",
            "occupation": "teacher",
            "context": "lives with partner and two children in a recently insulated flat",
        },
        "presentation": {
            "chief_complaint": "Headache, nausea and dizziness on and off for about three weeks, worst in the morning, gone during last week's holiday and back since; the whole family feels unwell.",
            "symptoms": [
                "morning headache",
                "nausea",
                "dizziness",
                "concentration problems",
                "palpitations",
                "symptoms improve at work and on holiday",
                "partner and children also affected",
            ],
            "vitals": {"heart_rate": 96, "bp": "118/76", "spo2": 98, "temp_c": 36.7},
            "dialogue": (
                "Doctor: Does anyone else at home feel unwell?\n"
                "Patient: My partner has headaches too, and the children are sleepy and irritable. We were all fine on holiday last week.\n"
                "Doctor: Anything change at home?\n"
                "Patient: We had the gas boiler serviced and the whole flat re-insulated in October, so we keep the windows shut now."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Migraine or a viral illness going around the family",
            "why_it_looks_obvious": "Recurrent headache with nausea and dizziness in several household members reads as migraine plus a seasonal virus.",
            "supporting_evidence": ["headache", "nausea", "dizziness", "multiple family members affected"],
        },
        "hidden_root_cause": {
            "diagnosis": "Carbon monoxide poisoning from a gas boiler with a blocked flue after new draught-proofing",
            "why_it_was_missed": "The clue is a building event, not a symptom: new insulation removed the accidental ventilation that had kept CO levels low, and the boiler service disturbed the flue. Symptoms being worst at home, absent on holiday, and shared by every household member is the epidemiological signature.",
            "supporting_evidence": [
                "symptoms worse at home and in the morning",
                "complete resolution on holiday",
                "all household members symptomatic",
                "boiler serviced shortly before symptoms began",
                "new draught-proofing eliminated ventilation",
                "SpO2 normal, because pulse oximetry does not detect carboxyhaemoglobin",
            ],
        },
        "differential": [
            {"diagnosis": "Migraine", "probability": 0.35},
            {"diagnosis": "Viral illness", "probability": 0.30},
            {"diagnosis": "Carbon monoxide poisoning", "probability": 0.25},
            {"diagnosis": "Indoor mould / damp exposure", "probability": 0.10},
        ],
        "lifestyle_context": {
            "housing": "gas boiler, newly insulated and draught-proofed",
            "ventilation": "windows kept closed since October",
            "holiday": "one week away with full symptom resolution",
        },
        "weekly_context": {
            "week_1": "boiler serviced, insulation installed",
            "week_2": "headaches start, attributed to weather",
            "week_3": "children sleepy, partner headaches",
            "holiday": "all symptoms gone within 48 hours",
            "return": "symptoms return within 24 hours",
        },
        "medications": [
            {"name": "Ibuprofen", "dosage": "400 mg", "frequency": "most mornings", "reason": "headache"},
        ],
        "exposures": [
            "combustion gases from a gas boiler",
            "blocked or partially displaced flue",
            "reduced indoor air exchange after insulation",
        ],
        "reasoning_steps": [
            "Note the household cluster: a shared exposure beats a shared infection when symptoms are non-febrile and chronic.",
            "The holiday test is decisive: complete resolution away from home, recurrence on return.",
            "Pulse oximetry is normal in CO poisoning; it cannot distinguish carboxyhaemoglobin from oxyhaemoglobin.",
            "New insulation plus a serviced boiler is the mechanism for a blocked or back-drafting flue.",
            "Act on the environment first: evacuate, ventilate, call the gas emergency service, then measure carboxyhaemoglobin.",
        ],
        "followup_questions": [
            "Does everyone in the household have symptoms, and do they improve away from home?",
            "When was the boiler or any gas appliance last serviced, and was the flue checked?",
            "Have you added insulation, draught-proofing or new windows recently?",
            "Do you have a CO alarm, and is it functioning?",
        ],
        "red_flags": [
            "household cluster of non-febrile symptoms",
            "symptom relief away from home",
            "risk of fatal CO exposure at home",
            "children affected",
        ],
        "tags": [
            "hidden_context",
            "environmental_exposure",
            "housing",
            "renovation",
            "household_cluster",
            "emergency",
        ],
    },
    {
        "id": "cur-005-polypharmacy-orthostatic-falls",
        "patient": {
            "age": 76,
            "sex": "female",
            "occupation": "retired seamstress",
            "context": "lives alone, heat-wave week",
        },
        "presentation": {
            "chief_complaint": "Two falls in a week with dizziness on standing.",
            "symptoms": [
                "postural dizziness",
                "one syncope",
                "unsteadiness",
                "evening confusion",
                "dry mouth",
                "reduced appetite",
                "BP 96/58 sitting, 78/48 standing",
            ],
            "vitals": {"bp_sitting": "96/58", "bp_standing": "78/48", "heart_rate": 88, "temp_c": 36.5},
            "dialogue": (
                "Doctor: Are you drinking normally?\n"
                "Patient: It's been so hot, but I don't want to be up all night so I drink less in the evening. "
                "The doctor gave me a new water tablet for my swollen ankles last month, and I started a new blood pressure pill too.\n"
                "Doctor: And your knee?\n"
                "Patient: I take the ibuprofen twice a day for it."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Age-related falls, vestibular dysfunction or early dementia",
            "why_it_looks_obvious": "An older patient who falls and is intermittently confused is easily labelled vestibular or cognitive decline.",
            "supporting_evidence": ["age 76", "falls", "evening confusion", "unsteadiness"],
        },
        "hidden_root_cause": {
            "diagnosis": "Symptomatic orthostatic hypotension from stacked antihypertensives and a cascade-prescribed diuretic (for amlodipine ankle oedema), worsened by heat-wave dehydration, with NSAID 'triple whammy' kidney-injury risk",
            "why_it_was_missed": "Each prescription looked reasonable on its own. The ankle oedema that triggered the diuretic is a known amlodipine side effect (a prescribing cascade: thiazides do little for it), and a new ACE inhibitor followed. Diuretic plus ACE inhibitor plus a twice-daily NSAID (the 'triple whammy') also threatens renal perfusion, and deliberate fluid restriction during a heat wave turns volume depletion into syncope. The confusion is hypoperfusion, not dementia.",
            "supporting_evidence": [
                "orthostatic drop of 18/10 mmHg",
                "new diuretic started 4 weeks ago",
                "new antihypertensive started 3 weeks ago",
                "ankle oedema on long-standing amlodipine, treated with a diuretic",
                "NSAID twice daily",
                "deliberate fluid restriction in hot weather",
                "dry mouth and reduced appetite",
            ],
        },
        "differential": [
            {"diagnosis": "Vestibular dysfunction / BPPV", "probability": 0.35},
            {"diagnosis": "Drug-induced orthostatic hypotension", "probability": 0.30},
            {"diagnosis": "Cognitive impairment", "probability": 0.20},
            {"diagnosis": "Cardiac arrhythmia", "probability": 0.15},
        ],
        "lifestyle_context": {
            "hydration": "deliberately restricts evening fluids to avoid nocturia",
            "heat": "heat-wave week, no air conditioning",
            "nutrition": "reduced appetite, one meal a day",
            "mobility": "lives alone, walks to the shop daily",
        },
        "weekly_context": {
            "week_1": "new diuretic added for ankle oedema",
            "week_2": "new antihypertensive added",
            "week_3": "heat wave begins, dizziness on standing",
            "week_4": "two falls, one syncope, evening confusion",
        },
        "medications": [
            {"name": "Hydrochlorothiazide", "dosage": "25 mg", "frequency": "daily", "started": "4 weeks ago", "reason": "ankle oedema"},
            {"name": "Ramipril", "dosage": "5 mg", "frequency": "daily", "started": "3 weeks ago", "reason": "hypertension"},
            {"name": "Ibuprofen", "dosage": "400 mg", "frequency": "twice daily", "reason": "knee osteoarthritis"},
            {"name": "Amlodipine", "dosage": "5 mg", "frequency": "daily", "started": "years ago", "reason": "hypertension"},
        ],
        "exposures": ["heat wave", "self-restricted fluid intake"],
        "reasoning_steps": [
            "Measure lying and standing blood pressure before attributing falls to age or vestibular disease.",
            "Reconstruct the prescription timeline: two new drugs in four weeks plus a long-standing one.",
            "Ask why the diuretic was started: ankle oedema on amlodipine is a drug side effect, so the diuretic is a prescribing cascade.",
            "NSAID plus diuretic plus ACE inhibitor is a triple hit on renal perfusion and volume status.",
            "Heat wave plus deliberate fluid restriction turns mild orthostatic stress into syncope.",
            "Deprescribe the NSAID, stop the cascade diuretic and review the amlodipine dose, rehydrate, and recheck renal function and electrolytes.",
        ],
        "followup_questions": [
            "Which medications started in the last two months, including anything bought over the counter?",
            "How much do you drink per day in this heat?",
            "Do you feel dizzy when standing from a chair, and does sitting help?",
            "Any blood tests since the new tablets started?",
        ],
        "red_flags": [
            "syncope with injury risk",
            "possible acute kidney injury",
            "hypoperfusion-related confusion in an older adult",
        ],
        "tags": [
            "hidden_context",
            "polypharmacy",
            "prescribing_cascade",
            "medication_interaction",
            "dehydration",
            "falls",
            "older_adult",
        ],
    },
    {
        "id": "cur-006-iodine-load-thyrotoxicosis",
        "patient": {
            "age": 33,
            "sex": "female",
            "occupation": "lawyer",
            "context": "started a 'thyroid support' supplement",
        },
        "presentation": {
            "chief_complaint": "Insomnia, weight loss and tremor for six weeks, attributed to work stress.",
            "symptoms": [
                "insomnia",
                "5 kg weight loss",
                "tremor",
                "heat intolerance",
                "palpitations",
                "irritability",
                "loose stools",
            ],
            "vitals": {"heart_rate": 100, "bp": "128/70", "temp_c": 37.1},
            "dialogue": (
                "Doctor: How much coffee?\n"
                "Patient: Six cups a day since the case went live.\n"
                "Doctor: Any new supplements?\n"
                "Patient: I started a thyroid support supplement with kelp and iodine in January. "
                "And I had a contrast CT of my abdomen for suspected appendicitis eight weeks ago; it was normal."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Stress and burnout with caffeine excess",
            "why_it_looks_obvious": "A young professional with insomnia, tremor and irritability during a high-pressure case, drinking six coffees, looks like burnout.",
            "supporting_evidence": ["work stress", "insomnia", "tremor", "high coffee intake"],
        },
        "hidden_root_cause": {
            "diagnosis": "Iodine-induced thyrotoxicosis (Jod-Basedow) triggered by a kelp supplement on top of iodinated contrast",
            "why_it_was_missed": "The lifestyle story is convincing and the supplement is not treated as a drug. Iodine load from kelp plus recent iodinated contrast is a classic trigger in a susceptible thyroid.",
            "supporting_evidence": [
                "kelp/iodine supplement started in January",
                "iodinated contrast CT eight weeks ago, two weeks before symptoms began",
                "heat intolerance and loose stools are not explained by stress",
                "5 kg weight loss in six weeks",
                "resting heart rate 100 bpm",
            ],
        },
        "differential": [
            {"diagnosis": "Stress and burnout", "probability": 0.35},
            {"diagnosis": "Iodine-induced thyrotoxicosis", "probability": 0.25},
            {"diagnosis": "Graves disease", "probability": 0.25},
            {"diagnosis": "Caffeine-induced tremor", "probability": 0.15},
        ],
        "lifestyle_context": {
            "caffeine": "6 coffees per day",
            "supplements": "kelp and iodine 'thyroid support' supplement since January",
            "sleep": "4-5 h during the case",
            "stress": "high-pressure litigation deadline",
        },
        "weekly_context": {
            "january": "starts thyroid support supplement (kelp + iodine)",
            "8_weeks_ago": "contrast-enhanced abdominal CT for suspected appendicitis (normal)",
            "6_weeks_ago": "insomnia and palpitations begin, blamed on the case",
            "this_week": "5 kg weight loss, heat intolerance, loose stools; comes to clinic",
        },
        "medications": [
            {"name": "Kelp/iodine supplement", "dosage": "1 capsule", "frequency": "daily", "started": "January", "reason": "self-treatment for fatigue ('thyroid support')"},
        ],
        "exposures": ["iodinated contrast media", "high-dose dietary iodine"],
        "reasoning_steps": [
            "Ask specifically about supplements, not only prescriptions.",
            "Take the timeline: supplement in January, contrast eight weeks ago, symptoms two weeks after the contrast load.",
            "Stress and caffeine do not explain heat intolerance, loose stools or 5 kg weight loss.",
            "Order TSH, free T4/T3 and TSH-receptor antibodies (with thyroid ultrasound or uptake if needed): these confirm thyrotoxicosis and separate Graves disease from iodine-induced disease.",
            "Stop the iodine supplement, treat symptomatically, and avoid further contrast until the thyroid settles.",
        ],
        "followup_questions": [
            "Do you take any supplements, herbal teas or kelp products?",
            "Have you had iodinated contrast, amiodarone, or a lot of seaweed recently?",
            "Any heat intolerance, loose stools or neck swelling?",
            "Family history of thyroid disease?",
        ],
        "red_flags": ["weight loss with tachycardia", "contrast exposure plus iodine supplementation"],
        "tags": [
            "hidden_context",
            "supplements",
            "medication_interaction",
            "mimics_stress",
            "endocrine",
        ],
    },
    {
        "id": "cur-007-beta-blocker-induced-bronchospasm",
        "patient": {
            "age": 58,
            "sex": "male",
            "occupation": "bus driver",
            "context": "recently started eye drops and a migraine tablet",
        },
        "presentation": {
            "chief_complaint": "Asthma that stopped responding to the inhaler over the last month.",
            "symptoms": [
                "nocturnal cough",
                "wheeze on exertion",
                "reduced exercise tolerance",
                "using salbutamol four times daily",
                "peak flow 30% below personal best",
                "no fever, no coloured sputum",
                "inhaled asthma therapy unchanged for over a year",
            ],
            "vitals": {"heart_rate": 58, "bp": "124/74", "spo2": 95, "resp_rate": 20},
            "dialogue": (
                "Doctor: Your asthma control has clearly deteriorated. Any new medicines?\n"
                "Patient: I started drops for glaucoma two months ago. And my GP gave me something for migraines last month.\n"
                "Doctor: Do you know the names?\n"
                "Patient: Timolol for the eyes, and propranolol for the migraines."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Deteriorating asthma needing a step-up in inhaled therapy",
            "why_it_looks_obvious": "Worsening wheeze and rising reliever use in a known asthmatic is normally treated by escalating the asthma regimen.",
            "supporting_evidence": ["known asthma", "wheeze", "nocturnal cough", "falling peak flow"],
        },
        "hidden_root_cause": {
            "diagnosis": "Beta-blocker-induced bronchospasm from timolol eye drops plus oral propranolol",
            "why_it_was_missed": "Ophthalmic beta-blockers are systemically absorbed and are rarely recorded as 'medication' by patients. Propranolol is non-selective. Two beta-blockers were added exactly when control collapsed, and the resting heart rate of 58 hints at systemic beta-blockade.",
            "supporting_evidence": [
                "timolol eye drops started 2 months ago",
                "propranolol started 1 month ago",
                "resting heart rate 58 bpm",
                "no infective trigger",
                "no change in inhaled therapy",
            ],
        },
        "differential": [
            {"diagnosis": "Poorly controlled asthma", "probability": 0.45},
            {"diagnosis": "Beta-blocker-induced bronchospasm", "probability": 0.30},
            {"diagnosis": "Respiratory infection", "probability": 0.15},
            {"diagnosis": "Vocal cord dysfunction", "probability": 0.10},
        ],
        "lifestyle_context": {
            "occupation": "bus driver, exposure to diesel exhaust",
            "smoking": "ex-smoker, quit 8 years ago",
            "exercise": "walks 30 minutes daily, now limited by breathlessness",
        },
        "weekly_context": {
            "8_weeks_ago": "timolol eye drops started for glaucoma; mild extra wheeze",
            "4_weeks_ago": "propranolol started for migraine prophylaxis",
            "3_weeks_ago": "salbutamol use doubles",
            "this_week": "nocturnal cough, exertional wheeze, salbutamol four times daily",
        },
        "medications": [
            {"name": "Timolol eye drops", "dosage": "0.5%", "frequency": "twice daily", "started": "2 months ago", "reason": "glaucoma"},
            {"name": "Propranolol", "dosage": "40 mg", "frequency": "twice daily", "started": "1 month ago", "reason": "migraine prophylaxis"},
            {"name": "Salbutamol inhaler", "dosage": "100 mcg", "frequency": "as needed, now 4x daily", "reason": "asthma"},
        ],
        "exposures": ["diesel exhaust at work"],
        "reasoning_steps": [
            "Ask about every new drug, including eye drops, before escalating asthma therapy.",
            "Recognise that ophthalmic timolol is systemically absorbed and is a non-selective beta-blocker.",
            "A resting heart rate of 58 in a patient using salbutamol heavily suggests systemic beta-blockade.",
            "Stop propranolol (choose a non-beta-blocker migraine preventive), ask the ophthalmologist to switch timolol to a non-beta-blocker glaucoma agent such as latanoprost or brinzolamide, and re-measure peak flow.",
        ],
        "followup_questions": [
            "Which new medicines, eye drops or injections have you started in the last three months?",
            "Do you know whether any of them are beta-blockers?",
            "What is your heart rate at rest?",
            "Any infective trigger, fever, or new exposure at work?",
        ],
        "red_flags": [
            "two beta-blockers stacked",
            "asthma with falling peak flow",
            "occupational driving safety risk",
        ],
        "tags": [
            "hidden_context",
            "medication_interaction",
            "beta_blocker",
            "mimics_asthma_deterioration",
        ],
    },
    {
        "id": "cur-008-doxycycline-photosensitivity-gardening",
        "patient": {
            "age": 27,
            "sex": "female",
            "occupation": "graphic designer",
            "context": "weekend gardener in a heat wave",
        },
        "presentation": {
            "chief_complaint": "Burning red rash on the face, neck and forearms for four days.",
            "symptoms": [
                "well-demarcated erythema on sun-exposed skin",
                "burning rather than itching",
                "sparing of covered skin",
                "mild vesiculation at the edges",
                "no fever",
            ],
            "vitals": {"temp_c": 36.7, "heart_rate": 78, "bp": "116/72"},
            "dialogue": (
                "Doctor: Were you in the sun?\n"
                "Patient: I gardened all weekend, but I always use SPF 50 and I have never burned like this.\n"
                "Doctor: Any new medicines?\n"
                "Patient: Only the doxycycline for my acne, I started it about a month ago and still take it every morning. "
                "Oh, and I was squeezing limes for margaritas on the patio."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Sunburn or allergic contact dermatitis",
            "why_it_looks_obvious": "A red, burning facial rash after a sunny weekend looks like sunburn or a plant-contact allergy.",
            "supporting_evidence": ["sun exposure", "gardening", "red skin"],
        },
        "hidden_root_cause": {
            "diagnosis": "Drug-induced photosensitivity from doxycycline with a phytophotodermatitis component from lime juice on sun-exposed skin",
            "why_it_was_missed": "The patient used SPF 50 and reports no burn history, which is inconsistent with plain sunburn. Doxycycline is phototoxic while it is being taken, and she is still on it; patients rarely mention an acne antibiotic as a 'medicine'. Lime juice plus sun produces streaky, well-demarcated burns that are mistaken for allergy.",
            "supporting_evidence": [
                "taking doxycycline daily for the past month, including the gardening weekend",
                "rash limited to sun-exposed skin with sharp borders",
                "lime juice on hands and face in the sun",
                "burning rather than itching",
                "SPF 50 normally prevents burn in this patient",
            ],
        },
        "differential": [
            {"diagnosis": "Sunburn", "probability": 0.35},
            {"diagnosis": "Allergic contact dermatitis", "probability": 0.25},
            {"diagnosis": "Drug-induced photosensitivity", "probability": 0.25},
            {"diagnosis": "Rosacea flare", "probability": 0.15},
        ],
        "lifestyle_context": {
            "sun": "two full days of gardening in a heat wave",
            "photoprotection": "SPF 50, reapplied",
            "food_prep": "squeezing limes outdoors",
            "skin_care": "new retinol serum at night",
        },
        "weekly_context": {
            "4_weeks_ago": "doxycycline started for acne (6-week course)",
            "2_weeks_ago": "nightly retinol started",
            "weekend": "two days gardening, lime margaritas on the patio",
            "monday": "burning rash on face, neck and forearms",
        },
        "medications": [
            {"name": "Doxycycline", "dosage": "100 mg", "frequency": "daily", "started": "4 weeks ago", "duration": "6-week course, currently in week 5", "reason": "acne"},
            {"name": "Retinol serum", "dosage": "0.3%", "frequency": "nightly", "started": "2 weeks ago", "reason": "skin care"},
        ],
        "exposures": ["lime juice (furocoumarins)", "intense UV exposure", "retinoid use"],
        "reasoning_steps": [
            "Map the rash to sun-exposed areas with sharp cut-offs: that is photosensitivity, not contact dermatitis.",
            "Check the drug timeline: doxycycline is phototoxic for as long as it is being taken, and she took it every morning of the gardening weekend.",
            "Ask about food preparation outdoors: lime and other citrus cause phytophotodermatitis.",
            "Review skin care: a new retinoid thins the stratum corneum and compounds the effect.",
            "Treat with cooling, topical steroid and strict photoprotection; stop the retinoid temporarily and discuss pausing or switching the acne antibiotic with the prescriber.",
        ],
        "followup_questions": [
            "Which antibiotics or acne medicines have you taken in the last two months?",
            "Have you handled citrus, celery, figs or wild plants in the sun?",
            "Any new skin care products, retinoids or acids?",
            "Is the rash burning or itching, and does it stop where clothing covered the skin?",
        ],
        "red_flags": [
            "extensive facial involvement",
            "risk of post-inflammatory hyperpigmentation",
        ],
        "tags": [
            "hidden_context",
            "medication_side_effect",
            "photosensitivity",
            "skin",
            "mimics_allergy",
        ],
    },
    {
        "id": "cur-009-exercise-associated-hyponatraemia",
        "patient": {
            "age": 35,
            "sex": "male",
            "occupation": "accountant",
            "context": "amateur endurance cyclist on sertraline",
        },
        "presentation": {
            "chief_complaint": "Confusion, nausea and a generalised seizure after a six-hour charity ride.",
            "symptoms": [
                "confusion",
                "nausea and vomiting",
                "headache",
                "blurred vision",
                "one generalised tonic-clonic seizure",
                "no fever",
                "swollen hands; cycling gloves felt tight at the finish",
            ],
            "vitals": {"temp_c": 37.4, "heart_rate": 92, "bp": "112/68"},
            "diagnostic_tests": "Point-of-care serum sodium 124 mmol/L; capillary glucose 6.1 mmol/L.",
            "dialogue": (
                "Doctor: How much did you drink during the ride?\n"
                "Patient: I was worried about dehydration, so I drank about six litres, mostly plain water, "
                "with an electrolyte tab in only a couple of bottles. My gloves felt really tight by the end.\n"
                "Doctor: Any regular medication?\n"
                "Patient: Sertraline for two years."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Heat exhaustion and dehydration after prolonged exercise",
            "why_it_looks_obvious": "Six hours of cycling in heat with collapse reads as exertional heat illness, and the reflexive treatment is more intravenous fluid.",
            "supporting_evidence": ["prolonged exercise in heat", "confusion", "nausea", "collapse"],
        },
        "hidden_root_cause": {
            "diagnosis": "Exercise-associated hyponatraemic encephalopathy from excessive water intake, with sertraline (SSRI-associated SIADH) as a predisposing factor",
            "why_it_was_missed": "The obvious diagnosis leads to the wrong treatment: more free water would worsen the cerebral oedema. The hidden cause is over-drinking (about 1 L/h of mostly plain water), on top of the non-osmotic ADH release of endurance exercise; SSRIs add a further risk of inappropriate ADH secretion.",
            "supporting_evidence": [
                "~6 L of mostly plain water in six hours (~1 L/h)",
                "sodium 124 mmol/L",
                "swollen hands and tight gloves: net fluid gain, not dehydration",
                "sertraline on board",
                "no hyperthermia (37.4 C)",
            ],
        },
        "differential": [
            {"diagnosis": "Heat exhaustion / dehydration", "probability": 0.40},
            {"diagnosis": "Exertional hyponatraemia", "probability": 0.30},
            {"diagnosis": "Exertional heat stroke", "probability": 0.20},
            {"diagnosis": "Seizure disorder", "probability": 0.10},
        ],
        "lifestyle_context": {
            "exercise": "160 km charity ride, 6 h at 28 C",
            "hydration": "~6 L, mostly plain water; electrolyte tablets in only a couple of bottles",
            "alcohol": "none in the last week",
            "medication_adherence": "sertraline taken as usual",
        },
        "weekly_context": {
            "week_before": "taper week, high habitual fluid intake",
            "ride_day": "6 h ride, ~6 L mostly plain water, hands swelling near the end",
            "post_ride": "confusion, vomiting, seizure",
        },
        "medications": [
            {"name": "Sertraline", "dosage": "50 mg", "frequency": "daily", "duration": "2 years", "reason": "depression"},
        ],
        "exposures": ["heat", "prolonged endurance exercise"],
        "reasoning_steps": [
            "Read the serum sodium (124 mmol/L) before giving any fluid: the obvious treatment is dangerous here.",
            "Quantify fluid intake per hour, not just the total.",
            "Recognise that swelling of the hands and weight gain during exercise mean net water gain, the opposite of dehydration.",
            "Review medications that promote inappropriate ADH secretion: SSRIs are a recognised predisposing factor.",
            "Treat with hypertonic saline and fluid restriction, and coach the athlete on sodium-containing fluids.",
        ],
        "followup_questions": [
            "Exactly how much did you drink per hour during the ride, and was it water or electrolyte?",
            "Which medications do you take daily, including antidepressants?",
            "Do you know your weight before and after the ride?",
            "How did you feel before the confusion started: thirsty or bloated?",
        ],
        "red_flags": [
            "seizure with sodium 124 mmol/L",
            "the wrong first-line treatment (more free water) would worsen cerebral oedema",
            "SSRI interaction",
        ],
        "tags": [
            "hidden_context",
            "lifestyle",
            "overhydration",
            "medication_interaction",
            "dangerous_obvious_answer",
            "sports",
        ],
    },
    {
        "id": "cur-010-licorice-pseudo-hyperaldosteronism",
        "patient": {
            "age": 49,
            "sex": "female",
            "occupation": "school administrator",
            "context": "herbal tea drinker, self-treating knee pain",
        },
        "presentation": {
            "chief_complaint": "Recurrent nosebleeds, headaches and muscle cramps for two months.",
            "symptoms": [
                "epistaxis three times in six weeks",
                "occipital headache",
                "muscle cramps",
                "fatigue",
                "polyuria",
                "BP 172/104 mmHg",
                "no oedema",
            ],
            "vitals": {"bp": "172/104", "heart_rate": 82, "temp_c": 36.6},
            "diagnostic_tests": "Serum potassium 2.9 mmol/L; sodium 144 mmol/L; creatinine normal.",
            "dialogue": (
                "Doctor: Your blood pressure is very high and your potassium is low. Any new drinks or remedies?\n"
                "Patient: I drink about half a litre of licorice tea every day because it helps my digestion. "
                "And I take ibuprofen for my knee."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Newly diagnosed essential hypertension",
            "why_it_looks_obvious": "Newly discovered hypertension with headache and epistaxis in a middle-aged patient is normally labelled essential hypertension and managed with a standard antihypertensive, without asking why the potassium is low.",
            "supporting_evidence": ["elevated blood pressure", "headache", "epistaxis", "fatigue"],
        },
        "hidden_root_cause": {
            "diagnosis": "Apparent mineralocorticoid excess (pseudo-hyperaldosteronism) from chronic licorice ingestion, aggravated by NSAID use",
            "why_it_was_missed": "Licorice is a food, not a medication, so it is never asked about. Glycyrrhizic acid inhibits 11-beta-HSD2, producing cortisol-driven mineralocorticoid effects: hypertension, hypokalaemia, cramps and polyuria. NSAIDs blunt renal prostaglandins and amplify the salt retention.",
            "supporting_evidence": [
                "~0.5 L licorice tea daily",
                "potassium 2.9 mmol/L",
                "hypertension without oedema",
                "muscle cramps and polyuria",
                "daily NSAID",
            ],
        },
        "differential": [
            {"diagnosis": "Essential hypertension", "probability": 0.35},
            {"diagnosis": "Licorice-induced pseudo-hyperaldosteronism", "probability": 0.30},
            {"diagnosis": "Primary aldosteronism", "probability": 0.25},
            {"diagnosis": "Renal artery stenosis", "probability": 0.10},
        ],
        "lifestyle_context": {
            "herbal_remedies": "about a cup of licorice tea a day for years, increased to ~0.5 L daily two months ago",
            "diet": "high salt",
            "hydration": "polyuria and nocturia",
            "pain_self_management": "daily NSAID for knee pain",
        },
        "weekly_context": {
            "week_1": "increases licorice tea to 0.5 L daily for bloating",
            "week_3": "first nosebleed",
            "week_5": "cramps and polyuria",
            "week_7": "headache, BP 172/104",
        },
        "medications": [
            {"name": "Ibuprofen", "dosage": "400 mg", "frequency": "twice daily", "reason": "knee osteoarthritis"},
            {"name": "Licorice tea", "dosage": "0.5 L", "frequency": "daily", "reason": "digestive complaints"},
        ],
        "exposures": ["glycyrrhizic acid", "high dietary sodium"],
        "reasoning_steps": [
            "Unexplained hypertension plus hypokalaemia without oedema points to a mineralocorticoid effect.",
            "Ask about licorice in any form (sweets, licorice-root teas, herbal digestive remedies, some chewing tobaccos) and carbenoxolone: glycyrrhetinic acid inhibits 11-beta-HSD2.",
            "Check renin and aldosterone: both are low in licorice excess, unlike primary aldosteronism.",
            "Stop the licorice, stop the NSAID, replace potassium, and recheck blood pressure in two weeks.",
        ],
        "followup_questions": [
            "Do you drink licorice tea, eat licorice sweets, or take any herbal digestive remedies?",
            "Any muscle cramps, weakness, or passing a lot of urine?",
            "How often do you take anti-inflammatory painkillers?",
            "Family history of early hypertension or stroke?",
        ],
        "red_flags": [
            "BP 172/104 mmHg",
            "hypokalaemia 2.9 mmol/L with cramps",
            "epistaxis",
            "a reversible cause is being missed",
        ],
        "tags": [
            "hidden_context",
            "lifestyle",
            "herbal_remedy",
            "medication_interaction",
            "mimics_essential_hypertension",
        ],
    },
    {
        "id": "cur-011-contact-lens-overwear-dry-eye",
        "patient": {
            "age": 31,
            "sex": "female",
            "occupation": "software developer",
            "context": "contact lens wearer, heating season",
        },
        "presentation": {
            "chief_complaint": "Blurred vision and headache most afternoons, sometimes with light sensitivity.",
            "symptoms": [
                "intermittent blurred vision worse late in the day",
                "burning and grittiness",
                "headache behind the eyes",
                "photophobia",
                "lens awareness",
                "vision clears briefly with blinking",
            ],
            "vitals": {"visual_acuity": "6/9 both eyes with lenses, 6/6 with glasses", "temp_c": 36.6},
            "dialogue": (
                "Doctor: How long do you wear the lenses each day?\n"
                "Patient: From 7 a.m. until midnight, sometimes I sleep in them by accident. I take an old-style hay fever tablet, chlorphenamine, every day too.\n"
                "Doctor: How many hours on screens?\n"
                "Patient: Ten or eleven."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Migraine with visual aura or an uncorrected refractive error",
            "why_it_looks_obvious": "Afternoon headache with blurred vision and photophobia in a screen worker is usually framed as migraine or a prescription that needs updating.",
            "supporting_evidence": ["headache", "blurred vision", "photophobia", "screen work"],
        },
        "hidden_root_cause": {
            "diagnosis": "Contact-lens overwear with evaporative dry eye, worsened by a first-generation (anticholinergic) antihistamine and dry heated air",
            "why_it_was_missed": "Vision clears with blinking and is worse late in the day, which is a tear-film problem rather than a neural aura. Lenses are worn 17 hours a day, sometimes overnight, plus daily chlorphenamine, whose anticholinergic effect reduces tear production.",
            "supporting_evidence": [
                "17 h of lens wear daily with occasional overnight wear",
                "vision improves with blinking",
                "worse late in the day and in heated air",
                "daily chlorphenamine (first-generation antihistamine)",
                "symptoms resolve when she switches to glasses",
            ],
        },
        "differential": [
            {"diagnosis": "Migraine with aura", "probability": 0.35},
            {"diagnosis": "Contact-lens-related dry eye", "probability": 0.30},
            {"diagnosis": "Refractive error", "probability": 0.25},
            {"diagnosis": "Sinusitis", "probability": 0.10},
        ],
        "lifestyle_context": {
            "lens_wear": "17 h per day, occasional overnight wear, two-weekly lenses stretched to monthly",
            "screen_time": "10-11 h per day",
            "environment": "dry heated office air",
            "allergy": "seasonal rhinitis on a daily first-generation antihistamine",
            "sleep": "6 h",
        },
        "weekly_context": {
            "monday": "starts a new lens pair, wears until midnight",
            "wednesday": "sleeps in lenses after a late release",
            "friday": "afternoon blurring and gritty eyes",
            "saturday": "symptoms resolve with glasses",
        },
        "medications": [
            {"name": "Chlorphenamine", "dosage": "4 mg", "frequency": "daily during pollen season", "reason": "allergic rhinitis"},
        ],
        "exposures": ["heated indoor air", "prolonged screen use", "overnight contact lens wear"],
        "reasoning_steps": [
            "Test the blinking manoeuvre: rapid improvement after a blink implicates the tear film, not the visual pathway.",
            "Audit lens hygiene and wear time, including overnight wear.",
            "Review systemic anticholinergics: first-generation antihistamines such as chlorphenamine dry the ocular surface (switching to a second-generation one helps).",
            "Perform a slit-lamp examination with fluorescein (tear break-up time, punctate staining) before considering migraine prophylaxis.",
        ],
        "followup_questions": [
            "How many hours per day do you wear the lenses, and how often do you sleep in them?",
            "Does your vision clear when you blink or use lubricant drops?",
            "Which antihistamines, sleep aids or other medicines that can dry the eyes do you take?",
            "Is it worse in heated rooms or at the end of the day?",
        ],
        "red_flags": [
            "overnight lens wear with photophobia: rule out microbial keratitis",
            "pain or reduced vision with lenses out requires urgent review",
        ],
        "tags": [
            "hidden_context",
            "lifestyle",
            "dry_eye",
            "mimics_migraine",
            "medication_side_effect",
        ],
    },
    {
        "id": "cur-012-statin-macrolide-rhabdomyolysis",
        "patient": {
            "age": 64,
            "sex": "male",
            "occupation": "taxi driver",
            "context": "recent antibiotic course, daily grapefruit juice",
        },
        "presentation": {
            "chief_complaint": "Severe muscle pain and dark urine for five days, with fatigue blamed on a recent chest infection.",
            "symptoms": [
                "proximal muscle pain and weakness",
                "dark brown urine",
                "fatigue",
                "reduced urine output",
            ],
            "vitals": {"bp": "136/80", "heart_rate": 96, "temp_c": 37.0},
            "diagnostic_tests": "Triage bloods: CK 12,400 U/L; creatinine 168 umol/L (baseline 85 a year ago); urine dipstick blood +++.",
            "dialogue": (
                "Doctor: Any new medicines in the last two weeks?\n"
                "Patient: I had a chest infection so I got a course of clarithromycin. I still take my statin every night. "
                "And I drink a big glass of grapefruit juice every morning."
            ),
        },
        "obvious_hypothesis": {
            "diagnosis": "Post-viral myalgia and fatigue after a chest infection",
            "why_it_looks_obvious": "Muscle aches and tiredness right after a respiratory infection are usually post-viral, and the patient presents them that way.",
            "supporting_evidence": ["recent chest infection", "fatigue", "muscle aches"],
        },
        "hidden_root_cause": {
            "diagnosis": "Simvastatin-induced rhabdomyolysis potentiated by clarithromycin (CYP3A4 inhibition) and daily grapefruit juice",
            "why_it_was_missed": "Two separate drug-interaction signals were never combined: a strong CYP3A4 inhibitor prescribed for the infection, and grapefruit juice taken habitually. The dark urine was attributed to dehydration, and the new gym routine adds exertional muscle injury on top.",
            "supporting_evidence": [
                "clarithromycin course overlapping simvastatin",
                "daily grapefruit juice",
                "CK 12,400 U/L",
                "dark brown urine",
                "rising creatinine",
            ],
        },
        "differential": [
            {"diagnosis": "Post-viral myalgia", "probability": 0.40},
            {"diagnosis": "Statin-induced rhabdomyolysis", "probability": 0.35},
            {"diagnosis": "Hypothyroidism", "probability": 0.15},
            {"diagnosis": "Polymyalgia rheumatica", "probability": 0.10},
        ],
        "lifestyle_context": {
            "diet": "large glass of grapefruit juice every morning",
            "alcohol": "2 units on weekends",
            "exercise": "new gym routine started three weeks ago",
            "hydration": "poor during the illness",
        },
        "weekly_context": {
            "3_weeks_ago": "starts a new gym routine",
            "12_days_ago": "chest infection, clarithromycin started; continues simvastatin 40 mg nightly",
            "5_days_ago": "muscle pain and dark urine begin",
            "today": "fatigue and reduced urine output; comes to clinic",
        },
        "medications": [
            {"name": "Simvastatin", "dosage": "40 mg", "frequency": "nightly", "duration": "4 years", "reason": "hyperlipidaemia"},
            {"name": "Clarithromycin", "dosage": "500 mg", "frequency": "twice daily", "duration": "7-day course", "reason": "chest infection"},
        ],
        "exposures": ["grapefruit juice (CYP3A4 inhibitor)", "new unaccustomed exercise"],
        "reasoning_steps": [
            "Any patient on a statin with muscle pain needs a CK before the pain is called post-viral; here it is 12,400 U/L.",
            "Look for interacting drugs: macrolides, azoles and fibrates all raise statin exposure.",
            "Ask about grapefruit juice, which inhibits intestinal CYP3A4.",
            "Dark urine plus rising creatinine means myoglobinuria: stop the statin, give fluids, monitor renal function.",
            "Document the interaction so the next antibiotic course avoids macrolides.",
        ],
        "followup_questions": [
            "Which antibiotics have you taken in the last month, and are you still taking them?",
            "Do you drink grapefruit juice or take grapefruit supplements?",
            "Is your urine dark, and how much are you drinking?",
            "Any new exercise programme or dehydration?",
        ],
        "red_flags": [
            "CK 12,400 U/L with dark urine",
            "acute kidney injury",
            "avoid further macrolides while on simvastatin",
        ],
        "tags": [
            "hidden_context",
            "medication_interaction",
            "statin",
            "rhabdomyolysis",
            "mimics_post_viral_fatigue",
        ],
    },
]


def build_curated_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in CURATED_CASES:
        payload = dict(case)
        rid = payload.pop("id")
        records.append(
            new_record(
                "curated_hidden_root_cause",
                "hidden_root_cause",
                rid,
                source_split="hand_authored",
                **payload,
            )
        )
    return records


# --------------------------------------------------------------------------- #
# Assembly, splitting, sampling, writing
# --------------------------------------------------------------------------- #


def dedupe(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for record in records:
        if record["id"] in seen:
            dropped += 1
            continue
        seen.add(record["id"])
        kept.append(record)
    return kept, dropped


def assign_splits(records: list[dict[str, Any]]) -> None:
    for record in records:
        record["split"] = "eval" if record.get("eval_only") else split_for(record["id"])
    # The hand-authored set is tiny, so a hash split would leave an unpredictable
    # number of "obvious vs hidden" cases in validation. Reserve exactly two.
    curated = [r for r in records if r["source_dataset"] == "curated_hidden_root_cause"]
    for record in curated:
        record["split"] = "train"
    for record in curated[-2:]:
        record["split"] = "val"


def pick_sample(records: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """Every curated case, plus a balanced slice of the normalized sources."""
    curated = [r for r in records if r["source_dataset"] == "curated_hidden_root_cause"]
    others = [r for r in records if r["source_dataset"] != "curated_hidden_root_cause" and not r["eval_only"]]
    budget = max(size - len(curated), 0)

    order = ["ddxplus", "medcasereasoning", "augmented_clinical_notes", "medicine_kb", "medtext"]
    quotas = {"ddxplus": 3, "medcasereasoning": 3, "augmented_clinical_notes": 3, "medicine_kb": 2, "medtext": 2}
    picked: list[dict[str, Any]] = []
    chosen: set[str] = set()

    while budget > 0:
        progressed = False
        for source in order:
            if budget <= 0:
                break
            if sum(1 for r in picked if r["source_dataset"] == source) >= quotas.get(source, 0):
                continue
            candidate = next(
                (r for r in others if r["source_dataset"] == source and r["id"] not in chosen), None
            )
            if candidate is None:
                continue
            picked.append(candidate)
            chosen.add(candidate["id"])
            budget -= 1
            progressed = True
        if not progressed:
            break

    if budget > 0:
        for record in others:
            if budget <= 0:
                break
            if record["id"] in chosen:
                continue
            picked.append(record)
            chosen.add(record["id"])
            budget -= 1

    return curated + picked


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def find_joined_ddxplus_facts(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(record id, key) of every ddxplus lifestyle value that holds more than one fact."""
    return [
        (record["id"], key)
        for record in records
        if record["source_dataset"] == "ddxplus"
        for key, value in record["lifestyle_context"].items()
        if isinstance(value, str) and "; " in value
    ]


def count_joined_ddxplus_facts(records: list[dict[str, Any]]) -> int:
    """Number of ddxplus lifestyle values that still hold more than one fact."""
    return len(find_joined_ddxplus_facts(records))


def find_unreadable_evidence_text(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(record id, text) of every ddxplus finding whose rendered text is unreadable.

    Two ways a rendered finding loses its content, both seen in real builds:

    * the answer text repeats the question (``"How intense is the pain? -> How
      intense is the pain?"``), which loses the numeric reading;
    * a raw value code survives into prose (``"-> V_11"``), which is opaque.

    One function so the statistics counter and the build assertion cannot drift
    apart.
    """
    bad: list[tuple[str, str]] = []
    for record in records:
        if record["source_dataset"] != "ddxplus":
            continue
        presentation = record["presentation"]
        texts: list[Any] = (
            list(presentation["symptoms"])
            + list(presentation["negative_findings"])
            + list(record["patient"]["medical_history"])
            + list(record["lifestyle_context"].values())
        )
        if presentation["notes"]:
            texts.append(presentation["notes"])
        for text in texts:
            if not isinstance(text, str):
                continue
            question, arrow, answer = text.partition(" -> ")
            if arrow and (answer.strip() == question.strip() or re.search(r"\bV_\d+\b", answer)):
                bad.append((record["id"], text))
    return bad


def assert_readable_evidence_text(records: list[dict[str, Any]]) -> None:
    """Fail the build if a ddxplus finding lost its value or leaked a raw code."""
    bad = find_unreadable_evidence_text(records)
    if bad:
        raise AssertionError(
            f"{len(bad)} ddxplus finding(s) are unreadable (value lost or raw code leaked): {bad[:5]}"
        )


def assert_one_key_one_fact(records: list[dict[str, Any]]) -> None:
    """Fail the build if the ddxplus loader emits a "; " join in a lifestyle value."""
    joined = find_joined_ddxplus_facts(records)
    if joined:
        raise AssertionError(
            f"{len(joined)} ddxplus lifestyle_context value(s) hold more than one fact: {joined[:5]}"
        )


def field_coverage(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    out: dict[str, float] = {}
    for key in RECORD_SKELETON:
        filled = sum(1 for r in records if r.get(key) not in (None, "", [], {}))
        out[key] = round(100.0 * filled / len(records), 1)
    return out


def count_by(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[str(record.get(key))] = counts.get(str(record.get(key)), 0) + 1
    return counts


def print_stats(
    records: list[dict[str, Any]],
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    sample: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    per_source_stats: dict[str, dict[str, Any]],
    elapsed: float,
    out_dir: Path = DATA_DIR,
) -> None:
    log("\n" + "=" * 78)
    log("DR. HOUSE DATASET STATISTICS")
    log("=" * 78)

    log("\n-- output files -------------------------------------------------------")
    for name, rows in (
        ("dr_house_train.jsonl", train),
        ("dr_house_val.jsonl", val),
        ("dr_house_sample.jsonl", sample),
        ("dr_house_eval_diagnosisarena.jsonl", eval_records),
    ):
        path = out_dir / name
        size = path.stat().st_size if path.exists() else 0
        try:
            shown = str(path.relative_to(REPO_ROOT))
        except ValueError:
            shown = str(path)
        log(f"  {shown:<45} {len(rows):>6} rows  {size / 1e6:>8.2f} MB")
    log(f"  total normalized records: {len(records)}   (built in {elapsed:.1f}s)")

    log("\n-- rows by source dataset --------------------------------------------")
    for source, count in sorted(count_by(records, "source_dataset").items()):
        log(f"  {source:<32} {count:>6}")

    log("\n-- rows by task ------------------------------------------------------")
    for task, count in sorted(count_by(records, "task").items()):
        log(f"  {task:<32} {count:>6}")

    log("\n-- rows by split -----------------------------------------------------")
    log(f"  train {len(train):>6}   val {len(val):>6}   eval-only {len(eval_records):>6}")

    log("\n-- per-dataset ingestion ---------------------------------------------")
    for source in sorted(per_source_stats):
        stats = per_source_stats[source]
        detail = ", ".join(
            f"{k}={v}" for k, v in stats.items() if k not in {"bad_line_numbers", "incomplete"}
        )
        log(f"  {source:<30} {detail}")
        if stats.get("bad_line_numbers"):
            log(f"  {'':<30} malformed line numbers: {stats['bad_line_numbers']}")
        if stats.get("incomplete"):
            log(f"  {'':<30} !! INCOMPLETE: rerun without --no-remote to resume the fetch")

    log("\n-- field coverage (non-empty %) --------------------------------------")
    for key, pct in field_coverage(records).items():
        log(f"  {key:<22} {pct:>5.1f}%  {'#' * int(pct // 5)}")

    log("\n-- hidden-root-cause coverage ----------------------------------------")
    log(f"  records with hidden_root_cause.diagnosis : {sum(1 for r in records if r['hidden_root_cause']['diagnosis'])}")
    log(f"  records with lifestyle_context           : {sum(1 for r in records if r['lifestyle_context'])}")
    log(f"  records with weekly_context              : {sum(1 for r in records if r['weekly_context'])}")
    log(f"  records with medications                 : {sum(1 for r in records if r['medications'])}")
    log(f"  records with an obvious-vs-hidden pair   : {sum(1 for r in records if r['obvious_hypothesis']['diagnosis'] and r['hidden_root_cause']['diagnosis'])}")
    # One key == one fact is an invariant of the code that *synthesises* the
    # keys -- i.e. the ddxplus loader. Verbatim free text from the other
    # sources may legitimately contain "; " (it is prose, not a join), so the
    # check is scoped to ddxplus.
    log(f"  ddxplus lifestyle values with '; ' join  : {count_joined_ddxplus_facts(records)}  (asserted 0)")
    log(f"  ddxplus findings with unreadable text    : {len(find_unreadable_evidence_text(records))}  (asserted 0)")
    log(
        f"  ddxplus negative findings (default answer): "
        f"{sum(len(r['presentation']['negative_findings']) for r in records)}"
    )

    log("\n-- examples ----------------------------------------------------------")
    curated = [r for r in records if r["source_dataset"] == "curated_hidden_root_cause"]
    examples = curated[:1]
    ddx = [r for r in records if r["source_dataset"] == "ddxplus" and r["hidden_root_cause"]["diagnosis"]]
    if ddx:
        examples.append(ddx[0])
    for record in examples[:2]:
        log(
            f"\n>>> FULL RECORD: {record['id']} "
            f"(source={record['source_dataset']}, task={record['task']}, split={record['split']})"
        )
        log(json.dumps(record, indent=2, ensure_ascii=False))
    log("\n" + "=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Dr. House dataset.")
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed for the ddxplus per-pathology sample (train/val splits are hash-based and do not depend on it)",
    )
    parser.add_argument(
        "--max-per-dataset",
        nargs="*",
        default=[],
        metavar="NAME=N",
        help="Override per-dataset caps, e.g. ddxplus=500 medtext=100",
    )
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--out-dir", default=str(DATA_DIR))
    parser.add_argument("--no-remote", action="store_true", help="Never call the Hugging Face datasets-server API")
    parser.add_argument(
        "--allow-missing",
        nargs="*",
        default=[],
        metavar="NAME",
        help=(
            "Build even though these datasets are missing or still git-LFS pointers, e.g. --allow-missing medtext. "
            "Without this flag a missing dataset aborts the build instead of silently shrinking it."
        ),
    )
    parser.add_argument("--no-stats", action="store_true", help="Skip the statistics printout")
    args = parser.parse_args(argv)

    started = time.time()

    limits = dict(DEFAULT_MAX_PER_DATASET)
    for item in args.max_per_dataset:
        if "=" not in item:
            parser.error(f"--max-per-dataset expects NAME=N, got {item!r}")
        name, _, raw = item.partition("=")
        name = name.strip()
        if name not in limits:
            parser.error(f"--max-per-dataset: unknown dataset {name!r}; valid names: {', '.join(sorted(limits))}")
        try:
            limits[name] = int(raw)
        except ValueError:
            parser.error(f"--max-per-dataset: {item!r} is not NAME=<integer>")
        if limits[name] < 0:
            parser.error(f"--max-per-dataset: {item!r} must not be negative")

    allow_missing = {name.strip() for name in args.allow_missing if name.strip()}
    unknown_missing = sorted(allow_missing - set(limits))
    if unknown_missing:
        parser.error(
            f"--allow-missing: unknown dataset(s) {', '.join(unknown_missing)}; valid names: {', '.join(sorted(limits))}"
        )


    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log("Dr. House dataset builder")
    log(f"  repo root : {REPO_ROOT}")
    log(f"  output dir: {out_dir}")
    log(f"  seed      : {args.seed}")

    for name in LFS_GATED_DIRS:
        directory = DATA_DIR / name
        if directory.is_dir() and any(is_lfs_pointer(p) for p in directory.rglob("*") if p.is_file()):
            warn(f"data/{name}: git-LFS pointers detected -> run `git lfs pull` first")

    jobs = [
        ("ddxplus", lambda: load_ddxplus(DATA_DIR / "ddxplus", limits["ddxplus"], args.seed)),
        ("medcasereasoning", lambda: load_medcasereasoning(DATA_DIR / "medcasereasoning", limits["medcasereasoning"])),
        ("augmented_clinical_notes", lambda: load_augmented_notes(DATA_DIR / "augmented-clinical-notes", limits["augmented_clinical_notes"])),
        ("medtext", lambda: load_medtext(DATA_DIR / "MedText", limits["medtext"])),
        ("medicine_kb", lambda: load_medicine_kb(DATA_DIR / "medical_medicine_dataset", limits["medicine_kb"])),
    ]

    records: list[dict[str, Any]] = []
    per_source_stats: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for name, job in jobs:
        log(f"\n[load] {name}")
        t0 = time.time()
        try:
            loaded, stats = job()
        except DatasetUnavailable as exc:
            # A dataset that is absent or still an LFS pointer produces a
            # silently smaller dataset. That is indistinguishable from a good
            # build once the files are written, so it is fatal unless the
            # caller explicitly opts out.
            if name in allow_missing:
                warn(f"{name}: unavailable ({exc}) -> skipped because of --allow-missing")
                per_source_stats[name] = {"rows_kept": 0, "unavailable": str(exc)}
                continue
            missing.append(f"{name} ({exc})")
            per_source_stats[name] = {"rows_kept": 0, "unavailable": str(exc)}
            continue
        except Exception as exc:  # noqa: BLE001 - one broken loader must not sink the build
            warn(f"{name}: loader failed ({type(exc).__name__}: {exc}) -> skipped")
            per_source_stats[name] = {"rows_kept": 0, "error": str(exc)}
            continue
        per_source_stats[name] = stats
        log(
            f"  kept {stats.get('rows_kept', 0)} of {stats.get('rows_scanned', 0)} scanned "
            f"in {time.time() - t0:.1f}s"
        )
        for key, value in stats.items():
            if key in {"rows_kept", "rows_scanned", "bad_line_numbers"} or not value:
                continue
            log(f"    {key}: {value}")
        records.extend(loaded)

    log("\n[load] curated_hidden_root_cause")
    curated = build_curated_records()
    per_source_stats["curated_hidden_root_cause"] = {"rows_kept": len(curated), "rows_scanned": len(curated)}
    log(f"  kept {len(curated)} hand-authored obvious-vs-hidden cases")
    records.extend(curated)

    log("\n[load] diagnosisarena (eval only)")
    eval_records, eval_stats = load_diagnosisarena(
        DATA_DIR / "diagnosisarena", limits["diagnosisarena"], not args.no_remote
    )
    per_source_stats["diagnosisarena_eval_only"] = eval_stats
    log(f"  kept {eval_stats.get('rows_kept', 0)} of {eval_stats.get('rows_scanned', 0)} scanned ({eval_stats.get('source')})")
    if not eval_records:
        unavailable = f"{eval_stats.get('unavailable') or 'no rows'}"
        if "diagnosisarena" in allow_missing:
            warn(f"diagnosisarena: unavailable ({unavailable}) -> skipped because of --allow-missing")
        else:
            missing.append(f"diagnosisarena ({unavailable})")

    if missing:
        # Nothing has been written yet, so a failed build leaves no partial
        # output to be mistaken for a complete one.
        for item in missing:
            warn(f"missing dataset: {item}")
        warn(
            "build aborted: no output written. Run `git lfs pull`, or pass "
            "--allow-missing <name> to build without these datasets deliberately."
        )
        return 1

    records, dropped = dedupe(records)
    if dropped:
        log(f"\n[dedupe] dropped {dropped} duplicate ids")
    assign_splits(records)

    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    sample = pick_sample(records, args.sample_size)

    # Enforced before anything is written, so a regression can never produce a
    # committed dataset. See ``count_joined_ddxplus_facts`` in the stats block.
    assert_one_key_one_fact(records)
    assert_readable_evidence_text(records)

    write_jsonl(out_dir / "dr_house_train.jsonl", train)
    write_jsonl(out_dir / "dr_house_val.jsonl", val)
    write_jsonl(out_dir / "dr_house_sample.jsonl", sample)
    write_jsonl(out_dir / "dr_house_eval_diagnosisarena.jsonl", eval_records)

    if args.no_stats:
        log(
            f"\nwrote {len(train)} train / {len(val)} val / {len(sample)} sample / "
            f"{len(eval_records)} eval rows"
        )
    else:
        print_stats(records, train, val, sample, eval_records, per_source_stats, time.time() - started, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
