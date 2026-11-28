"""Medication knowledge base (darkknight25/medical_medicine_dataset, 700 drugs).

Used for Stage 2: given a patient's current medications, surface side effects
that could masquerade as a new condition.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

from drhouse.config import MEDS_FILE

_STOP = {"the", "and", "of", "in", "a", "an", "to", "for", "with", "or", "on"}


@dataclass
class Medicine:
    id: int
    name: str
    description: str
    uses: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    disclaimer: str = ""

    @property
    def aliases(self) -> list[str]:
        """Name plus parenthetical/brand forms, e.g. 'Paracetamol (Acetaminophen)'."""
        out = {self.name.lower()}
        for part in re.split(r"[()/,]", self.name):
            part = part.strip().lower()
            if part:
                out.add(part)
        return sorted(out)


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in _STOP}


@lru_cache(maxsize=1)
def load_medicines() -> tuple[Medicine, ...]:
    meds: list[Medicine] = []
    with open(MEDS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            meds.append(
                Medicine(
                    id=int(row.get("id", 0)),
                    name=str(row.get("medicine_name", "")),
                    description=str(row.get("description", "")),
                    uses=[str(u) for u in (row.get("uses") or [])],
                    side_effects=[str(s) for s in (row.get("side_effects") or [])],
                    disclaimer=str(row.get("disclaimer", "")),
                )
            )
    return tuple(meds)


def find_medicine(name: str) -> Medicine | None:
    """Resolve a free-text drug name from a clinical note to a KB entry."""
    if not name:
        return None
    target = name.lower()
    meds = load_medicines()

    for med in meds:
        if target == med.name.lower():
            return med
    for med in meds:
        if any(alias and alias in target for alias in med.aliases):
            return med
    return None


def side_effects_for(names: list[str]) -> dict[str, list[str]]:
    """Map each resolvable drug name to its documented side effects."""
    out: dict[str, list[str]] = {}
    for name in names:
        med = find_medicine(name)
        if med:
            out[name] = med.side_effects
    return out


_DOSAGE_FORM = re.compile(
    r"\b(tablets?|capsules?|injection|infusion|solution|syrup|suspension|cream|ointment|"
    r"drops?|inhaler|patch|gel|spray|powder|sodium|hydrochloride|hcl|mg|ml)\b",
    re.I,
)


def normalize_drug(name: str) -> str:
    """Reduce a note-style drug string to a comparable core name."""
    text = _DOSAGE_FORM.sub(" ", name.lower())
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def masking_candidates(symptoms: str, drug_names: list[str]) -> list[dict]:
    """Find medication effects that overlap the reported symptoms.

    This is the Stage 2 core: a symptom a base model reads as a new disease may
    simply be a documented adverse effect of a current medication. Two sources
    are combined — the 700-drug KB and reactions mined from real case reports.
    """
    symptom_tokens = _tokens(symptoms)
    hits: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(drug: str, effect: str, source: str) -> None:
        shared = symptom_tokens & _tokens(effect)
        if not shared:
            return
        key = (drug.lower(), effect.lower())
        if key in seen:
            return
        seen.add(key)
        hits.append(
            {
                "drug": drug,
                "side_effect": effect,
                "matched_terms": sorted(shared),
                "source": source,
            }
        )

    mined = mined_reactions(drug_names)

    for name in drug_names:
        med = find_medicine(name)
        if med:
            for effect in med.side_effects:
                add(med.name, effect, "drug_kb")

        for reaction in mined.get(name, []):
            # A mined reaction is a sentence; score the sentence itself.
            add(name, reaction, "case_reports")

    return hits


def iter_medicines() -> Iterator[Medicine]:
    yield from load_medicines()


# ---------------------------------------------------------------------------
# Mined pharmacovigilance index
# ---------------------------------------------------------------------------
# The 700-drug KB lists only ~3 side effects per drug, which is too thin to
# catch things like olanzapine-induced dystonia. The clinical-notes corpus
# records 4000+ structured "drug -> reaction to treatment" pairs from real case
# reports, so we mine those into a cached index and treat it as evidence.

_INDEX_PATH = None  # resolved lazily to respect config.OUT_DIR


def _index_path():
    global _INDEX_PATH
    if _INDEX_PATH is None:
        from drhouse.config import OUT_DIR

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        _INDEX_PATH = OUT_DIR / "drug_reactions.json"
    return _INDEX_PATH


#: Reactions that describe success or "nothing happened" rather than harm.
_NON_ADVERSE = re.compile(
    r"^(good|excellent|positive|partial|complete)?\s*(response|improvement|resolved|resolution|subsided)"
    r"|no (improvement|change|complication|recurrence)"
    r"|^none$|^n/?a$|well tolerated",
    re.I,
)


def _is_adverse(reaction: str) -> bool:
    return bool(reaction.strip()) and not _NON_ADVERSE.search(reaction.strip())


def build_reaction_index(limit: int | None = None, force: bool = False) -> dict:
    """Mine `drug -> [adverse reactions]` from the clinical-notes corpus.

    Cached to `out/drug_reactions.json` because a full pass reads 372 MB.
    """
    import json as _json

    path = _index_path()
    if path.exists() and not force:
        with open(path, encoding="utf-8") as f:
            return _json.load(f)

    from drhouse.loaders.clinical_notes import iter_notes

    index: dict[str, list[str]] = {}
    for note in iter_notes(limit=limit):
        for entry in note.medications:
            drug = str(entry.get("name") or "").strip()
            reaction = str(entry.get("reaction to treatment") or "").strip()
            if not drug or not _is_adverse(reaction):
                continue
            bucket = index.setdefault(drug.lower(), [])
            if reaction not in bucket:
                bucket.append(reaction)

    index = {k: v for k, v in sorted(index.items())}
    with open(path, "w", encoding="utf-8") as f:
        _json.dump(index, f, ensure_ascii=False, indent=1)
    return index


def mined_reactions(drug_names: list[str]) -> dict[str, list[str]]:
    """Look up mined adverse reactions for the given drugs.

    Several index keys describe the same drug ("olanzapine", "olanzapine
    tablets", "olanzapine and valproate"), and the informative reaction is
    often recorded only on one of them. Every matching key contributes rather
    than the first one winning.
    """
    index = build_reaction_index()
    out: dict[str, list[str]] = {}
    for name in drug_names:
        key = normalize_drug(name) or name.lower().strip()
        if not key:
            continue

        reactions: list[str] = []
        for idx_key, found in index.items():
            idx_norm = normalize_drug(idx_key) or idx_key
            if idx_norm == key:
                reactions.extend(found)
            elif idx_norm.startswith(key + " ") or idx_norm.endswith(" " + key) or key in idx_norm.split(", "):
                reactions.extend(found)

        if reactions:
            # Preserve order, drop duplicates.
            out[name] = list(dict.fromkeys(reactions))
    return out
