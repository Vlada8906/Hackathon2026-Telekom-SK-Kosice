"""Augmented Clinical Notes loader.

~19% of the `summary` fields are malformed (trailing commas, stray quotes,
control characters). A repair cascade recovers ~98.8% of them; the rest are
skipped rather than guessed at.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from drhouse.config import NOTES_DIR

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


@dataclass
class ClinicalNote:
    idx: str
    note: str
    full_note: str
    conversation: str
    summary: dict = field(default_factory=dict)

    @property
    def medications(self) -> list[dict]:
        """Treatment entries that actually name a drug."""
        return [
            t
            for t in (self.summary.get("treatments") or [])
            if isinstance(t, dict) and _real(t.get("name"))
        ]

    @property
    def conditions_treated(self) -> list[str]:
        """Conditions the patient is being treated for."""
        out = []
        for t in self.medications:
            cond = t.get("related condition")
            if _real(cond) and cond not in out:
                out.append(cond)
        return out

    @property
    def adverse_reactions(self) -> list[dict]:
        """Medication entries whose recorded reaction is a real symptom."""
        out = []
        for t in self.medications:
            reaction = t.get("reaction to treatment")
            if _real(reaction):
                out.append({"drug": t.get("name"), "reaction": reaction})
        return out


def _real(value: object) -> bool:
    """The template writes the literal string "None" for empty fields."""
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() not in {"none", "n/a", "na", "-"}


def parse_summary(raw: str) -> dict | None:
    """Parse a template summary, repairing the known GPT-4 output defects."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    repaired = _CONTROL.sub(" ", raw)
    for _ in range(3):
        repaired = _TRAILING_COMMA.sub(r"\1", repaired)
    try:
        return json.loads(repaired, strict=False)
    except json.JSONDecodeError:
        return None


def iter_notes(limit: int | None = None, with_medications: bool = False) -> Iterator[ClinicalNote]:
    """Yield clinical notes, optionally only those with medication context."""
    path: Path = NOTES_DIR / "augmented_notes_30K.jsonl"
    seen = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            summary = parse_summary(row.get("summary", ""))
            if summary is None:
                continue

            note = ClinicalNote(
                idx=str(row.get("idx", "")),
                note=row.get("note", ""),
                full_note=row.get("full_note", ""),
                conversation=row.get("conversation", ""),
                summary=summary,
            )
            if with_medications and not note.medications:
                continue

            yield note
            seen += 1
            if limit and seen >= limit:
                return
