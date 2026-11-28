"""MedText loader — `cause -> management plan + prognosis` pairs.

1412 textbook-quality patient presentations, including cases where symptoms
misdirect toward an obvious diagnosis. That misdirection is the Stage 2
training signal for structured action plans and risk warnings.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from drhouse.config import MEDTEXT_FILE

#: Phrases that mark a case as deliberating between the obvious and the real cause.
_MISDIRECTION = (
    "however",
    "although",
    "despite",
    "mistaken",
    "misleading",
    "should be ruled out",
    "differential",
    "cannot be excluded",
    "less likely",
    "more likely than",
    "actually",
    "unexpectedly",
)

#: Phrases that mark a treatment / prognosis section.
_MANAGEMENT = (
    "treatment",
    "management",
    "therapy",
    "next step",
    "follow-up",
    "follow up",
    "prognosis",
    "recommend",
    "refer",
    "admit",
)


@dataclass
class MedTextCase:
    prompt: str
    completion: str

    @property
    def has_misdirection(self) -> bool:
        low = self.completion.lower()
        return any(p in low for p in _MISDIRECTION)

    @property
    def has_management(self) -> bool:
        low = self.completion.lower()
        return any(p in low for p in _MANAGEMENT)

    def risk_notes(self) -> list[str]:
        """Sentences that flag uncertainty, alternatives, or caution."""
        sentences = re.split(r"(?<=[.!?])\s+", self.completion)
        return [s.strip() for s in sentences if any(p in s.lower() for p in _MISDIRECTION)]


def iter_medtext(
    limit: int | None = None,
    misdirection_only: bool = False,
) -> Iterator[MedTextCase]:
    """Yield MedText prompt/completion pairs."""
    path: Path = MEDTEXT_FILE
    with open(path, encoding="utf-8", newline="") as f:
        yielded = 0
        for row in csv.DictReader(f):
            prompt = (row.get("Prompt") or "").strip()
            completion = (row.get("Completion") or "").strip()
            if not prompt or not completion:
                continue
            case = MedTextCase(prompt=prompt, completion=completion)
            if misdirection_only and not case.has_misdirection:
                continue
            yield case
            yielded += 1
            if limit and yielded >= limit:
                return
