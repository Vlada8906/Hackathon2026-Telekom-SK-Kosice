"""MedCaseReasoning loader — the reasoning-structure corpus.

Each record carries `case_prompt` (the vignette a model sees),
`diagnostic_reasoning` (numbered steps, often quoting the article) and
`final_diagnosis`. This is the template Stage 1 trains the reasoning shape on:
obvious hypothesis -> contradictions -> refined hypothesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from drhouse.config import MEDCASE_DIR

_STEP = re.compile(r"(?:^|\s)(\d{1,2})[.)]\s+")


@dataclass
class CaseReasoning:
    pmcid: str
    title: str
    journal: str
    publication_date: str
    case_prompt: str
    diagnostic_reasoning: str
    final_diagnosis: str
    steps: list[str] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def numbered_reasoning(self) -> list[str]:
        """Split the funnel-shaped reasoning blob into discrete steps."""
        if self.steps:
            return self.steps
        parts = [p.strip() for p in _STEP.split(self.diagnostic_reasoning) if p]
        # `_STEP.split` keeps the captured digits, so drop pure-numeric parts.
        return [p for p in parts if not p.isdigit()]


def iter_case_reasonings(split: str = "train", limit: int | None = None) -> Iterator[CaseReasoning]:
    """Yield reasoning cases from a MedCaseReasoning split."""
    path: Path = MEDCASE_DIR / "data" / f"{split}-00000-of-00001.parquet"
    table = pq.read_table(
        path,
        columns=[
            "pmcid",
            "title",
            "journal",
            "publication_date",
            "case_prompt",
            "diagnostic_reasoning",
            "final_diagnosis",
        ],
    )

    yielded = 0
    for row in table.to_pylist():
        case = CaseReasoning(
            pmcid=row.get("pmcid") or "",
            title=row.get("title") or "",
            journal=row.get("journal") or "",
            publication_date=str(row.get("publication_date") or ""),
            case_prompt=row.get("case_prompt") or "",
            diagnostic_reasoning=row.get("diagnostic_reasoning") or "",
            final_diagnosis=row.get("final_diagnosis") or "",
        )
        if not case.case_prompt or not case.final_diagnosis:
            continue
        case.steps = case.numbered_reasoning()
        yield case

        yielded += 1
        if limit and yielded >= limit:
            return
