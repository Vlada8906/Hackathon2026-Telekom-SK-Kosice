"""DiagnosisArena loader — evaluation only.

915 segmented cases with 4-way options and the correct answer. Used to score
the engine, never to build training pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from drhouse.config import ARENA_DIR


@dataclass
class ArenaCase:
    id: int
    case_information: str
    physical_examination: str
    diagnostic_tests: str
    final_diagnosis: str
    options: dict[str, str]
    right_option: str

    @property
    def correct_answer(self) -> str:
        return self.options.get(self.right_option, self.final_diagnosis)

    def vignette(self, include_exam: bool = True, include_tests: bool = True) -> str:
        """Case text. Withholding exam/tests gives the harder BASE setting."""
        parts = [self.case_information.strip()]
        if include_exam and self.physical_examination.strip():
            parts.append("Physical examination: " + self.physical_examination.strip())
        if include_tests and self.diagnostic_tests.strip():
            parts.append("Diagnostic tests: " + self.diagnostic_tests.strip())
        return "\n\n".join(p for p in parts if p)

    def options_block(self) -> str:
        return "\n".join(f"{k}. {v}" for k, v in sorted(self.options.items()))


def iter_arena(limit: int | None = None) -> Iterator[ArenaCase]:
    path: Path = ARENA_DIR / "data" / "test-00000-of-00001.parquet"
    table = pq.read_table(path)
    yielded = 0
    for row in table.to_pylist():
        options = row.get("Options") or {}
        if not isinstance(options, dict):
            options = dict(options)
        case = ArenaCase(
            id=int(row.get("id", 0)),
            case_information=row.get("Case Information") or "",
            physical_examination=row.get("Physical Examination") or "",
            diagnostic_tests=row.get("Diagnostic Tests") or "",
            final_diagnosis=row.get("Final Diagnosis") or "",
            options={k: str(v) for k, v in options.items()},
            right_option=str(row.get("Right Option") or ""),
        )
        if not case.case_information:
            continue
        yield case
        yielded += 1
        if limit and yielded >= limit:
            return
