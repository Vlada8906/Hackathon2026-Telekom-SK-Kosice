"""Stage 3 — evaluation harness and judge-facing Before/After demo.

`evaluate()` scores the BASE and HOUSE answer shapes on the same DiagnosisArena
multiple-choice cases, so the accuracy delta is directly comparable: identical
questions, identical options, only the reasoning method differs.

`demo()` renders a side-by-side Before/After card for a single case.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from drhouse.engine import prompts, reasoner
from drhouse.engine.prompts import PatientContext
from drhouse.loaders.arena import ArenaCase, iter_arena


@dataclass
class CaseResult:
    case_id: int
    truth_letter: str
    base_letter: str
    house_letter: str
    base_raw: str = ""
    house_raw: str = ""
    diagnosis: dict | None = None
    obvious: str = ""
    refined: str = ""
    contradictions: list[str] = field(default_factory=list)
    triggers: list[dict] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    plan: dict = field(default_factory=dict)

    @property
    def base_correct(self) -> bool:
        return bool(self.base_letter) and self.base_letter == self.truth_letter

    @property
    def house_correct(self) -> bool:
        return bool(self.house_letter) and self.house_letter == self.truth_letter

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "truth": self.truth_letter,
            "base": {"letter": self.base_letter, "correct": self.base_correct},
            "house": {"letter": self.house_letter, "correct": self.house_correct},
            "obvious_hypothesis": self.obvious,
            "refined_hypothesis": self.refined,
            "contradictions": self.contradictions,
            "hidden_triggers": self.triggers,
            "questions_for_doctor": self.questions,
            "plan": self.plan,
        }


def _ctx_for(case: ArenaCase, medications: list[str] | None = None) -> PatientContext:
    return reasoner.build_context(
        case.vignette(),
        medications=medications or [],
        prior_conditions=[],
        source=f"diagnosisarena:{case.id}",
    )


def evaluate(
    limit: int = 50,
    *,
    medications_for: dict[int, list[str]] | None = None,
    language: str = prompts.LANGUAGE_ENGLISH,
) -> list[CaseResult]:
    """Score BASE vs HOUSE on `limit` arena cases."""
    meds_map = medications_for or {}
    results: list[CaseResult] = []

    for case in iter_arena(limit=limit):
        ctx = _ctx_for(case, meds_map.get(case.id))

        base_letter, base_raw, _ = reasoner.answer_mcq(
            ctx, case.options, mode="base", language=language
        )
        house_letter, house_raw, dx = reasoner.answer_mcq(
            ctx, case.options, mode="house", language=language
        )

        result = CaseResult(
            case_id=case.id,
            truth_letter=case.right_option,
            base_letter=base_letter,
            house_letter=house_letter,
            base_raw=base_raw,
            house_raw=house_raw,
            diagnosis=dx.to_dict() if dx else None,
        )
        if dx:
            result.obvious = (dx.obvious or {}).get("diagnosis", "")
            result.refined = (dx.refined or {}).get("diagnosis", "")
            result.contradictions = dx.contradictions
            result.triggers = dx.hidden_triggers
            result.questions = dx.questions
            result.plan = dx.plan
        results.append(result)

    return results


def summarize(results: Iterable[CaseResult]) -> dict:
    """Aggregate accuracy and coverage for the two answer shapes."""
    rows = list(results)
    n = len(rows) or 1
    base_ok = sum(r.base_correct for r in rows)
    house_ok = sum(r.house_correct for r in rows)
    return {
        "cases": len(rows),
        "base_accuracy": round(base_ok / n, 4),
        "house_accuracy": round(house_ok / n, 4),
        "delta": round((house_ok - base_ok) / n, 4),
        "base_unanswered": sum(not r.base_letter for r in rows),
        "house_unanswered": sum(not r.house_letter for r in rows),
        "flagged_insufficient": sum(
            bool((r.diagnosis or {}).get("insufficient_information")) for r in rows
        ),
        "cases_where_house_asks_questions": sum(bool(r.questions) for r in rows),
    }


def save(results: list[CaseResult], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summarize(results),
        "results": [r.to_dict() for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Judge-facing Before/After card
# ---------------------------------------------------------------------------

def _sections(dx: dict | None) -> list[tuple[str, list[str]]]:
    """Flatten a Diagnosis dict into labelled bullet groups."""
    if not dx:
        return []

    obvious = dx.get("obvious_hypothesis") or {}
    refined = dx.get("refined_hypothesis") or {}
    plan = dx.get("plan") or {}

    def bullets(value) -> list[str]:
        return [str(v) for v in value] if isinstance(value, list) else []

    blocks = [
        ("1. ZJAVNÁ HYPOTÉZA", [obvious.get("diagnosis", "?"), obvious.get("why_convincing", "")]),
        ("2. ROZPORY", bullets(dx.get("contradictions"))),
        (
            "3. SKRYTÉ SPÚŠŤAČE",
            [
                f"{t.get('trigger', '')} — {t.get('evidence', '')} [{t.get('source', '')}]"
                for t in dx.get("hidden_triggers") or []
                if isinstance(t, dict)
            ],
        ),
        (
            "4. PREPRAVANÁ HYPOTÉZA",
            [
                f"{refined.get('diagnosis', '?')} (istota: {refined.get('confidence', '?')})",
                refined.get("unifying_explanation", ""),
            ]
            + [f"zvyšný diferenciál: {d}" for d in bullets(refined.get("remaining_differential"))],
        ),
        (
            "5. OTÁZKY PRE LEKÁRA",
            [
                f"{q.get('question', '')} → {q.get('why', '')}"
                for q in dx.get("questions_for_doctor") or []
                if isinstance(q, dict)
            ],
        ),
        (
            "6. PLÁN A PROGNÓZA",
            bullets(plan.get("immediate_actions"))
            + [f"riziko: {r}" for r in bullets(plan.get("risks"))]
            + ([f"prognóza: {plan['prognosis']}"] if plan.get("prognosis") else [])
            + [f"vyvráti: {f}" for f in bullets(plan.get("falsifiers"))],
        ),
    ]
    return [(title, [b for b in body if b]) for title, body in blocks]


def render_card(case: ArenaCase, result: CaseResult) -> str:
    """Side-by-side text card: BASE answer vs HOUSE answer."""
    truth = case.correct_answer
    width = 78
    out = [
        "=" * width,
        f"PRÍPAD #{case.id}",
        "=" * width,
        case.vignette()[:1200],
        "",
        f"SPRÁVNA ODPOVEĎ: {case.right_option}. {truth}",
        "",
        "-" * width,
        "PRED  (BASE model — len primárne symptómy)",
        "-" * width,
    ]

    base_lines = [ln for ln in (result.base_raw or "").strip().splitlines() if ln.strip()]
    out += base_lines[:6] or ["(bez odpovede)"]

    dx = result.diagnosis
    out += ["", "-" * width, "PO  (Dr. House — kontext, lieky, rozpory)", "-" * width]
    sections = _sections(dx)
    if not sections:
        out += [ln for ln in (result.house_raw or "").strip().splitlines()[:8]] or ["(bez odpovede)"]
    for title, body in sections:
        out.append(title)
        out += [f"  • {b}" for b in body]
        out.append("")

    out += [
        "-" * width,
        f"BASE:  {'✓' if result.base_correct else '✗'}   "
        f"HOUSE: {'✓' if result.house_correct else '✗'}",
        "=" * width,
    ]
    return "\n".join(out)


def demo(case_ids: list[int] | None = None, limit: int = 3) -> str:
    """Render Before/After cards for the first cases containing hidden context."""
    cards: list[str] = []
    wanted = set(case_ids or [])
    for case in iter_arena(limit=limit if not wanted else 915):
        if wanted and case.id not in wanted:
            continue
        ctx = _ctx_for(case)
        base_letter, base_raw, _ = reasoner.answer_mcq(ctx, case.options, mode="base")
        house_letter, house_raw, dx = reasoner.answer_mcq(ctx, case.options, mode="house")
        result = CaseResult(
            case_id=case.id,
            truth_letter=case.right_option,
            base_letter=base_letter,
            house_letter=house_letter,
            base_raw=base_raw,
            house_raw=house_raw,
            diagnosis=dx.to_dict() if dx else None,
        )
        if dx:
            result.obvious = (dx.obvious or {}).get("diagnosis", "")
            result.refined = (dx.refined or {}).get("diagnosis", "")
            result.contradictions = dx.contradictions
            result.triggers = dx.hidden_triggers
            result.questions = dx.questions
            result.plan = dx.plan
        cards.append(render_card(case, result))
        if len(cards) >= limit:
            break
    return "\n\n".join(cards)
