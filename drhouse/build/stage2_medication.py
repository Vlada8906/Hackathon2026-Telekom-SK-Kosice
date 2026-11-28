"""Stage 2 — medication context and cause -> plan/prognosis pairs.

Two artefacts:

* **`stage2.medication_masking.jsonl`** — derived from Augmented Clinical Notes
  + the mined reaction index: a patient whose new symptoms are an adverse drug
  effect. Teaches the model to check the medication list before inventing a
  second disease.
* **`stage2.cause_plan.jsonl`** — derived from MedText: the
  "cause -> management plan and treatment prognosis" relationship, plus the
  risk/limitation sentences that keep the assistant honest.
"""

from __future__ import annotations

import csv
from typing import Iterator

from drhouse.build.common import write_jsonl
from drhouse.loaders import medtext, meds
from drhouse.loaders.clinical_notes import iter_notes

SYSTEM = (
    "You are a senior diagnostician supporting a physician. Before proposing a new "
    "diagnosis, check whether the presentation is explained by the patient's current "
    "medication. Finish with a structured action plan, the main risks of that plan, "
    "and the findings that would change your mind."
)


def _chat(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def medication_masking_pairs(limit: int = 2000, min_overlap: int = 2) -> Iterator[dict]:
    """Yield pairs where a documented drug effect explains the presentation."""
    for note in iter_notes(limit=limit, with_medications=True):
        reactions = note.adverse_reactions
        if not reactions:
            continue

        symptoms = " ".join(
            str(s.get("name of symptom") or "") + " " + str(s.get("details") or "")
            for s in (note.summary.get("symptoms") or [])
            if isinstance(s, dict)
        ).strip()
        if len(symptoms) < 40:
            continue

        drug_names = [r["drug"] for r in reactions]
        triggers = meds.masking_candidates(symptoms, drug_names)
        strong = [t for t in triggers if len(t["matched_terms"]) >= min_overlap]
        if not strong:
            continue

        user = (
            f"Patient record:\n{note.note.strip()[:3500]}\n\n"
            "Current medications and recorded reactions:\n"
            + "\n".join(f"- {r['drug']}: {r['reaction']}" for r in reactions)
        )

        trigger_lines = "\n".join(
            f"- {t['drug']} -> '{t['side_effect']}' (matched terms: {', '.join(t['matched_terms'])})"
            for t in strong
        )
        assistant = (
            "1. MEDICATION CHECK\nThe presentation overlaps documented effects of the "
            f"patient's current medication:\n{trigger_lines}\n\n"
            "2. WHY THIS MATTERS\n"
            + ", ".join(note.conditions_treated)
            + " is already being treated, so the new symptoms are more plausibly "
            "iatrogenic than a second independent disease.\n\n"
            "3. ACTION PLAN\n"
            "- Confirm the exact start date and dose of the implicated agent.\n"
            "- Review the full medication list, including over-the-counter drugs, for "
            "additive toxicity.\n"
            "- Discuss dose reduction, switching class, or adding a counteracting agent "
            "with the prescriber.\n\n"
            "4. RISKS\n"
            "- Abrupt withdrawal can destabilise the condition being treated.\n"
            "- Symptoms that persist after withdrawal point to a non-iatrogenic cause "
            "and need re-evaluation.\n\n"
            "5. PROGNOSIS\n"
            "Medication-induced presentations of this kind typically resolve after the "
            "offending agent is withdrawn or reduced, provided it is recognised early."
        )

        yield {
            **_chat(user, assistant),
            "meta": {
                "source": "augmented-clinical-notes",
                "idx": note.idx,
                "drugs": drug_names,
                "conditions": note.conditions_treated,
                "matched_terms": sorted({t for x in strong for t in x["matched_terms"]}),
            },
        }


def cause_plan_pairs(limit: int = 1412) -> Iterator[dict]:
    """Yield MedText cases reshaped into cause -> plan -> prognosis."""
    for case in medtext.iter_medtext(limit=limit):
        risks = case.risk_notes()
        user = f"Clinical presentation:\n{case.prompt.strip()}"

        assistant = (
            "1. LIKELY CAUSE\n"
            + _first_sentences(case.completion, 2)
            + "\n\n2. MANAGEMENT PLAN\n"
            + _management_sentences(case.completion)
            + "\n\n3. RISKS AND LIMITATIONS\n"
            + ("\n".join(f"- {r}" for r in risks) if risks else "- No explicit caveat in the source case.")
            + "\n\n4. PROGNOSIS\n"
            + _prognosis_sentence(case.completion)
        )

        yield {
            **_chat(user, assistant),
            "meta": {
                "source": "medtext",
                "has_misdirection": case.has_misdirection,
                "has_management": case.has_management,
            },
        }


def _sentences(text: str) -> list[str]:
    import re

    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _first_sentences(text: str, n: int) -> str:
    return " ".join(_sentences(text)[:n])


def _management_sentences(text: str) -> str:
    keys = ("treatment", "management", "therapy", "next step", "recommend", "refer", "admit", "follow")
    picked = [s for s in _sentences(text) if any(k in s.lower() for k in keys)]
    if not picked:
        return "- Individualise management to the confirmed cause; reassess if there is no improvement."
    return "\n".join(f"- {s}" for s in picked[:4])


def _prognosis_sentence(text: str) -> str:
    keys = ("prognosis", "recover", "resolve", "outcome", "usually", "typically")
    for s in reversed(_sentences(text)):
        if any(k in s.lower() for k in keys):
            return s
    return "Prognosis depends on how early the cause is identified and treated."


def build_all(out_dir, *, med_limit: int = 2000, medtext_limit: int = 1412) -> dict:
    """Build every Stage 2 artefact and return per-file counts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    masking = list(medication_masking_pairs(limit=med_limit))
    plans = list(cause_plan_pairs(limit=medtext_limit))

    return {
        "stage2.medication_masking.jsonl": write_jsonl(
            out_dir / "stage2.medication_masking.jsonl", masking
        ),
        "stage2.cause_plan.jsonl": write_jsonl(out_dir / "stage2.cause_plan.jsonl", plans),
    }
