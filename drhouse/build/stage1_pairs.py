"""Stage 1 — build contrasting training pairs.

Two pair families are produced:

* **SFT** (`*.sft.jsonl`) — chat-format examples where the target walks the
  funnel: obvious hypothesis -> contradictions -> refined diagnosis.
* **DPO** (`*.dpo.jsonl`) — {prompt, chosen, rejected} triples where `rejected`
  is the single-pass obvious answer and `chosen` is the reasoned one. This is
  what teaches a model to *prefer* the second look.

Sources:
* DDXPlus  -> synthetic patients where the top-1 differential is often wrong
  (25.8% of rows). Those are the natural "obvious but wrong" contrasts.
* MedCaseReasoning -> real cases whose published reasoning already has the
  funnel shape (obvious suspicion -> contradiction -> final diagnosis).
* Augmented Clinical Notes -> the medication-masking contrast (Stage 2 tie-in).
"""

from __future__ import annotations

import json
import random
from typing import Iterator

from drhouse.build.common import write_jsonl
from drhouse.loaders import ddxplus, medcase
from drhouse.loaders.clinical_notes import iter_notes
from drhouse.loaders.medcase import CaseReasoning

SYSTEM = (
    "You are a senior diagnostician. Analyse the patient record in this order: "
    "state the obvious hypothesis, list what contradicts it, identify hidden "
    "triggers such as medication effects, then give a refined hypothesis, "
    "targeted questions and a plan."
)


def _chat(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


# ---------------------------------------------------------------------------
# DDXPlus: synthetic "obvious but wrong" contrasts
# ---------------------------------------------------------------------------

def ddxplus_pairs(
    limit: int = 2000,
    traps_only: bool = True,
) -> Iterator[dict]:
    """Yield SFT pairs from DDXPlus diagnostic contrasts."""
    for case in ddxplus.iter_cases(limit=limit, traps_only=traps_only):
        if traps_only and case.pathology == case.obvious:
            continue

        diff_lines = "\n".join(
            f"- {name} (probability {prob:.2f})" for name, prob in case.differential[:5]
        )
        user = f"Patient record:\n{case.narrative}\n\nDifferential probabilities:\n{diff_lines}"

        assistant = (
            f"1. OBVIOUS HYPOTHESIS\nThe leading probability is {case.obvious}. "
            "A single-pass assistant stops here.\n\n"
            "2. CONTRADICTIONS\nThe confirmed diagnosis is "
            f"{case.pathology}, which the differential only ranks at "
            f"{_prob_of(case.differential, case.pathology):.2f}. "
            "The evidence set is therefore not fully explained by the leading hypothesis.\n\n"
            "3. REFINED HYPOTHESIS\n"
            f"{case.pathology}.\n\n"
            "4. WHAT WOULD CONFIRM IT\nObtain the objective findings that separate "
            f"{case.pathology} from {case.obvious} rather than relying on symptom frequency."
        )

        yield {
            **_chat(user, assistant),
            "meta": {
                "source": "ddxplus",
                "pathology": case.pathology,
                "obvious": case.obvious,
                "is_trap": case.is_trap,
            },
        }


def _prob_of(differential: list[tuple[str, float]], name: str) -> float:
    for label, prob in differential:
        if label == name:
            return prob
    return 0.0


# ---------------------------------------------------------------------------
# MedCaseReasoning: real published reasoning funnels
# ---------------------------------------------------------------------------

def medcase_pairs(split: str = "train", limit: int = 3000, min_steps: int = 2) -> Iterator[dict]:
    """Yield SFT pairs from published clinical-case reasoning."""
    for case in medcase.iter_case_reasonings(split, limit=limit):
        steps = case.numbered_reasoning()
        if len(steps) < min_steps:
            continue

        user = f"Clinical case:\n{case.case_prompt.strip()}"
        assistant = _funnel_from_steps(case, steps)

        yield {
            **_chat(user, assistant),
            "meta": {
                "source": "medcasereasoning",
                "pmcid": case.pmcid,
                "diagnosis": case.final_diagnosis,
                "n_steps": len(steps),
            },
        }


def _funnel_from_steps(case: CaseReasoning, steps: list[str]) -> str:
    """Reshape published reasoning into the six-section funnel."""
    obvious = steps[0]
    body = steps[1:] or steps
    reasoning = "\n".join(f"- {s}" for s in body)

    return (
        f"1. OBVIOUS HYPOTHESIS\n{obvious}\n\n"
        f"2. CONTRADICTIONS AND ALTERNATIVES\n{reasoning}\n\n"
        f"3. REFINED HYPOTHESIS\n{case.final_diagnosis}\n\n"
        "4. WHAT WOULD CONFIRM IT\n"
        "The published case reports the workup that actually established "
        f"{case.final_diagnosis}; repeat those findings rather than trusting the "
        "initial impression."
    )


# ---------------------------------------------------------------------------
# Clinical notes: medication-masking contrasts
# ---------------------------------------------------------------------------

def medication_pairs(limit: int = 1500) -> Iterator[dict]:
    """Yield SFT pairs where a drug effect masquerades as a new disease."""
    from drhouse.loaders import meds

    for note in iter_notes(limit=limit, with_medications=True):
        reactions = note.adverse_reactions
        if not reactions:
            continue

        symptoms = " ".join(
            str(s.get("name of symptom") or "")
            for s in (note.summary.get("symptoms") or [])
            if isinstance(s, dict)
        )
        if not symptoms.strip():
            continue

        triggers = meds.masking_candidates(symptoms, [r["drug"] for r in reactions])
        if not triggers:
            continue

        user = (
            f"Patient record:\n{note.note.strip()[:3000]}\n\n"
            "Current medications:\n"
            + "\n".join(f"- {r['drug']}" for r in reactions)
        )

        trigger_lines = "\n".join(
            f"- {t['drug']}: represents '{t['side_effect']}' (matched: {', '.join(t['matched_terms'])})"
            for t in triggers
        )
        assistant = (
            f"1. OBVIOUS HYPOTHESIS\nThe presenting symptoms suggest a new structural "
            "or neurological problem localised to the reported region.\n\n"
            "2. CONTRADICTIONS\nThe patient is already under treatment for "
            + ", ".join(note.conditions_treated)
            + ", and the symptom onset follows the medication timeline rather than an "
            "independent event.\n\n"
            f"3. HIDDEN TRIGGERS\n{trigger_lines}\n\n"
            "4. REFINED HYPOTHESIS\n"
            "A medication-induced adverse reaction explains the presentation without "
            "postulating a second disease.\n\n"
            "5. ASK THE DOCTOR\n"
            "- When exactly was the medication started or dose-adjusted relative to symptom onset?\n"
            "- Has a dose reduction or switch previously resolved the same symptoms?\n\n"
            "6. PLAN AND PROGNOSIS\n"
            "Review the agent with the prescriber before stopping it; most such reactions "
            "resolve after withdrawal or dose reduction, but abrupt discontinuation risks "
            "destabilising the treated condition."
        )

        yield {
            **_chat(user, assistant),
            "meta": {
                "source": "augmented-clinical-notes",
                "idx": note.idx,
                "drugs": [r["drug"] for r in reactions],
                "conditions": note.conditions_treated,
            },
        }


# ---------------------------------------------------------------------------
# DPO: obvious answer as rejected, funnel as chosen
# ---------------------------------------------------------------------------

def to_dpo(pair: dict) -> dict | None:
    """Convert an SFT pair into a DPO triple.

    The rejected answer is deliberately the *plausible* single-pass answer, not
    a nonsense one: DPO should teach the model to prefer the second look over a
    superficially reasonable first instinct.
    """
    meta = pair.get("meta") or {}
    messages = pair.get("messages") or []
    if len(messages) < 3:
        return None

    prompt = messages[1]["content"]
    chosen = messages[2]["content"]

    source = meta.get("source")
    if source == "ddxplus" and meta.get("obvious"):
        rejected = (
            f"The most likely diagnosis is {meta['obvious']}. "
            "This is the leading differential probability and matches the presenting complaint."
        )
    elif source == "augmented-clinical-notes":
        rejected = (
            "The symptoms point to a new structural or neurological problem in the affected "
            "region. Order targeted imaging and refer to the relevant specialty."
        )
    else:
        rejected = (
            "Based on the presenting findings, treat the most probable diagnosis suggested by "
            "the dominant symptom and reassess if there is no improvement."
        )

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_all(
    out_dir,
    *,
    ddxplus_limit: int = 2000,
    medcase_limit: int = 3000,
    med_limit: int = 1500,
    seed: int = 13,
) -> dict:
    """Build every Stage 1 artefact and return per-file counts."""
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft: list[dict] = []
    sft += list(ddxplus_pairs(limit=ddxplus_limit))
    sft += list(medcase_pairs(limit=medcase_limit))
    sft += list(medication_pairs(limit=med_limit))

    random.shuffle(sft)
    dpo = [d for d in (to_dpo(p) for p in sft) if d]

    counts = {
        "stage1.sft.jsonl": write_jsonl(out_dir / "stage1.sft.jsonl", sft),
        "stage1.dpo.jsonl": write_jsonl(out_dir / "stage1.dpo.jsonl", dpo),
    }

    # Keep the sources separable for reporting and for per-stage training.
    for source in ("ddxplus", "medcasereasoning", "augmented-clinical-notes"):
        subset = [p for p in sft if (p.get("meta") or {}).get("source") == source]
        if subset:
            counts[f"stage1.{source}.sft.jsonl"] = write_jsonl(
                out_dir / f"stage1.{source}.sft.jsonl", subset
            )

    return counts
