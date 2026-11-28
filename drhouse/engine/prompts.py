"""Prompt construction for the Dr. House reasoning engine.

Two answer shapes are defined:

* **BASE** — what a naive assistant produces from the presenting complaint
  alone. This is the "before" column the judges see.
* **HOUSE** — the funnel: obvious hypothesis -> contradictions and hidden
  triggers -> refined hypothesis -> questions for the doctor -> plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BASE_SYSTEM = """\
You are a clinical triage assistant. You receive a short description of a \
patient's presenting complaint.

Answer the way a fast, single-pass assistant would: name the most likely \
diagnosis for the stated symptom and give a one-line justification. Do not ask \
questions, do not look for alternative explanations, and do not discuss \
medication. Keep the answer under 60 words.
"""

HOUSE_SYSTEM = """\
You are "Dr. House", a senior diagnostician consulted when the obvious answer \
is probably wrong.

Method, in this exact order:
1. STATE THE OBVIOUS HYPOTHESIS. Name what a single-pass assistant would \
diagnose from the presenting complaint, and why it is superficially convincing.
2. LOOK FOR CONTRADICTIONS. List the findings that the obvious hypothesis does \
NOT explain. Be specific and cite the patient's own words where possible.
3. LOOK FOR HIDDEN TRIGGERS. Consider medication side effects, recent \
treatment, occupational or lifestyle exposure, and antecedent history. The \
medication context is provided to you when available - use it.
4. FORM THE REFINED HYPOTHESIS. Give the unifying diagnosis that explains the \
most findings, and note the remaining differential.
5. ASK THE DOCTOR. Give the specific questions or examinations that would \
confirm or falsify your hypothesis, ordered by diagnostic yield.
6. PLAN AND PROGNOSIS. Suggest immediate management, the main risks of that \
plan, and what would change your mind.

Rules:
- Never claim certainty you do not have. Say what would falsify you.
- If the evidence is insufficient, say so plainly instead of inventing a cause.
- `source` names where the trigger came from, using only these values: \
`patient_record`, `medication_list`, `case_report`, `guideline`.
- You support a physician; you never replace one.
"""

#: Language policy: the reasoning text is generated in the judge's language.
LANGUAGE_SLOVAK = """\
Write every section in Slovak (slovenčina). Keep drug names, test names and \
established medical terms in their original English/Latin form - do not invent \
Slovak translations for them. Diagnosis names may stay in English if that is \
the standard form.
"""

LANGUAGE_ENGLISH = "Write every section in English.\n"

#: JSON contract for machine-readable demo output.
OUTPUT_SCHEMA = """\
Return a single JSON object and nothing else. No markdown fences, no preamble.
Schema:
{
  "obvious_hypothesis": {"diagnosis": str, "why_convincing": str},
  "contradictions": [str],
  "hidden_triggers": [{"trigger": str, "evidence": str, "source": "patient_record" | "medication_list" | "case_report" | "guideline"}],
  "refined_hypothesis": {
      "diagnosis": str,
      "confidence": "low" | "medium" | "high",
      "unifying_explanation": str,
      "remaining_differential": [str]
  },
  "questions_for_doctor": [{"question": str, "why": str}],
  "plan": {
      "immediate_actions": [str],
      "risks": [str],
      "prognosis": str,
      "falsifiers": [str]
  },
  "insufficient_information": bool
}
"""


@dataclass
class PatientContext:
    """Everything the engine knows about a patient."""

    vignette: str
    medications: list[str] = field(default_factory=list)
    mined_reactions: dict[str, list[str]] = field(default_factory=dict)
    kb_side_effects: dict[str, list[str]] = field(default_factory=dict)
    prior_conditions: list[str] = field(default_factory=list)
    source: str = "unknown"

    def medication_block(self) -> str:
        """Render the Stage 2 medication context for the prompt."""
        if not self.medications:
            return ""

        lines = ["Current medications:"]
        for name in self.medications:
            lines.append(f"- {name}")
            for effect in self.kb_side_effects.get(name, []):
                lines.append(f"    documented side effect: {effect}")
            for reaction in self.mined_reactions.get(name, []):
                lines.append(f"    reported reaction in published case reports: {reaction}")

        if self.prior_conditions:
            lines.append("Being treated for: " + "; ".join(self.prior_conditions))
        lines.append(
            "Consider whether any presenting symptom is better explained as an "
            "adverse effect of these medications than as a new disease."
        )
        return "\n".join(lines)


def base_prompt(vignette: str) -> str:
    return f"Patient presenting complaint:\n{vignette.strip()}\n\nMost likely diagnosis:"


def house_prompt(ctx: PatientContext, language: str = LANGUAGE_SLOVAK) -> str:
    """Build the full Dr. House user prompt."""
    parts = [
        "PATIENT RECORD",
        "=" * 14,
        ctx.vignette.strip(),
    ]

    med_block = ctx.medication_block()
    if med_block:
        parts += ["", "MEDICATION CONTEXT", "=" * 18, med_block]

    parts += [
        "",
        "OUTPUT REQUIREMENTS",
        "=" * 18,
        language.strip(),
        OUTPUT_SCHEMA,
    ]
    return "\n".join(parts)


LETTER_INSTRUCTION = (
    "Set `chosen_option` to exactly one letter from the options above, and answer "
    "as if you had to bet on it. No other value is acceptable."
)


def mcq_block(options: dict[str, str]) -> str:
    """Render a dictionary of letter -> answer text as an option list."""
    return "\n".join(f"{letter}. {text}" for letter, text in sorted(options.items()))


def base_mcq_prompt(vignette: str, options: dict[str, str]) -> str:
    """The 'before' answer on a multiple-choice case."""
    return (
        f"Patient presenting complaint:\n{vignette.strip()}\n\n"
        f"Options:\n{mcq_block(options)}\n\n"
        "Name the most likely diagnosis from the options above in under 60 words, "
        "then finish with a line `Answer: <LETTER>`."
    )


def house_mcq_prompt(
    ctx: PatientContext,
    options: dict[str, str],
    language: str = LANGUAGE_SLOVAK,
) -> str:
    """The 'after' answer on a multiple-choice case: funnel plus an option pick."""
    letters = sorted(options)
    extra = '  "chosen_option": ' + " | ".join(f'"{letter}"' for letter in letters)
    body = OUTPUT_SCHEMA.rstrip()
    head = body[:-1].rstrip()  # everything before the closing brace
    schema = f"{head},\n{extra}\n}}"

    parts = [
        "PATIENT RECORD",
        "=" * 14,
        ctx.vignette.strip(),
        "",
        "OPTIONS",
        "=" * 7,
        mcq_block(options),
    ]

    med_block = ctx.medication_block()
    if med_block:
        parts += ["", "MEDICATION CONTEXT", "=" * 18, med_block]

    parts += [
        "",
        "OUTPUT REQUIREMENTS",
        "=" * 18,
        language.strip(),
        LETTER_INSTRUCTION,
        schema,
    ]
    return "\n".join(parts)


def few_shot_block(examples: list[dict], max_examples: int = 2) -> str:
    """Render retrieved near-neighbour cases as in-prompt examples.

    Each example is expected to carry `vignette`, `reasoning` and `diagnosis`,
    mirroring the MedCaseReasoning funnel structure.
    """
    blocks = []
    for ex in examples[:max_examples]:
        blocks.append(
            "EXAMPLE CASE\n"
            f"Vignette: {ex.get('vignette', '').strip()}\n"
            f"Reasoning funnel: {ex.get('reasoning', '').strip()}\n"
            f"Final diagnosis: {ex.get('diagnosis', '').strip()}"
        )
    return "\n\n".join(blocks)
