"""The Dr. House reasoning engine.

`analyze()` is the single entry point. It assembles medication context,
retrieves precedent cases, calls the LLM, and returns a validated
`Diagnosis` object. When no API key is configured it falls back to a
deterministic offline engine so the demo and tests always run.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from drhouse import config
from drhouse.engine import prompts
from drhouse.engine.prompts import PatientContext
from drhouse.engine.retrieval import as_examples, retrieve, tokenize
from drhouse.loaders import meds


@dataclass
class Diagnosis:
    """Validated engine output."""

    obvious: dict = field(default_factory=dict)
    contradictions: list[str] = field(default_factory=list)
    hidden_triggers: list[dict] = field(default_factory=list)
    refined: dict = field(default_factory=dict)
    questions: list[dict] = field(default_factory=list)
    plan: dict = field(default_factory=dict)
    insufficient_information: bool = False
    raw: str = ""
    engine: str = "llm"
    model: str = ""
    provider: str = ""
    elapsed: float = 0.0
    fallback_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "provider": self.provider,
            "model": self.model,
            "elapsed_s": round(self.elapsed, 2),
            "fallback_reason": self.fallback_reason,
            "obvious_hypothesis": self.obvious,
            "contradictions": self.contradictions,
            "hidden_triggers": self.hidden_triggers,
            "refined_hypothesis": self.refined,
            "questions_for_doctor": self.questions,
            "plan": self.plan,
            "insufficient_information": self.insufficient_information,
        }


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict | None:
    """Pull the JSON object out of a model reply, tolerating fences/prose.

    Reasoning models often emit a scratchpad and then the object, so every
    candidate `{` is tried with a streaming decoder instead of assuming the
    outermost braces form one clean object.
    """
    if not text:
        return None

    fenced = _FENCE.search(text)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        candidate = candidate.strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Scan each opener so leading reasoning does not block a valid object.
        decoder = json.JSONDecoder()
        for index, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                parsed, _end = decoder.raw_decode(candidate[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed:
                return parsed
    return None


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def diagnosis_from_dict(payload: dict, *, raw: str = "", model: str = "") -> Diagnosis:
    """Normalise a loose model payload into the strict dataclass."""
    return Diagnosis(
        obvious=_as_dict(payload.get("obvious_hypothesis")),
        contradictions=[str(c) for c in _as_list(payload.get("contradictions"))],
        hidden_triggers=[t if isinstance(t, dict) else {"trigger": str(t)} for t in _as_list(payload.get("hidden_triggers"))],
        refined=_as_dict(payload.get("refined_hypothesis")),
        questions=[q if isinstance(q, dict) else {"question": str(q)} for q in _as_list(payload.get("questions_for_doctor"))],
        plan=_as_dict(payload.get("plan")),
        insufficient_information=bool(payload.get("insufficient_information", False)),
        raw=raw,
        model=model,
    )


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------

def build_context(
    vignette: str,
    medications: list[str] | None = None,
    prior_conditions: list[str] | None = None,
    source: str = "manual",
) -> PatientContext:
    """Assemble medication context from both pharmacovigilance sources."""
    meds_list = medications or []
    returns_kb = meds.side_effects_for(meds_list) if meds_list else {}
    returns_mined = meds.mined_reactions(meds_list) if meds_list else {}
    return PatientContext(
        vignette=vignette,
        medications=meds_list,
        mined_reactions=returns_mined,
        kb_side_effects=returns_kb,
        prior_conditions=prior_conditions or [],
        source=source,
    )


# ---------------------------------------------------------------------------
# LLM call with provider fallback
# ---------------------------------------------------------------------------

@dataclass
class LLMResult:
    """One completion plus the provider that actually served it."""

    text: str
    provider: str
    model: str
    elapsed: float
    fallback_reason: str = ""

    def meta(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "elapsed_s": round(self.elapsed, 2),
            "fallback_reason": self.fallback_reason,
        }


#: Last completion, so CLI/demo can report which provider answered.
LAST_CALL: LLMResult | None = None

#: Reasoning models wrap their scratchpad in these tags; it must never reach
#: the JSON parser.
_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)


def strip_reasoning(text: str) -> str:
    """Remove `thinking`/`reasoning` scratchpad from a model reply.

    Covers the inline ` thinking...</think>` form, an unterminated opening tag,
    and the plain-text preamble reasoning models emit before their answer.
    """
    if not text:
        return ""

    text = _THINK_BLOCK.sub("", text)

    lowered = text.lower()
    for tag in ("<think", "<reasoning"):
        start = lowered.find(tag)
        while start != -1:
            close = lowered.find(">", start)
            text = text[:start] + (text[close + 1 :] if close != -1 else "")
            lowered = text.lower()
            start = lowered.find(tag)

    # An answer that starts with JSON needs nothing stripped.
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return stripped

    # Otherwise keep everything from the first JSON opener onwards, dropping the
    # reasoning preamble ("We need answer JSON only...").
    start = stripped.find("{")
    if start > 0:
        return stripped[start:]
    return stripped


def _provider_candidates() -> list[tuple[str, str, str]]:
    """Ordered (provider, model, base_url) attempts: Perun first, Groq second."""
    candidates: list[tuple[str, str, str]] = []
    if config.perun_key():
        candidates.append(("perun", config.perun_model(), config.perun_base_url()))
    if config.api_key():
        candidates.append(("groq", config.model(), config.base_url()))
    return candidates


def _complete(
    provider: str,
    model: str,
    base_url: str,
    key: str | None,
    system: str,
    user: str,
    max_tokens: int | None,
    json_mode: bool,
) -> tuple[str, str]:
    """One provider attempt. Returns `(text, json_mode_used)`."""
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=base_url, timeout=config.PROVIDER_TIMEOUT)
    payload = {
        "model": model,
        "max_tokens": max_tokens or config.MAX_TOKENS,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    if json_mode:
        try:
            response = client.chat.completions.create(
                **payload, response_format={"type": "json_object"}
            )
            return _message_text(response), "json"
        except Exception:  # noqa: BLE001 - provider may reject response_format
            pass

    response = client.chat.completions.create(**payload)
    return _message_text(response), "text"


def _message_text(response) -> str:
    """Extract the visible answer, dropping any separate reasoning channel."""
    message = response.choices[0].message
    content = message.content or ""
    reasoning = getattr(message, "reasoning_content", None) or getattr(
        message, "reasoning", None
    )
    if not content and reasoning:
        # Some providers put the whole answer in the reasoning channel.
        content = str(reasoning)
    return strip_reasoning(str(content))


def _call_llm(
    system: str,
    user: str,
    max_tokens: int | None = None,
    *,
    json_mode: bool = False,
) -> str:
    """Completion from Perun, falling back to Groq on any failure.

    Falls back on an error, a timeout, or an empty answer, and records which
    provider actually replied in `LAST_CALL`.
    """
    global LAST_CALL

    candidates = _provider_candidates()
    if not candidates:
        raise RuntimeError("no LLM provider configured: set PERUN_API_KEY or LLM_API_KEY")

    started = time.monotonic()
    failures: list[str] = []

    for index, (provider, model, base_url) in enumerate(candidates):
        key = config.perun_key() if provider == "perun" else config.api_key()
        try:
            text, _mode = _complete(
                provider, model, base_url, key, system, user, max_tokens, json_mode
            )
        except Exception as exc:  # noqa: BLE001 - any failure means try the next one
            reason = f"{provider}: {type(exc).__name__}: {exc}"
            failures.append(reason)
            continue

        if not text.strip():
            failures.append(f"{provider}: empty response")
            continue

        LAST_CALL = LLMResult(
            text=text,
            provider=provider,
            model=model,
            elapsed=time.monotonic() - started,
            fallback_reason="; ".join(failures),
        )
        return text

    raise RuntimeError("all LLM providers failed -> " + " | ".join(failures))


def ask_base(vignette: str) -> str:
    """The 'before' answer: single-pass, no context, no questions."""
    if config.offline():
        return _offline_base(vignette)
    return _call_llm(prompts.BASE_SYSTEM, prompts.base_prompt(vignette), max_tokens=300).strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def analyze(
    ctx: PatientContext,
    language: str = prompts.LANGUAGE_SLOVAK,
    use_retrieval: bool = True,
    k: int = 3,
) -> Diagnosis:
    """Run the full Dr. House funnel on a patient context."""
    if config.offline():
        return _offline_analyze(ctx)

    user = prompts.house_prompt(ctx, language=language)

    if use_retrieval:
        hits = retrieve(ctx.vignette, k=k)
        if hits:
            user += "\n\nPRECEDENT CASES (for calibration only - do not copy)\n" + prompts.few_shot_block(
                as_examples(hits)
            )

    raw = _call_llm(prompts.HOUSE_SYSTEM, user)
    call = LAST_CALL
    payload = extract_json(raw)
    if payload is None:
        # Model refused the JSON contract; degrade gracefully rather than crash.
        return Diagnosis(
            refined={"diagnosis": "", "unifying_explanation": raw.strip()[:2000]},
            insufficient_information=True,
            raw=raw,
            model=call.model if call else "",
            provider=call.provider if call else "",
            elapsed=call.elapsed if call else 0.0,
            fallback_reason=call.fallback_reason if call else "",
        )

    result = diagnosis_from_dict(payload, raw=raw, model=call.model if call else "")
    result.engine = "llm"
    result.provider = call.provider if call else ""
    result.elapsed = call.elapsed if call else 0.0
    result.fallback_reason = call.fallback_reason if call else ""
    _normalise_sufficiency(result)
    return result


def _normalise_sufficiency(result: Diagnosis) -> None:
    """Stop the model from claiming both certainty and ignorance.

    Models often set `insufficient_information: true` while still naming a
    refined diagnosis with medium/high confidence. A flag that contradicts the
    body it describes is worse than no flag, so the named hypothesis wins.
    """
    diagnosis = str((result.refined or {}).get("diagnosis") or "").strip()
    confidence = str((result.refined or {}).get("confidence") or "").strip().lower()
    if diagnosis and confidence in {"medium", "high"}:
        result.insufficient_information = False


# ---------------------------------------------------------------------------
# Offline engine (no API key, deterministic)
# ---------------------------------------------------------------------------

def _offline_base(vignette: str) -> str:
    """Naive single-pass answer built from retrieval only."""
    hits = retrieve(vignette, k=1, include_medtext=False)
    if hits and hits[0].payload.get("diagnosis"):
        dx = hits[0].payload["diagnosis"]
        return f"Most likely diagnosis: {dx}. (single-pass baseline, retrieval only)"
    return "Most likely diagnosis: insufficient signal in the presenting complaint."


#: Minimum retrieval score before the offline engine will name a diagnosis.
#: Lexical TF-IDF is weak; below this we say "not enough information" instead
#: of asserting a confident-looking wrong answer. Calibrated against the
#: observed distribution on DiagnosisArena (median top-1 score ~0.23).
MIN_PRECEDENT_SCORE = 0.18


def _offline_analyze(ctx: PatientContext) -> Diagnosis:
    """Deterministic funnel built from retrieved precedents and the KB.

    This exists so the demo, tests and CI work without credentials. It is
    deliberately transparent about being rule-based, and it refuses to name a
    refined diagnosis when retrieval confidence is low.
    """
    hits = retrieve(ctx.vignette, k=8)
    # The refined hypothesis needs a precedent that carries an actual label;
    # textbook entries are prose-only and cannot name a diagnosis.
    labelled = [h for h in hits if h.payload.get("diagnosis")]
    strong = [h for h in labelled if h.score >= MIN_PRECEDENT_SCORE]
    precedent = strong[0] if strong else None
    precedent_dx = precedent.payload.get("diagnosis", "") if precedent else ""
    precedent_reasoning = precedent.payload.get("reasoning", "") if precedent else ""

    masking = meds.masking_candidates(ctx.vignette, ctx.medications) if ctx.medications else []

    contradictions: list[str] = []
    hidden_triggers: list[dict] = []

    for hit in masking:
        hidden_triggers.append(
            {
                "trigger": f"{hit['drug']} - documented effect: {hit['side_effect']}",
                "evidence": "symptom terms overlap: " + ", ".join(hit["matched_terms"]),
                "source": hit["source"],
            }
        )
        contradictions.append(
            f"The reported symptoms overlap a documented effect of {hit['drug']}, "
            "so the presentation may be iatrogenic rather than a new disease."
        )

    if ctx.prior_conditions:
        contradictions.append(
            "The patient is already treated for " + ", ".join(ctx.prior_conditions) + "; "
            "the new symptoms start from that baseline."
        )

    if precedent_dx:
        contradictions.append(
            f"The closest published precedent ({precedent.payload.get('kind')}) resolved to "
            f"'{precedent_dx}', which differs from the surface reading."
        )

    if ctx.medications and not masking:
        contradictions.append(
            "None of the current medications has a documented effect matching the "
            "presentation, so an iatrogenic cause is unlikely here."
        )

    if masking:
        unifying = (
            "The presenting symptoms overlap documented adverse effects of the patient's "
            "current medication, so a single iatrogenic cause explains the picture without "
            "postulating a second disease."
        )
        confidence = "medium"
    elif precedent_dx:
        unifying = precedent_reasoning[:1200]
        confidence = "medium"
    else:
        unifying = (
            "Retrieval found no precedent confident enough to justify naming a cause. "
            "The presenting complaint alone is insufficient; the medication timeline and "
            "objective findings are needed."
        )
        confidence = "low"

    return Diagnosis(
        obvious={
            "diagnosis": _surface_diagnosis(ctx.vignette),
            "why_convincing": "Derived from the presenting complaint alone, matching the "
            "dominant symptom vocabulary.",
        },
        contradictions=contradictions,
        hidden_triggers=hidden_triggers,
        refined={
            "diagnosis": precedent_dx
            or ("adverse drug reaction (suspected)" if masking else "undetermined"),
            "confidence": confidence,
            "unifying_explanation": unifying,
            "remaining_differential": [
                h.payload.get("diagnosis") for h in labelled[:3] if h.payload.get("diagnosis")
            ][:3],
        },
        questions=_offline_questions(ctx, masking, precedent),
        plan=_offline_plan(ctx, masking, precedent_dx),
        insufficient_information=not precedent_dx and not masking,
        engine="offline",
        model="rules",
        provider="offline",
    )


def _offline_plan(ctx: PatientContext, masking: list[dict], precedent_dx: str) -> dict:
    """Management plan that matches what the funnel actually found.

    A plan that always talks about withdrawing drugs is worse than useless on a
    patient who takes none, so the branches follow the evidence trail.
    """
    actions = ["Document the full symptom timeline against every exposure."]
    risks: list[str] = []
    falsifiers: list[str] = []
    prognosis = "Depends on how early the true cause is identified."

    if masking:
        drugs = ", ".join(dict.fromkeys(m["drug"] for m in masking))
        actions.append(f"Re-evaluate the ongoing need for {drugs} with the prescriber.")
        actions.append("Check for additive toxicity across the whole medication list.")
        risks.append(
            "Withdrawing a necessary medication unsupervised can destabilise the "
            "condition it treats."
        )
        falsifiers.append("Symptoms that persist after the suspected drug is withdrawn.")
        prognosis = "Usually reversible once the offending agent is reduced or stopped."
    else:
        actions.append("Request the objective findings that separate the top differentials.")
        if ctx.medications:
            actions.append("Record start dates and doses for every current medication.")
            risks.append("An atypical drug reaction cannot be excluded from the history alone.")
            falsifiers.append("Symptom onset that clearly predates the current medication.")
        else:
            risks.append("The history may be incomplete; anchored reasoning can miss exposures.")
            falsifiers.append("A confirmed alternative cause on objective testing.")

    if precedent_dx:
        actions.append(f"Test specifically for {precedent_dx} before treating empirically.")
        falsifiers.append(f"Negative workup for {precedent_dx}.")
    else:
        falsifiers.append("No precedent is close enough to justify a targeted test yet.")

    return {
        "immediate_actions": actions,
        "risks": risks,
        "prognosis": prognosis,
        "falsifiers": falsifiers,
    }


def _offline_questions(ctx: PatientContext, masking: list[dict], precedent) -> list[dict]:
    """Follow-up questions the offline funnel can always justify.

    Medication questions come first when there is a temporal candidate; the
    generic questions are about confirming the precedent, so they stay relevant
    whether or not the patient is on drugs.
    """
    questions: list[dict] = []

    for drug in list(dict.fromkeys(m["drug"] for m in masking))[:3]:
        questions.append(
            {
                "question": f"Was {drug} started or dose-adjusted shortly before the symptoms began?",
                "why": "Temporal association is the strongest evidence for an adverse drug reaction.",
            }
        )

    if precedent is not None:
        diagnosis = precedent.payload.get("diagnosis", "")
        questions.append(
            {
                "question": f"Which objective findings would confirm or exclude {diagnosis}?",
                "why": f"The nearest published precedent ({precedent.payload.get('kind')}) "
                f"resolved to {diagnosis} at a retrieval score of {precedent.score:.2f}.",
            }
        )
    else:
        questions.append(
            {
                "question": "What is the full symptom timeline, and what changed before onset?",
                "why": "No precedent was similar enough to name a cause; the timeline is the "
                "cheapest way to separate the plausible hypotheses.",
            }
        )

    if ctx.medications and not masking:
        questions.append(
            {
                "question": "When was each current medication started, and at what dose?",
                "why": "No documented effect matched, so the timeline is needed before "
                "excluding an atypical reaction.",
            }
        )
    else:
        questions.append(
            {
                "question": "Are there occupational, dietary or travel exposures not yet recorded?",
                "why": "Hidden exposures are a common source of presentations that look like "
                "a common disease but do not respond to its treatment.",
            }
        )

    return questions


def _surface_diagnosis(vignette: str) -> str:
    """The 'obvious' label: nearest match with no context applied.

    Case reports carry an explicit `final_diagnosis`; textbook entries only
    carry prose, so those are skipped rather than mined for a sentence. A weak
    nearest neighbour is reported as such instead of being asserted.
    """
    for hit in retrieve(vignette, k=5, include_medtext=True):
        diagnosis = hit.payload.get("diagnosis")
        if diagnosis and hit.score >= MIN_PRECEDENT_SCORE:
            return diagnosis
    return "undetermined (the presenting complaint alone is non-specific)"


# ---------------------------------------------------------------------------
# Multiple-choice answering (Stage 3 evaluation)
# ---------------------------------------------------------------------------

_ANSWER_LINE = re.compile(r"answer\s*[:\-]?\s*\(?([A-D])\)?", re.I)


def extract_letter(text: str, valid: str = "ABCD") -> str:
    """Pull the chosen option letter out of a free-form reply."""
    if not text:
        return ""
    for match in _ANSWER_LINE.finditer(text):
        letter = match.group(1).upper()
        if letter in valid:
            return letter
    return ""


def _overlap_score(text: str, reference: set[str]) -> float:
    tokens = {t for t in tokenize(text) if len(t) > 3}
    if not tokens:
        return 0.0
    return len(tokens & reference) / len(tokens)


def _offline_choose(vignette: str, options: dict[str, str], reference_text: str) -> str:
    """Pick the option with the best lexical overlap against the presented text.

    Used for the BASE answer: it sees only the presenting complaint and the
    option strings, exactly like the naive single-pass assistant.
    """
    reference = {t for t in tokenize(reference_text) if len(t) > 3}
    best, best_score = "", -1.0
    for letter, text in sorted(options.items()):
        score = _overlap_score(text, reference)
        if score > best_score:
            best, best_score = letter, score
    return best


#: How many retrieved precedents vote on the offline multiple-choice answer.
VOTE_PRECEDENTS = 2


def _offline_vote(
    vignette: str,
    options: dict[str, str],
    precedents: list,
) -> str:
    """Choose an option by similarity to retrieved precedent reasoning.

    Answer options are disease *names*, which never appear in the vignette, so
    lexical overlap with the complaint is useless here. The precedents do carry
    both a diagnosis label and its reasoning, so scoring each option against
    the precedent text and accumulating with the retrieval score lets the
    context actually inform the choice. Only the top two precedents vote;
    beyond that noise dominates and accuracy falls back to chance.
    """
    letters = sorted(options)
    normed = {letter: " ".join(tokenize(options[letter])) for letter in letters}
    scores = {letter: 0.0 for letter in letters}

    usable = [h for h in precedents if h.payload.get("diagnosis")][:VOTE_PRECEDENTS]
    if not usable:
        return _offline_choose(vignette, options, vignette)

    for hit in usable:
        target = " ".join(
            tokenize(hit.payload.get("diagnosis", "") + " " + hit.payload.get("reasoning", "")[:800])
        )
        if not target:
            continue
        for letter in letters:
            if not normed[letter]:
                continue
            ratio = difflib.SequenceMatcher(None, normed[letter], target).ratio()
            scores[letter] += hit.score * ratio

    return max(letters, key=lambda letter: scores[letter])


def answer_mcq(
    ctx: PatientContext,
    options: dict[str, str],
    *,
    mode: str = "house",
    language: str = prompts.LANGUAGE_SLOVAK,
) -> tuple[str, str, Diagnosis | None]:
    """Answer a multiple-choice case.

    Returns `(letter, raw_text, diagnosis)`; `diagnosis` is None in base mode
    because the base answer has no structured reasoning behind it.
    """
    valid = "".join(sorted(options))
    if not config.offline():
        if mode == "base":
            raw = _call_llm(
                prompts.BASE_SYSTEM,
                prompts.base_mcq_prompt(ctx.vignette, options),
                max_tokens=400,
            ).strip()
            return extract_letter(raw, valid), raw, None

        raw = _call_llm(
            prompts.HOUSE_SYSTEM,
            prompts.house_mcq_prompt(ctx, options, language),
            json_mode=True,
        )
        call = LAST_CALL
        payload = extract_json(raw) or {}
        diagnosis = diagnosis_from_dict(payload, raw=raw, model=call.model if call else "")
        diagnosis.provider = call.provider if call else ""
        diagnosis.elapsed = call.elapsed if call else 0.0
        diagnosis.fallback_reason = call.fallback_reason if call else ""
        _normalise_sufficiency(diagnosis)

        # The model is asked for `chosen_option`; fall back to prose scanning
        # only when the field is missing or malformed.
        chosen = str(payload.get("chosen_option") or "").strip().upper()
        letter = chosen[:1] if chosen[:1] in valid else extract_letter(raw, valid)
        return letter, raw, diagnosis

    if mode == "base":
        # The baseline sees only the presenting complaint it was given.
        raw = f"Answer: {_offline_choose(ctx.vignette, options, ctx.vignette)}"
        return extract_letter(raw, valid), raw, None

    hits = retrieve(ctx.vignette, k=8)
    letter = _offline_vote(ctx.vignette, options, hits)
    raw = f"Answer: {letter}"
    diagnosis = _offline_analyze(ctx)

    # Keep the structured funnel consistent with the letter actually chosen:
    # the card must not state one diagnosis and answer with another.
    base_letter = _offline_choose(ctx.vignette, options, ctx.vignette)
    diagnosis.obvious = {
        "diagnosis": options.get(base_letter, ""),
        "why_convincing": "Chosen from the presenting complaint alone, without medication "
        "context, timeline or contradictions.",
    }
    if letter in options:
        diagnosis.refined = {**diagnosis.refined, "diagnosis": options[letter]}
        diagnosis.insufficient_information = False

    return extract_letter(raw, valid), raw, diagnosis
