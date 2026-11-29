"""FastAPI backend for the Dr. House Clinical Co-Pilot.

Endpoints
---------
``GET  /health``        service + model status
``GET  /demo-cases``    curated demo patients (legacy frontend)
``POST /consult``       legacy step-by-step consultation flow
``POST /api/questions`` 3-5 clarifying yes/no questions for a visit
``POST /api/analyze``   full differential analysis for the analysis screen

The LLM (Perun, OpenAI-compatible) is optional: every endpoint degrades to a
deterministic local engine built from ``DrHouseModel`` and the DDX knowledge
base, so the demo never breaks when the API is slow, offline or rate limited.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.train import (
    DrHouseModel,
    clean_display_text,
    expand_bilingual_query,
    extract_v1_targets,
    flatten_v1_input,
    load_jsonl,
)

try:  # python-dotenv is in requirements.txt, but stay importable without it
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency guard
    load_dotenv = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DEMO_CASES_PATH = DATA_DIR / "demo_cases.json"
SAMPLE_PATH = DATA_DIR / "dr_house_sample.jsonl"
KB_PATH = ROOT_DIR / "artifacts" / "kb" / "ddxkb.pkl"

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


class Settings:
    """Runtime configuration resolved from ``ai_model/.env``."""

    def __init__(self) -> None:
        self.perun_key = _env("PERUN_API_KEY")
        self.perun_base_url = _env("PERUN_BASE_URL", "https://api.telit-hackathon2026.com/v1")
        self.perun_model = _env("PERUN_MODEL", "deepseek-v4.1-flash")
        self.llm_key = _env("LLM_API_KEY")
        self.llm_base_url = _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.llm_model = _env("LLM_MODEL", "openai/gpt-oss-120b")
        self.max_tokens = _env_int("DRHOUSE_MAX_TOKENS", 14000)
        self.offline = _env("DRHOUSE_OFFLINE", "0") in {"1", "true", "True", "yes"}
        self.timeout = float(_env_int("DRHOUSE_TIMEOUT", 60))

    @staticmethod
    def _usable(key: str) -> bool:
        return bool(key) and not key.lower().startswith(("your-", "sk-xxx", "changeme"))

    def providers(self) -> List[Dict[str, str]]:
        """Ordered provider chain: Perun first, generic LLM as fallback."""
        chain: List[Dict[str, str]] = []
        if self._usable(self.perun_key):
            chain.append(
                {"name": "perun", "key": self.perun_key, "base_url": self.perun_base_url, "model": self.perun_model}
            )
        if self._usable(self.llm_key):
            chain.append(
                {"name": "llm", "key": self.llm_key, "base_url": self.llm_base_url, "model": self.llm_model}
            )
        return chain


SETTINGS = Settings()


# ---------------------------------------------------------------------------
# Knowledge base (DDXPlus prior/evidence table, 1,025,602 patients)
# ---------------------------------------------------------------------------


class _KbStub:
    """Placeholder for classes that only exist in the original training package."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 2:
            for part in state:
                if isinstance(part, dict):
                    self.__dict__.update(part)
        elif isinstance(state, dict):
            self.__dict__.update(state)


class _PermissiveUnpickler(pickle.Unpickler):
    """Load the KB artifact without importing the original ``drhouse`` package."""

    def find_class(self, module: str, name: str) -> Any:  # pickle protocol hook
        try:
            return super().find_class(module, name)
        except Exception:  # noqa: BLE001 - any import failure becomes a stub
            return type(name, (_KbStub,), {"__module__": module})


class DdxKnowledgeBase:
    """Thin, dependency-free view over ``artifacts/kb/ddxkb.pkl``."""

    def __init__(self, path: Path) -> None:
        self.available = False
        self.conditions: List[str] = []
        self.prior: Dict[str, float] = {}
        self.present: Dict[str, Dict[str, float]] = {}
        self.evidence_text: Dict[str, str] = {}
        self.severity: Dict[str, Any] = {}
        self.n_patients = 0
        self._weights: Dict[str, float] = {}
        if not path.exists():
            return
        try:
            with path.open("rb") as fh:
                data = _PermissiveUnpickler(fh).load()
            state = getattr(data, "__dict__", {}) or {}
            self.conditions = [str(item) for item in state.get("conditions") or []]
            self.prior = {str(k): float(v) for k, v in (state.get("prior") or {}).items()}
            self.present = {
                str(k): {str(e): float(p) for e, p in (v or {}).items()}
                for k, v in (state.get("present") or {}).items()
            }
            self.evidence_text = {str(k): str(v) for k, v in (state.get("evidence_text") or {}).items()}
            self.severity = dict(state.get("severity") or {})
            self.n_patients = int(state.get("n_patients") or 0)
            self._weights = self._idf_weights(state.get("idf"))
            self.available = bool(self.conditions)
        except Exception as exc:  # noqa: BLE001 - KB is optional, never crash the API
            print(f"[drhouse] knowledge base unavailable: {type(exc).__name__}: {exc}")
            self.available = False

    @staticmethod
    def _idf_weights(idf: Any) -> Dict[str, float]:
        """Rebuild evidence IDF weights from the pickled ``IdfWeights`` object."""
        state = getattr(idf, "__dict__", None)
        if not isinstance(state, dict):
            return {}
        df = state.get("_df")
        try:
            total = int(state.get("_n"))
        except (TypeError, ValueError):
            return {}
        items = getattr(df, "items", None)
        if items is None or total <= 0:
            return {}
        weights: Dict[str, float] = {}
        for term, count in items():
            try:
                weights[str(term)] = 1.0 + _safe_log(total / (1.0 + float(count)))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
        return weights

    def top_conditions(self, text: str, limit: int = 4) -> List[Dict[str, Any]]:
        """Rank DDX conditions by prior + matched evidence likelihood."""
        if not self.available or not (text or "").strip():
            return []
        terms = _evidence_terms(text)
        if not terms:
            return []
        scored: List[Dict[str, Any]] = []
        for condition in self.conditions:
            evidence = self.present.get(condition) or {}
            if not evidence:
                continue
            score = _safe_log(self.prior.get(condition, 1e-4))
            matched: List[str] = []
            for term in terms:
                probability = evidence.get(term)
                if probability is None:
                    continue
                if probability <= 0.02:
                    score += 1.2  # strongly absent evidence is informative too
                else:
                    score += self._weights.get(term, 1.0) * _safe_log(probability)
                question = self.evidence_text.get(term)
                if question:
                    matched.append(question)
            if matched:
                scored.append({"condition": condition, "score": score, "evidence": matched[:3]})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:limit]


def _safe_log(value: float) -> float:
    try:
        return math.log(max(float(value), 1e-9))
    except (TypeError, ValueError):
        return math.log(1e-9)


_TERM_STOPWORDS: Set[str] = {
    "the", "and", "with", "have", "has", "had", "you", "your", "are", "was", "were", "for", "that",
    "this", "from", "does", "did", "feel", "felt", "any", "some", "there", "been", "being", "not",
    "but", "can", "could", "would", "should", "his", "her", "its", "our", "their", "she", "him",
    "either", "somewhere", "related", "reason", "consulting", "significant", "way", "increase",
}


def _evidence_terms(text: str) -> List[str]:
    """Map free text onto DDX evidence ids whose wording appears in the text."""
    if not text:
        return []
    words = set(re.findall(r"[a-z0-9]+", text.lower())) - _TERM_STOPWORDS
    if not words:
        return []
    matches: List[str] = []
    for term, tokens in _EVIDENCE_TOKENS.items():
        if not tokens:
            continue
        overlap = len(words & tokens)
        if overlap >= 2 or (overlap >= 1 and len(tokens) <= 3):
            matches.append(term)
    return matches


# ---------------------------------------------------------------------------
# Model + knowledge base bootstrap
# ---------------------------------------------------------------------------

try:
    MODEL: Optional[DrHouseModel] = DrHouseModel()
    MODEL_ERROR = ""
except Exception as exc:  # noqa: BLE001 - the API must start even without data
    MODEL = None
    MODEL_ERROR = f"{type(exc).__name__}: {exc}"

KB = DdxKnowledgeBase(KB_PATH)

_EVIDENCE_TOKENS: Dict[str, Set[str]] = {
    term: set(re.findall(r"[a-z0-9]+", question.lower())) - _TERM_STOPWORDS
    for term, question in KB.evidence_text.items()
}

app = FastAPI(title="Dr. House Clinical Co-Pilot API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas (Python 3.9 safe: typing generics only, never ``X | Y`` annotations)
# ---------------------------------------------------------------------------


class ConsultRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    id_pacienta: Optional[str] = Field(default=None, alias="Id-pacienta")
    meno_priezvisko: Optional[str] = Field(default=None, alias="Meno-Priezvisko")
    symptomy: Optional[str] = Field(default=None, alias="Symptomy")
    zivot_tyzden: Optional[str] = Field(default=None, alias="Zivot pacienta za posledny tyzden")
    pricina_pacienta: Optional[str] = Field(default=None, alias="Pricina problemu pacienta")
    diagnoza: Optional[str] = Field(default=None, alias="Diagnoza")
    hlavna_pricina_ai: Optional[str] = Field(default=None, alias="Hlavna pricina problemu identifikovaneho AI")
    ponuka_liekov: Optional[str] = Field(default=None, alias="Ponuka liekov")
    chronicke_ochorenie: Optional[str] = Field(default=None, alias="Chronicke ochorenie, ak existuje")


class PatientPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: Optional[str] = None
    name: str = ""
    age: Optional[int] = None
    status: Optional[str] = None
    vitals: Dict[str, Any] = Field(default_factory=dict)
    lifestyle: Dict[str, Any] = Field(default_factory=dict)


class PastVisit(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: Optional[str] = None
    title: Optional[str] = None
    notes: Optional[str] = None


class AnswerItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: Optional[str] = None
    question: str = ""
    answer: Optional[str] = None


class QuestionsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient: PatientPayload = Field(default_factory=PatientPayload)
    past_visits: List[PastVisit] = Field(default_factory=list)
    symptoms: str = ""


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient: PatientPayload = Field(default_factory=PatientPayload)
    past_visits: List[PastVisit] = Field(default_factory=list)
    symptoms: str = ""
    answers: List[AnswerItem] = Field(default_factory=list)


def _clean(val: Optional[str]) -> str:
    return (val or "").strip()


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------


def call_llm(system_prompt: str, user_prompt: str) -> Tuple[Optional[str], str]:
    """Call the configured provider chain. Returns ``(text, note)``."""
    if SETTINGS.offline:
        return None, "DRHOUSE_OFFLINE=1 (local engine only)"
    providers = SETTINGS.providers()
    if not providers:
        return None, "no API key configured in ai_model/.env"

    try:
        from openai import OpenAI
    except ImportError:
        return None, "openai package is not installed"

    last_note = ""
    for provider in providers:
        try:
            client = OpenAI(
                api_key=provider["key"],
                base_url=provider["base_url"],
                timeout=SETTINGS.timeout,
                max_retries=0,
            )
            started = time.time()
            completion = client.chat.completions.create(
                model=provider["model"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=SETTINGS.max_tokens,
            )
            text = (completion.choices[0].message.content or "").strip()
            if text:
                print(f"[drhouse] {provider['name']} answered in {time.time() - started:.1f}s")
                return text, ""
            last_note = f"{provider['name']} returned an empty answer"
        except Exception as exc:  # noqa: BLE001 - fall through to the next provider
            last_note = f"{provider['name']} failed: {type(exc).__name__}: {exc}"
            print(f"[drhouse] {last_note}")
    return None, last_note


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Strip ``think`` blocks / markdown fences and parse the JSON object."""
    if not text:
        return None
    candidate = _THINK_RE.sub(" ", text)
    parts = candidate.rsplit("</think", 1)
    if len(parts) == 2:
        candidate = parts[-1]
    fences = _FENCE_RE.findall(candidate)
    if fences:
        candidate = max(fences, key=len)
    candidate = candidate.strip()
    for attempt in (candidate, _first_json_object(candidate)):
        if not attempt:
            continue
        try:
            parsed = json.loads(_strip_trailing_commas(attempt))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------


def _format_vitals(vitals: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key, value in (vitals or {}).items():
        text = _clean(str(value))
        if text:
            parts.append(f"{key}: {text}")
    return "; ".join(parts)


def _format_lifestyle(lifestyle: Any) -> str:
    parts: List[str] = []
    if isinstance(lifestyle, dict):
        for key, value in lifestyle.items():
            text = _clean(str(value))
            if text:
                parts.append(f"{key}: {text}")
    elif isinstance(lifestyle, list):
        for row in lifestyle:
            if isinstance(row, dict):
                label = _clean(str(row.get("label", "")))
                value = _clean(str(row.get("value", "")))
                if label or value:
                    parts.append(f"{label}: {value}".strip(": "))
            elif isinstance(row, str) and row.strip():
                parts.append(row.strip())
    return "; ".join(parts)


def _format_visits(past_visits: Sequence[PastVisit]) -> str:
    lines: List[str] = []
    for visit in past_visits:
        date = _clean(visit.date) or "unknown date"
        title = _clean(visit.title) or "visit"
        notes = _clean(visit.notes)
        lines.append(f"- {date} · {title}" + (f" — {notes}" if notes else ""))
    return "\n".join(lines)


def _format_answers(answers: Sequence[AnswerItem]) -> str:
    lines: List[str] = []
    for answer in answers:
        verdict = _clean(answer.answer)
        if verdict:
            lines.append(f"- {_clean(answer.question)} -> {verdict}")
    return "\n".join(lines)


_SYMPTOM_SEPARATORS = re.compile(r"[,\n;·]+")


def _kb_context(
    symptoms: str,
    past_visits: Sequence[PastVisit],
    lifestyle_text: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Knowledge-base reasoning context shared by both endpoints."""
    if not KB.available:
        return "", []
    query = " ".join(
        [symptoms, lifestyle_text] + [f"{_clean(v.title)} {_clean(v.notes)}" for v in past_visits]
    )
    matches = KB.top_conditions(expand_bilingual_query(query), limit=5)
    if not matches:
        return "", []
    lines = [
        f"- {item['condition']} (severity {KB.severity.get(item['condition'], '?')})" for item in matches
    ]
    return "\n".join(lines), matches


# ---------------------------------------------------------------------------
# Local fallback engines
# ---------------------------------------------------------------------------


def _local_predict(symptoms: str, lifestyle_text: str, chronic: str = "") -> Dict[str, str]:
    if MODEL is None:
        return {
            "Diagnoza": "Requires targeted differential diagnosis",
            "Hlavna pricina problemu identifikovaneho AI": (
                "Symptom pattern is non-specific and the local model is unavailable."
            ),
            "Ponuka liekov": "Basic labs, hydration and reassessment.",
        }
    try:
        return MODEL.predict(symptoms=symptoms, lifestyle=lifestyle_text, chronic=chronic)
    except Exception as exc:  # noqa: BLE001
        print(f"[drhouse] local predict failed: {type(exc).__name__}: {exc}")
        return {
            "Diagnoza": "Requires targeted differential diagnosis",
            "Hlavna pricina problemu identifikovaneho AI": "Local model could not score this visit.",
            "Ponuka liekov": "Basic labs, hydration and reassessment.",
        }


_SYMPTOM_QUESTION_RULES: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = [
    (
        ("broken", "fracture", "fractur", "bone", "zlom", "kost"),
        (
            "Did the injury happen with a clear trauma, or did the bone give way during normal movement?",
            "Is the pain strictly limited to one spot, or does it spread along the whole limb?",
            "Can the patient bear weight or move the limb at all without support?",
        ),
    ),
    (
        ("leg", "knee", "ankle", "foot", "thigh", "calf", "hip", "noha", "koleno", "clenok"),
        (
            "Did the leg pain start suddenly after a specific movement, or build up gradually over days?",
            "Is the leg swollen, warm or discoloured compared with the other side?",
            "Does the pain worsen when the patient stands, walks or climbs stairs?",
        ),
    ),
    (
        ("arm", "shoulder", "elbow", "wrist", "hand", "ruka", "rameno", "laket", "zapastie"),
        (
            "Did the arm pain start after lifting, a fall or an awkward movement?",
            "Is there any numbness, tingling or weakness in the fingers?",
        ),
    ),
    (
        ("back", "spine", "chrbat", "chrbtica", "bolest chrbta"),
        (
            "Does the back pain travel down one leg, or stay localised in the back?",
            "Is the pain worse at rest, at night, or when the patient bends forward?",
        ),
    ),
    (
        ("neck", "stiff", "krk", "sija", "tuhy"),
        (
            "Is the neck stiffness accompanied by fever or an inability to touch the chest with the chin?",
            "Did the neck pain start after a wrong posture, a draft or a sudden movement?",
        ),
    ),
    (
        ("throat", "tickle", "reflux", "heartburn", "hrdlo", "krcel", "palenie"),
        (
            "Does the throat irritation appear mainly in the morning or after late meals?",
            "Is swallowing painful, or is it only a constant tickle without pain?",
        ),
    ),
    (
        ("headache", "migrain", "dizzy", "dizziness", "hlava", "zavrat", "bolest hlavy"),
        (
            "Is the headache or dizziness worst right after waking up?",
            "Is the headache one-sided and pulsating, or a pressure band around the whole head?",
        ),
    ),
    (
        ("fatigue", "tired", "exhaust", "unava", "vycerpan"),
        (
            "Did the fatigue start after an infection, a new medication or a change in routine?",
            "Is the fatigue worse in the morning or does it build up during the day?",
        ),
    ),
    (
        ("cough", "kasel", "breath", "dyspnea", "dusnost", "wheez"),
        (
            "Is the cough or breathlessness worse at night or in a closed, dusty room?",
            "Is the cough dry, or does the patient bring up sputum?",
        ),
    ),
    (
        ("palpitation", "tachycardia", "busenie", "srdce", "chest", "hrud"),
        (
            "Do the palpitations start after coffee, stress or standing up quickly?",
            "Does the chest discomfort radiate to the arm, jaw or back?",
        ),
    ),
    (
        ("abdominal", "stomach", "nausea", "bruch", "zaludok", "nevolnost", "vomit"),
        (
            "Is the abdominal discomfort relieved by eating or does it worsen after meals?",
            "Is there any vomiting, diarrhoea or blood in the stool?",
        ),
    ),
    (
        ("rash", "skin", "vyrazka", "koza", "itch", "svrbenie"),
        (
            "Did the skin change appear after a new medication, food or chemical exposure?",
            "Is the rash spreading, or limited to the area of first contact?",
        ),
    ),
    (
        ("fever", "temperature", "horucka", "teplota", "chills"),
        (
            "Has the fever been measured above 38 °C, and for how many days?",
            "Did the fever start suddenly with chills, or creep up gradually?",
        ),
    ),
    (
        ("urine", "urinary", "bladder", "moc", "mocenie", "burning when"),
        (
            "Is there burning, urgency or blood when the patient passes urine?",
            "Is the fluid intake low enough to darken the urine?",
        ),
    ),
]


def _fallback_questions(
    patient: PatientPayload,
    past_visits: Sequence[PastVisit],
    symptoms: str,
) -> List[Dict[str, str]]:
    """Deterministic question engine used when the LLM is unavailable."""
    low = (symptoms or "").lower()

    # Round-robin over the matched rules so one verbose rule cannot crowd out
    # another symptom the doctor mentioned.
    matched_rules = [
        candidates
        for keywords, candidates in _SYMPTOM_QUESTION_RULES
        if any(keyword in low for keyword in keywords)
    ]
    symptom_questions: List[str] = []
    depth = 0
    while len(symptom_questions) < 4 and depth < 3 and matched_rules:
        for candidates in matched_rules:
            if depth >= len(candidates) or len(symptom_questions) >= 4:
                continue
            question = candidates[depth]
            if question not in symptom_questions:
                symptom_questions.append(question)
        depth += 1

    lifestyle = {str(k).lower(): _clean(str(v)) for k, v in (patient.lifestyle or {}).items()}

    def lifestyle_value(*needles: str) -> str:
        for key, value in lifestyle.items():
            if any(needle in key for needle in needles):
                return value
        return ""

    context_questions: List[str] = []
    if past_visits:
        visit = past_visits[0]
        title = _clean(visit.title) or "the last visit"
        date = _clean(visit.date) or "the previous visit"
        context_questions.append(
            f"Did the current symptoms start or clearly worsen after the {title} on {date}?"
        )

    watch_sleep = lifestyle_value("watch")
    self_sleep = lifestyle_value("self")
    if watch_sleep and self_sleep and watch_sleep != self_sleep:
        context_questions.append(
            f"Does the patient confirm the {watch_sleep} of sleep measured by the watch "
            f"rather than the reported {self_sleep}?"
        )
    elif watch_sleep:
        context_questions.append(
            f"Has the measured sleep stayed around {watch_sleep} on most nights this week?"
        )

    water = lifestyle_value("water", "fluid")
    if water:
        context_questions.append(f"Is fluid intake still around {water}?")

    coffee = lifestyle_value("coffee", "caffeine")
    if coffee:
        context_questions.append(f"Is caffeine intake still {coffee}, including any cup after 14:00?")

    stress = lifestyle_value("stress")
    if stress:
        context_questions.append(f"Would the patient rate stress this week as {stress} or higher?")

    temperature = ""
    for key, value in (patient.vitals or {}).items():
        if "temp" in str(key).lower():
            temperature = _clean(str(value))
    if temperature:
        context_questions.append(f"Has the temperature stayed near {temperature} without antipyretics?")

    generic_questions = [
        "Has there been any new medication, supplement or antibiotic in the last two weeks?",
        "Is there any unintentional weight loss, night sweats or fever the patient has not reported?",
        "Did the patient travel, change housing or start a new physical activity recently?",
    ]

    # Symptoms come first and always keep at least 3 slots so the questions stay
    # about the complaint the doctor actually typed.
    questions: List[str] = list(symptom_questions)
    questions.extend(context_questions)
    questions.extend(generic_questions)

    unique: List[str] = []
    for question in questions:
        if question not in unique:
            unique.append(question)
    return [{"id": f"q{index + 1}", "text": text} for index, text in enumerate(unique[:5])]


_CURATED_DIFFERENTIAL: Tuple[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]], ...] = (
    (
        ("broken", "fracture", "fractur", "bone", "zlom", "leg", "knee", "ankle", "thigh", "calf", "hip"),
        (
            ("Occult or stress fracture",
             "A fracture can be invisible on plain film; localized bony tenderness would confirm it."),
            ("Ligament or meniscal injury",
             "Soft-tissue injury reproduces the same pain pattern without a visible bone lesion."),
            ("Deep vein thrombosis",
             "Unilateral swelling and warmth in an immobilized limb would point to a thrombotic cause."),
        ),
    ),
    (
        ("back", "spine", "chrbat", "chrbtica"),
        (
            ("Radicular compression",
             "Pain radiating down one leg suggests nerve-root involvement rather than muscle strain."),
            ("Renal or ureteric colic",
             "Flank pain that moves with posture can mimic a musculoskeletal back problem."),
            ("Inflammatory spondylopathy",
             "Morning stiffness improving with movement would favour an inflammatory cause."),
        ),
    ),
    (
        ("throat", "tickle", "reflux", "heartburn", "hrdlo", "krcel", "palenie"),
        (
            ("Laryngopharyngeal reflux",
             "Silent reflux typically produces a morning tickle without typical heartburn."),
            ("Post-nasal drip",
             "Drainage from the sinuses irritates the throat mainly at night and on waking."),
            ("Vocal-cord strain",
             "Sustained voice use explains a persistent tickle without infection."),
        ),
    ),
    (
        ("headache", "migrain", "hlava", "bolest hlavy", "dizzy", "zavrat"),
        (
            ("Cervicogenic headache",
             "Neck posture and muscular tension frequently reproduce a morning headache."),
            ("Medication-overuse headache",
             "Regular analgesic use paradoxically sustains a daily headache pattern."),
            ("Sleep-apnoea related headache",
             "Nocturnal desaturation produces morning headache and daytime drowsiness together."),
        ),
    ),
    (
        ("cough", "kasel", "breath", "dyspnea", "dusnost", "wheez"),
        (
            ("Asthma or reactive airway disease",
             "Variable airflow obstruction explains a cough that worsens at night."),
            ("Gastro-oesophageal reflux",
             "Acid exposure at night irritates the airway without any respiratory infection."),
            ("Post-infectious airway hyperreactivity",
             "A cough persisting weeks after an infection is common and self-limiting."),
        ),
    ),
    (
        ("palpitation", "tachycardia", "busenie", "srdce", "chest", "hrud"),
        (
            ("Paroxysmal supraventricular tachycardia",
             "A sudden-onset, sudden-offset racing heart suggests a re-entrant rhythm."),
            ("Hyperthyroidism",
             "Palpitations with weight loss or tremor point to thyroid overactivity."),
            ("Anaemia",
             "Low haemoglobin produces compensatory tachycardia and fatigue."),
        ),
    ),
    (
        ("abdominal", "stomach", "bruch", "zaludok", "nausea", "nevolnost", "vomit"),
        (
            ("Peptic ulcer disease",
             "Epigastric pain tied to meals suggests mucosal ulceration."),
            ("Biliary colic",
             "Right-upper-quadrant pain after fatty meals points to gallstones."),
            ("Irritable bowel syndrome",
             "Alternating bowel habit with pain relieved by defecation fits a functional cause."),
        ),
    ),
    (
        ("urine", "urinary", "moc", "mocenie", "bladder"),
        (
            ("Pyelonephritis",
             "Fever with flank pain would escalate a simple cystitis to upper-tract infection."),
            ("Urethritis",
             "Irritation without frequency can be urethral rather than bladder in origin."),
            ("Nephrolithiasis",
             "Colicky flank pain with blood in the urine mimics infection."),
        ),
    ),
    (
        ("rash", "skin", "vyrazka", "koza", "itch", "svrbenie"),
        (
            ("Contact dermatitis",
             "A rash confined to the contact area favours an external trigger."),
            ("Drug eruption",
             "A new medication started 1-2 weeks earlier is the usual culprit."),
            ("Fungal infection",
             "A slowly spreading, scaly border is typical of a dermatophyte."),
        ),
    ),
    (
        ("fever", "temperature", "horucka", "teplota", "chills"),
        (
            ("Viral syndrome",
             "Most short febrile illnesses with mild symptoms are self-limiting viral infections."),
            ("Bacterial focus",
             "A localized bacterial source needs to be excluded before settling on a viral cause."),
            ("Drug fever",
             "A newly started medication can produce fever without another source."),
        ),
    ),
)


def _differential_for(symptoms: str, lifestyle_text: str) -> List[Tuple[str, str]]:
    """Return curated competing diagnoses that fit the recorded complaint."""
    low = str(symptoms or "").lower()
    picked: List[Tuple[str, str]] = []
    for keywords, candidates in _CURATED_DIFFERENTIAL:
        if not any(keyword in low for keyword in keywords):
            continue
        for item in candidates:
            if item not in picked:
                picked.append(item)
        if len(picked) >= 4:
            break
    if not picked:
        picked = [
            (
                "Sleep-debt driven decompensation",
                "Short or fragmented sleep is the most common non-specific driver behind this pattern.",
            ),
            (
                "Stress-related functional overlay",
                "Autonomic symptoms without a structural explanation are frequently stress-driven.",
            ),
        ]
    return picked[:4]



def _fallback_analysis(
    req: AnalyzeRequest,
    kb_matches: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic analysis built from DrHouseModel + KB + the doctor's answers."""
    lifestyle_text = _format_lifestyle(req.patient.lifestyle)
    vitals_text = _format_vitals(req.patient.vitals)
    prediction = _local_predict(req.symptoms, lifestyle_text)

    obvious = clean_display_text(prediction.get("Diagnoza")) or "The obvious surface diagnosis"
    root = clean_display_text(prediction.get("Hlavna pricina problemu identifikovaneho AI")) or obvious

    yes_count = sum(1 for answer in req.answers if _clean(answer.answer).lower() == "yes")
    no_count = sum(1 for answer in req.answers if _clean(answer.answer).lower() == "no")
    total_answers = max(1, yes_count + no_count)
    shift = (yes_count - no_count) / total_answers  # -1 .. 1

    primary_score = 62.0 + 12.0 * shift

    # The "obvious trap" is rejected on purpose, so it must never come back as a
    # ranked hypothesis - that would contradict the card right next to it.
    root_title = _short_title(_pick_root_title(root, req.symptoms, lifestyle_text), obvious)
    trap_title = _short_title(_pick_trap_title(obvious, req.symptoms, lifestyle_text), "The obvious surface diagnosis")

    hypotheses: List[Dict[str, Any]] = [
        {
            "id": "h1",
            "title": root_title,
            "score": primary_score,
            "summary": (
                "Root-cause reading built from today's symptoms, lifestyle data and "
                f"{yes_count}/{total_answers} confirming answers."
            ),
            "reasoning_steps": [
                f"Doctor note: {_clean(req.symptoms) or 'no symptom text'}.",
                f"Lifestyle and wearable context: {lifestyle_text or 'not recorded'}.",
                f"Vitals recorded today: {vitals_text or 'not recorded'}.",
                f"Doctor confirmed {yes_count} clarifying question(s) and rejected {no_count}.",
                f"Local Dr.House model reading: {root_title}.",
                _weight_shift_note(shift),
            ],
        }
    ]

    used_keys = {_title_key(root_title), _title_key(trap_title)}
    remaining = max(8.0, 100.0 - primary_score)

    kb_alternates: List[Tuple[str, str]] = []
    for match in kb_matches:
        candidate_title = _short_title(str(match["condition"]), "Knowledge-base candidate")
        kb_alternates.append(
            (
                candidate_title,
                "Ranked by the DDXPlus knowledge base built from 1,025,602 patients.",
            )
        )

    alternates: List[Tuple[str, str]] = _differential_for(req.symptoms, lifestyle_text) + kb_alternates
    for title, summary in alternates:
        if len(hypotheses) >= 3:
            break
        if _title_key(title) in used_keys:
            continue
        used_keys.add(_title_key(title))
        hypotheses.append(
            {
                "id": f"h{len(hypotheses) + 1}",
                "title": title,
                "score": remaining / 2.0,
                "summary": summary,
                "reasoning_steps": [
                    "Retained as a competing explanation that the current data cannot exclude.",
                    _weight_shift_note(shift),
                ],
            }
        )

    evidence: List[Dict[str, Any]] = [
        {
            "id": "e1",
            "source": "Symptoms",
            "text": _clean(req.symptoms) or "No symptom text recorded",
            "type": "supports",
            "related_hypotheses": [item["id"] for item in hypotheses[:2]],
        }
    ]
    if req.past_visits:
        visit = req.past_visits[0]
        evidence.append(
            {
                "id": f"e{len(evidence) + 1}",
                "source": f"Past visit · {_clean(visit.date) or 'date unknown'}",
                "text": f"{_clean(visit.title) or 'Visit'} — {_clean(visit.notes) or 'no notes recorded'}",
                "type": "supports",
                "related_hypotheses": [item["id"] for item in hypotheses[:2]],
            }
        )
    if lifestyle_text:
        evidence.append(
            {
                "id": f"e{len(evidence) + 1}",
                "source": "Lifestyle / Apple Watch",
                "text": lifestyle_text,
                "type": "supports",
                "related_hypotheses": ["h1"],
            }
        )
    if vitals_text:
        evidence.append(
            {
                "id": f"e{len(evidence) + 1}",
                "source": "Vitals",
                "text": vitals_text,
                "type": "supports",
                "related_hypotheses": [item["id"] for item in hypotheses[:2]],
            }
        )
    for index, answer in enumerate(req.answers, start=1):
        verdict = _clean(answer.answer)
        if not verdict:
            continue
        evidence.append(
            {
                "id": f"e{len(evidence) + 1}",
                "source": f"Doctor Q&A · answer {index}",
                "text": f"{_clean(answer.question)} -> {verdict}",
                "type": "supports" if verdict.lower() == "yes" else "noise",
                "related_hypotheses": ["h1"],
            }
        )

    return {
        "obvious_trap": {
            "title": trap_title,
            "reason": f"Rejected as the primary explanation because {_rejection_reason(req, no_count, yes_count)}.",
        },
        "data_contradiction": {"summary": _local_contradiction(req, vitals_text)},
        "evidence": evidence,
        "hypotheses": hypotheses,
    }


def _local_contradiction(req: AnalyzeRequest, vitals_text: str) -> str:
    lifestyle = {str(k).lower(): _clean(str(v)) for k, v in (req.patient.lifestyle or {}).items()}
    watch = next((value for key, value in lifestyle.items() if "watch" in key), "")
    reported = next((value for key, value in lifestyle.items() if "self" in key), "")
    if watch and reported and watch != reported:
        return (
            f"Apple Watch measures {watch} of sleep while the patient reports {reported}; "
            "sleep-related history cannot be taken at face value."
        )
    if "38." in vitals_text or "39." in vitals_text:
        return "Recorded temperature is elevated while the doctor's answers describe no febrile course."
    rejected = [answer for answer in req.answers if _clean(answer.answer).lower() == "no"]
    if rejected and req.past_visits:
        previous = _clean(req.past_visits[0].title) or "the previous visit"
        return (
            f"The record suggests a link with '{previous}', but the doctor rejected the question "
            f"'{_clean(rejected[0].question)}'."
        )
    return ""


def _weight_shift_note(shift: float) -> str:
    points = int(round(abs(6.0 * shift)))
    if points <= 0:
        return "The doctor's answers left its weight unchanged."
    direction = "lower" if shift > 0 else "higher"
    unit = "point" if points == 1 else "points"
    return f"The doctor's answers pushed its weight {points} {unit} {direction}."


def _rejection_reason(req: AnalyzeRequest, no_count: int, yes_count: int) -> str:
    bits: List[str] = []
    if req.past_visits:
        bits.append(f"the history contains {len(req.past_visits)} earlier visit(s)")
    if req.patient.lifestyle:
        bits.append("wearable and lifestyle data add a trigger the surface reading ignores")
    if no_count or yes_count:
        bits.append(f"the doctor's answers ({yes_count} yes / {no_count} no) contradict it")
    return "; ".join(bits) or "it explains the symptom without its trigger"


_TRIGGER_WORDS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("broken", "fracture", "fractur", "bone", "zlom", "kost"), "Post-traumatic bony injury"),
    (("leg", "knee", "ankle", "thigh", "calf", "hip", "noha", "koleno"), "Lower-limb musculoskeletal strain"),
    (("back pain", "spine", "chrbat", "chrbtica"), "Mechanical back pain"),
    (("arm", "shoulder", "wrist", "elbow", "ruka", "rameno"), "Upper-limb musculoskeletal strain"),
    (("urine", "urinary", "mocenie", "bladder"), "Urinary tract irritation"),
    (("fever", "horucka", "teplota", "chills"), "Febrile illness of unclear source"),
    (("lead", "paint", "solvent", "inhal"), "Toxic inhalation exposure"),
    (("alcohol", "ethanol", "binge"), "Alcohol-related dehydration"),
    (("sleep deprivation", "sleep debt", "insomnia"), "Sleep-debt driven decompensation"),
    (("caffeine", "coffee"), "Caffeine-triggered autonomic response"),
    (("reflux", "gastrit", "heartburn", "acid"), "Laryngopharyngeal reflux"),
    (("throat", "tickle", "pharyng"), "Chronic throat irritation"),
    (("orthost", "dizz", "standing up"), "Orthostatic dysregulation"),
    (("palpitation", "tachycard", "arrhythm"), "Autonomic / cardiac rhythm trigger"),
    (("cough", "dyspnea", "breathless", "wheez"), "Airway irritation"),
    (("headache", "migrain", "cephalg"), "Recurrent headache pattern"),
    (("stress", "anxiety", "tension"), "Stress-related functional symptoms"),
    (("travel", "tropical"), "Travel-related infection"),
    (("dust", "mould", "mold", "allerg"), "Environmental exposure"),
    (("kombinacia", "kombin\u00e1cia", "combination", "vyzaduje vylucenie"), "Lifestyle-triggered symptom pattern"),
)


def _short_title(text: str, fallback_text: str) -> str:
    """Turn a long model sentence into a card-sized clinical headline."""
    candidate = clean_display_text(text) or fallback_text
    candidate = re.split(r"\s+[—-]\s+|;|\.\s", candidate)[0].strip()
    if len(candidate) > 68:
        low = candidate.lower()
        for keywords, headline in _TRIGGER_WORDS:
            if any(keyword in low for keyword in keywords) and headline.lower() not in low:
                return headline
        candidate = candidate[:65].rstrip() + "..."
    return candidate or "Undifferentiated presentation"


def _title_key(text: str) -> str:
    """Comparison key so 'Bronchitis' and 'bronchitis.' count as the same diagnosis."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _symptom_headline(symptoms: str, lifestyle_text: str) -> str:
    """Pick a patient-data-driven headline from the trigger vocabulary."""
    for source in (symptoms, lifestyle_text):
        low = str(source or "").lower()
        if not low:
            continue
        for keywords, headline in _TRIGGER_WORDS:
            if any(keyword in low for keyword in keywords):
                return headline
    return ""


def _shares_vocabulary(title: str, text: str) -> bool:
    """True when the model headline echoes at least one word from the patient data."""
    source = str(text or "").lower()
    words = [word for word in re.findall(r"[a-z]{4,}", str(title or "").lower())]
    return any(word in source for word in words)


def _pick_root_title(model_root: str, symptoms: str, lifestyle_text: str) -> str:
    """Keep the model headline only when it is anchored in the recorded data."""
    derived = _symptom_headline(symptoms, lifestyle_text)
    if not derived or _title_key(derived) == _title_key(model_root):
        return model_root
    if _shares_vocabulary(model_root, f"{symptoms} {lifestyle_text}"):
        return model_root
    return derived


_SURFACE_DIAGNOSES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("broken", "fracture", "fractur", "bone", "zlom"), "Simple soft-tissue sprain"),
    (("leg", "knee", "ankle", "thigh", "calf", "hip"), "Muscle strain of the leg"),
    (("urine", "urinary", "mocenie"), "Uncomplicated urinary tract infection"),
    (("blurred vision", "vision", "visual"), "Hypertensive urgency"),
    (("headache", "migrain", "cephalg"), "Tension-type headache"),
    (("sore throat", "throat", "pharyng"), "Acute pharyngitis"),
    (("cough", "wheez", "sputum"), "Acute bronchitis"),
    (("fever", "febrile", "temperature"), "Viral infection"),
    (("palpitation", "tachycard", "chest"), "Anxiety-related tachycardia"),
    (("nausea", "vomit", "diarrh", "abdominal"), "Acute gastroenteritis"),
    (("dizz", "orthost", "standing up"), "Orthostatic hypotension"),
    (("fatigue", "tired", "exhaust"), "Anemia workup"),
    (("rash", "itch", "urticar"), "Allergic dermatitis"),
    (("back pain", "arthralg", "joint"), "Mechanical musculoskeletal pain"),
)


def _pick_trap_title(model_trap: str, symptoms: str, lifestyle_text: str) -> str:
    """Keep the model's surface diagnosis only when the recorded data backs it."""
    data_text = f"{symptoms} {lifestyle_text}"
    if _shares_vocabulary(model_trap, data_text):
        return model_trap
    low = str(symptoms or "").lower()
    for keywords, headline in _SURFACE_DIAGNOSES:
        if any(keyword in low for keyword in keywords):
            return headline
    return model_trap


# ---------------------------------------------------------------------------
# Response normalisation
# ---------------------------------------------------------------------------


def _dedupe_hypotheses(hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse hypotheses that resolved to the same short title."""
    merged: Dict[str, Dict[str, Any]] = {}
    for item in hypotheses:
        key = str(item.get("title", "")).strip().lower()
        current = merged.get(key)
        if current is None:
            merged[key] = item
            continue
        if float(item.get("score") or 0) > float(current.get("score") or 0):
            item["score"] = float(item.get("score") or 0) + float(current.get("score") or 0)
            merged[key] = item
        else:
            current["score"] = float(current.get("score") or 0) + float(item.get("score") or 0)
    return list(merged.values())


def _normalize_scores(hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort by score descending and make the percentages sum to exactly 100."""
    cleaned = [item for item in hypotheses if isinstance(item, dict)]
    for item in cleaned:
        try:
            item["score"] = max(0.0, float(item.get("score") or 0))
        except (TypeError, ValueError):
            item["score"] = 0.0
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: float(item.get("score") or 0), reverse=True)

    total = sum(float(item["score"]) for item in cleaned)
    shares = [100.0 / len(cleaned)] * len(cleaned) if total <= 0 else [
        float(item["score"]) * 100.0 / total for item in cleaned
    ]

    scores = [int(value) for value in shares]
    remainder = 100 - sum(scores)
    order = sorted(range(len(shares)), key=lambda index: shares[index] - scores[index], reverse=True)
    for index in order[: max(0, remainder)]:
        scores[index] += 1
    for item, score in zip(cleaned, scores):
        item["score"] = int(score)
    return cleaned


def _normalize_analysis(raw: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    trap = raw.get("obvious_trap") if isinstance(raw.get("obvious_trap"), dict) else {}
    contradiction = raw.get("data_contradiction")
    if not isinstance(contradiction, dict):
        contradiction = {}

    title = _clean(str(trap.get("title", ""))) or _clean(str(fallback["obvious_trap"]["title"]))
    reason = _clean(str(trap.get("reason", ""))) or _clean(str(fallback["obvious_trap"]["reason"]))

    hypotheses_raw = raw.get("hypotheses")
    hypotheses: List[Dict[str, Any]] = []
    if isinstance(hypotheses_raw, list):
        for index, item in enumerate(hypotheses_raw[:4]):
            if not isinstance(item, dict):
                continue
            steps = item.get("reasoning_steps")
            if isinstance(steps, str):
                steps = [steps]
            step_list = [
                clean_display_text(str(step)) for step in steps if str(step).strip()
            ] if isinstance(steps, list) else []
            hypotheses.append(
                {
                    "id": _clean(str(item.get("id", ""))) or f"h{index + 1}",
                    "title": _short_title(str(item.get("title", "")), f"Hypothesis {index + 1}"),
                    "score": item.get("score", 0),
                    "summary": clean_display_text(str(item.get("summary", ""))) or "No summary provided.",
                    "reasoning_steps": step_list[:6],
                }
            )
    if not hypotheses:
        hypotheses = [dict(item) for item in fallback["hypotheses"]]

    hypotheses = _dedupe_hypotheses(hypotheses)
    trap_key = _title_key(title)
    if trap_key:
        kept = [item for item in hypotheses if _title_key(item["title"]) != trap_key]
        if kept:
            hypotheses = kept
    hypotheses = _normalize_scores(hypotheses)
    valid_ids = {item["id"] for item in hypotheses}
    primary_id = hypotheses[0]["id"] if hypotheses else "h1"

    evidence_raw = raw.get("evidence")
    evidence: List[Dict[str, Any]] = []
    if isinstance(evidence_raw, list):
        for index, item in enumerate(evidence_raw[:10]):
            if not isinstance(item, dict):
                continue
            kind = _clean(str(item.get("type", "supports"))).lower()
            if kind not in {"supports", "contradiction", "noise"}:
                kind = "noise"
            related = item.get("related_hypotheses")
            if not isinstance(related, list):
                related = []
            related = [str(ref) for ref in related if str(ref) in valid_ids] or [primary_id]
            evidence.append(
                {
                    "id": _clean(str(item.get("id", ""))) or f"e{index + 1}",
                    "source": clean_display_text(str(item.get("source", ""))) or "Clinical context",
                    "text": clean_display_text(str(item.get("text", ""))) or "No detail provided.",
                    "type": kind,
                    "related_hypotheses": related,
                }
            )
    if not evidence:
        evidence = [dict(item) for item in fallback["evidence"]]

    summary = contradiction.get("summary")
    if not isinstance(summary, str):
        summary = str(summary or "")
    if not summary.strip():
        summary = _clean(str(fallback["data_contradiction"]["summary"]))

    return {
        "obvious_trap": {"title": title, "reason": reason},
        "data_contradiction": {"summary": summary},
        "evidence": evidence,
        "hypotheses": hypotheses,
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

QUESTION_SYSTEM_PROMPT = """You are Dr. House, a senior internal-medicine attending who distrusts the obvious diagnosis.
You receive one patient (vitals + lifestyle/wearable data), the past visit history and the doctor's note for today's visit.
Write clarifying YES/NO questions a clinician can answer immediately at the bedside.

Hard rules:
- Produce between 3 and 5 questions, never fewer, never more.
- Every question must be answerable with Yes or No only. No open questions, no what/why/how.
- Each question must connect at least two sources: today's symptoms, a past visit, a wearable/lifestyle value,
  a vital sign or an internal contradiction in the data.
- Target hidden triggers and inconsistencies (measured vs reported sleep, fluid intake, caffeine timing,
  medication changes, exposure) instead of restating the symptoms.
- No duplicates, no explanations, no numbering inside the text.
- Write in the language of the doctor's note; if it is mixed or ambiguous, write in English.

Answer with a single JSON object and nothing else:
{"questions": [{"id": "q1", "text": "Question?"}]}"""


ANALYZE_SYSTEM_PROMPT = """You are Dr. House, a diagnostic reasoning engine for a clinical decision-support screen.
You receive the patient, vitals, lifestyle/wearable data, past visits, today's doctor note, the doctor's answers to the
clarifying questions, a local model reading and knowledge-base candidates.

Hard rules:
- Reject the obvious surface diagnosis and explain why the history, the wearable data or the answers rule it out.
- Report a data contradiction only when the data really conflicts (for example measured vs reported sleep, home vs clinic BP,
  an answer that contradicts a past visit). If there is no conflict, return an empty string for the summary.
- Evidence items must be concrete facts pulled from the provided data, never generic statements. Each item references the
  hypotheses it supports through related_hypotheses ids.
- Give 2 to 4 hypotheses. Scores are integers between 0 and 100 and must sum to exactly 100.
- reasoning_steps: 2 to 5 short, concrete steps per hypothesis.
- Never invent labs or measurements that were not provided.
- Write clinical text in English.

Answer with a single JSON object and nothing else:
{
  "obvious_trap": {"title": "rejected obvious diagnosis", "reason": "why it does not fit"},
  "data_contradiction": {"summary": "contradiction found, or an empty string"},
  "evidence": [{"id": "e1", "source": "Past visit · Oct 12 / Lifestyle / Doctor Q&A / Symptoms", "text": "fact", "type": "supports", "related_hypotheses": ["h1"]}],
  "hypotheses": [{"id": "h1", "title": "primary hypothesis", "score": 74, "summary": "short rationale", "reasoning_steps": ["step 1", "step 2"]}]
}
Valid type values: supports, contradiction, noise."""


def _build_context(req: Any, lifestyle_text: str, vitals_text: str, kb_text: str) -> str:
    patient = req.patient
    blocks = [
        f"PATIENT: {_clean(patient.name) or 'unknown'}, age {patient.age if patient.age is not None else 'unknown'}",
        f"VITALS: {vitals_text or 'not recorded'}",
        f"LIFESTYLE / APPLE WATCH: {lifestyle_text or 'not recorded'}",
        f"PAST VISITS:\n{_format_visits(req.past_visits) or '- none recorded'}",
        f"DOCTOR'S NOTE FOR TODAY: {_clean(req.symptoms) or 'empty'}",
    ]
    if kb_text:
        blocks.append(f"KNOWLEDGE BASE CANDIDATES (DDXPlus, 1,025,602 patients):\n{kb_text}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> Dict[str, Any]:
    providers = SETTINGS.providers()
    return {
        "status": "ok",
        "schema_version": "2.0.0",
        "train_cases": len(MODEL.train_rows) if MODEL else 0,
        "val_cases": len(MODEL.val_rows) if MODEL else 0,
        "reference_records": len(MODEL.ref_rows) if MODEL else 0,
        "drugs_indexed": len(MODEL.drugs) if MODEL else 0,
        "model_error": MODEL_ERROR,
        "knowledge_base": {
            "available": KB.available,
            "conditions": len(KB.conditions),
            "patients": KB.n_patients,
        },
        "llm": {
            "offline": SETTINGS.offline,
            "providers": [provider["name"] for provider in providers],
            "model": providers[0]["model"] if providers else None,
            "max_tokens": SETTINGS.max_tokens,
        },
    }


@app.get("/demo-cases")
def demo_cases() -> List[Dict[str, Any]]:
    if DEMO_CASES_PATH.exists():
        try:
            data = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except json.JSONDecodeError:
            pass

    cases: List[Dict[str, Any]] = []
    for idx, row in enumerate(load_jsonl(SAMPLE_PATH)[:5], start=1):
        inp = row.get("input") or {}
        obvious, root_txt, advice = extract_v1_targets(row)
        cases.append(
            {
                "Id-pacienta": f"PAC-00{idx}",
                "Meno-Priezvisko": f"Demo Pacient #{idx}",
                "Symptomy": ", ".join(inp.get("symptoms") or []) or flatten_v1_input(inp),
                "Zivot pacienta za posledny tyzden": ", ".join(
                    (inp.get("lifestyle") or []) + (inp.get("environmental_factors") or [])
                )
                or "Bez mimoriadnych faktorov",
                "Chronicke ochorenie, ak existuje": ", ".join(inp.get("medical_history") or []) or "Žiadne",
                "expected_diagnoza": obvious,
                "expected_root_cause": root_txt,
                "expected_advice": advice,
            }
        )
    return cases


@app.post("/consult")
def consult(req: ConsultRequest) -> Dict[str, Any]:
    pid = _clean(req.id_pacienta) or f"PAC-{uuid.uuid4().hex[:4].upper()}"
    name = _clean(req.meno_priezvisko) or "Neznámy pacient"
    symptoms = _clean(req.symptomy)
    lifestyle = _clean(req.zivot_tyzden)
    chronic = _clean(req.chronicke_ochorenie)

    record: Dict[str, Any] = {
        "Id-pacienta": pid,
        "Meno-Priezvisko": name,
        "Symptomy": symptoms,
        "Zivot pacienta za posledny tyzden": lifestyle,
        "Pricina problemu pacienta": _clean(req.pricina_pacienta) or symptoms,
        "Diagnoza": clean_display_text(req.diagnoza),
        "Hlavna pricina problemu identifikovaneho AI": clean_display_text(req.hlavna_pricina_ai),
        "Ponuka liekov": clean_display_text(req.ponuka_liekov),
        "Chronicke ochorenie, ak existuje": chronic,
    }

    if not symptoms:
        return {
            "krok": 0,
            "hotovo": False,
            "otazka_doktora": "Počúvam. Aké príznaky priviedli pacienta do ambulancie?",
            "pacient": record,
        }

    pred = _local_predict(symptoms, lifestyle, chronic)
    if not record["Diagnoza"]:
        record["Diagnoza"] = pred["Diagnoza"]

    if not lifestyle:
        return {
            "krok": 1,
            "hotovo": False,
            "otazka_doktora": (
                f"Prvá myšlienka každého lekára by bola: {record['Diagnoza']}. "
                "Pozrime sa však hlbšie — čo robil pacient posledný týždeň (spánok, alkohol, kofeín, prostredie, záťaž)?"
            ),
            "pacient": record,
        }

    record["Hlavna pricina problemu identifikovaneho AI"] = pred[
        "Hlavna pricina problemu identifikovaneho AI"
    ]

    if not chronic:
        return {
            "krok": 2,
            "hotovo": False,
            "otazka_doktora": (
                f"Toto nie je náhoda. Skutočný spúšťač je: {record['Hlavna pricina problemu identifikovaneho AI']}. "
                "Má pacient nejaké chronické ochorenie alebo pravidelne užíva lieky? (Ak nie, zadajte 'Žiadne')"
            ),
            "pacient": record,
        }

    record["Ponuka liekov"] = pred["Ponuka liekov"]
    return {
        "krok": 3,
        "hotovo": True,
        "otazka_doktora": (
            f"Uzavrime to. Keby sme ostali pri prvej diagnóze ({record['Diagnoza']}), liečili by sme nesprávny cieľ.\n\n"
            f"Skrytá príčina: {record['Hlavna pricina problemu identifikovaneho AI']}\n\n"
            f"Postup a medikácia: {record['Ponuka liekov']}"
        ),
        "pacient": record,
    }


@app.post("/api/questions")
def api_questions(req: QuestionsRequest) -> Dict[str, Any]:
    """Generate 3-5 clarifying yes/no questions for the current visit."""
    symptoms = _clean(req.symptoms)
    lifestyle_text = _format_lifestyle(req.patient.lifestyle)
    vitals_text = _format_vitals(req.patient.vitals)
    kb_text, _ = _kb_context(symptoms, req.past_visits, lifestyle_text)

    if not symptoms:
        return {
            "questions": _fallback_questions(req.patient, req.past_visits, ""),
            "source": "local",
            "note": "empty symptom text",
        }

    user_prompt = "\n\n".join(
        [_build_context(req, lifestyle_text, vitals_text, kb_text), "Produce the clarifying questions JSON now."]
    )
    text, note = call_llm(QUESTION_SYSTEM_PROMPT, user_prompt)
    payload = extract_json(text or "")

    questions: List[Dict[str, str]] = []
    if payload:
        raw_items = payload.get("questions")
        if isinstance(raw_items, dict):
            raw_items = [raw_items]
        if isinstance(raw_items, list):
            for item in raw_items:
                if isinstance(item, str):
                    value = item
                elif isinstance(item, dict):
                    value = str(item.get("text") or item.get("question") or "")
                else:
                    continue
                value = clean_display_text(value).rstrip("?").strip() + "?"
                if len(value) < 12:
                    continue
                questions.append({"id": f"q{len(questions) + 1}", "text": value})

    unique: List[Dict[str, str]] = []
    seen: Set[str] = set()
    for item in questions:
        key = item["text"].lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    questions = unique[:5]

    source = "llm"
    if len(questions) < 3:
        questions = _fallback_questions(req.patient, req.past_visits, symptoms)
        source = "local"
        note = note or "LLM returned fewer than 3 usable questions"

    for index, item in enumerate(questions):
        item["id"] = f"q{index + 1}"
    return {"questions": questions, "source": source, "note": note}


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    """Full Dr.House analysis: trap, contradiction, evidence and ranked hypotheses."""
    symptoms = _clean(req.symptoms)
    lifestyle_text = _format_lifestyle(req.patient.lifestyle)
    vitals_text = _format_vitals(req.patient.vitals)
    kb_text, kb_matches = _kb_context(symptoms, req.past_visits, lifestyle_text)

    fallback = _fallback_analysis(req, kb_matches)
    if not symptoms:
        result = _normalize_analysis({}, fallback)
        result.update({"source": "local", "note": "empty symptom text"})
        return result

    user_prompt = "\n\n".join(
        [
            _build_context(req, lifestyle_text, vitals_text, kb_text),
            f"DOCTOR'S ANSWERS TO THE CLARIFYING QUESTIONS:\n{_format_answers(req.answers) or '- none'}",
            "LOCAL MODEL READING: obvious = "
            f"{fallback['obvious_trap']['title']}; root cause = {fallback['hypotheses'][0]['title']}",
            "Return the analysis JSON now.",
        ]
    )
    text, note = call_llm(ANALYZE_SYSTEM_PROMPT, user_prompt)
    payload = extract_json(text or "")

    if not payload:
        result = _normalize_analysis({}, fallback)
        result.update({"source": "local", "note": note or "LLM returned an unusable answer"})
        return result

    result = _normalize_analysis(payload, fallback)
    result.update({"source": "llm", "note": note})
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
