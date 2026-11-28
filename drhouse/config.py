"""Central configuration: paths, model settings, language policy.

Data on disk is English. Judge-facing output is Slovak by default; the
training-pair builder stays in English so SFT targets match the corpora.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "out"

DDXPLUS_DIR = DATA_DIR / "ddxplus"
MEDCASE_DIR = DATA_DIR / "medcasereasoning"
NOTES_DIR = DATA_DIR / "augmented-clinical-notes"
MEDS_FILE = DATA_DIR / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"
MEDTEXT_FILE = DATA_DIR / "MedText" / "medtext_2.csv"
ARENA_DIR = DATA_DIR / "diagnosisarena"

load_dotenv(REPO_ROOT / ".env")

#: Perun is the primary provider; Groq is the fallback.
DEFAULT_PERUN_BASE_URL = "https://api.telit-hackathon2026.com/v1"
DEFAULT_PERUN_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"

#: Per-provider request timeout, in seconds.
PROVIDER_TIMEOUT = 60.0

_PLACEHOLDERS = {"your-key-here", "changeme", "sk-xxx", "<your-key>", ""}


def _secret(name: str) -> str | None:
    """Read a key from the environment, rejecting blanks and placeholders."""
    value = (os.getenv(name) or "").strip()
    if value.lower() in _PLACEHOLDERS:
        return None
    return value or None


# ---------------------------------------------------------------------------
# Perun (primary)
# ---------------------------------------------------------------------------

def perun_key() -> str | None:
    return _secret("PERUN_API_KEY")


def perun_base_url() -> str:
    return (os.getenv("PERUN_BASE_URL") or DEFAULT_PERUN_BASE_URL).strip().rstrip("/")


def perun_model() -> str:
    return (os.getenv("PERUN_MODEL") or DEFAULT_PERUN_MODEL).strip()


# ---------------------------------------------------------------------------
# Groq (fallback)
# ---------------------------------------------------------------------------

def base_url() -> str:
    """Base URL of the OpenAI-compatible fallback API, without trailing slash."""
    return (os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")


def model() -> str:
    """Fallback chat model name as the provider spells it."""
    return (os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()


def api_key() -> str | None:
    """Return the fallback key, or None when unset or a placeholder."""
    return _secret("LLM_API_KEY")


MAX_TOKENS = int(os.getenv("DRHOUSE_MAX_TOKENS", "2000"))


def provider() -> str:
    """The provider that will be tried first: `perun`, `groq` or `offline`."""
    if offline():
        return "offline"
    return "perun" if perun_key() else "groq"


def offline() -> bool:
    """True when the deterministic engine should be used."""
    if os.getenv("DRHOUSE_OFFLINE", "0") == "1":
        return True
    return perun_key() is None and api_key() is None


def ensure_out_dir() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR
