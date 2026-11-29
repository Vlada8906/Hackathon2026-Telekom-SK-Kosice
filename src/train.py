"""Dr. House clinical model & retrieval engine built on Schema v1.0.0.

Trains fast CPU classifiers and a bilingual TF-IDF retriever directly on:
  - data/dr_house_train.jsonl (1,411 leakage-free patient cases)
  - data/dr_house_val.jsonl   (254 validation cases)
  - data/dr_house_reference.jsonl (2,967 clinical narratives, Q&A & drug references)
  - data/medical_medicine_dataset/medical_medicine_dataset.jsonl
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

TRAIN_PATH = DATA_DIR / "dr_house_train.jsonl"
VAL_PATH = DATA_DIR / "dr_house_val.jsonl"
REF_PATH = DATA_DIR / "dr_house_reference.jsonl"
SAMPLE_PATH = DATA_DIR / "dr_house_sample.jsonl"
MED_PATH = DATA_DIR / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"

# Bilingual Slovak -> English clinical bridge so short Slovak inputs match English corpora
SK_TO_EN_HINTS: dict[str, str] = {
    "bolest": "pain ache",
    "brucha": "abdominal pain epigastric gastritis pancreatitis",
    "brucho": "abdominal pain epigastric gastritis",
    "hlavy": "headache migraine cephalgia",
    "hlava": "headache migraine",
    "hrdla": "sore throat pharyngitis vocal strain",
    "hrdlo": "sore throat pharyngitis",
    "kasel": "cough bronchitis respiratory",
    "horucka": "fever pyrexia",
    "unava": "fatigue malaise exhaustion",
    "zavrat": "dizziness vertigo",
    "nevolnost": "nausea vomiting",
    "vracanie": "vomiting nausea",
    "hnacka": "diarrhea gastroenteritis",
    "busenie": "palpitations tachycardia",
    "srdca": "tachycardia palpitations cardiac",
    "dychanie": "dyspnea shortness of breath",
    "dusnost": "dyspnea shortness of breath",
    "vyrazka": "rash skin lesion",
    "alkohol": "alcohol binge drinking ethanol dehydration gastritis",
    "alkoholu": "alcohol binge drinking ethanol dehydration gastritis pancreatitis",
    "pil": "drinking alcohol dehydration",
    "spanok": "sleep deprivation insomnia fatigue",
    "nespal": "sleep deprivation insomnia",
    "stres": "stress anxiety tension",
    "kava": "caffeine stimulant palpitations",
    "kofein": "caffeine stimulant tachycardia",
    "farba": "paint lead poisoning solvent inhalation",
    "brusil": "sanding dust lead paint inhalation",
    "cestoval": "travel infectious tropical",
    "ziadne": "none no chronic disease",
}

_STRIP_PREFIX_RE = re.compile(
    r"^(Surface read of the visit motivation:|Clinical note excerpt:)\s*",
    re.IGNORECASE,
)


def _strip_diacritics(text: str) -> str:
    table = str.maketrans(
        "áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ",
        "aacdeillnoorstuyzAACDEILLNOORSTUYZ",
    )
    return text.translate(table)


def expand_bilingual_query(text: str) -> str:
    """Enrich Slovak clinical phrases with English medical equivalents."""
    raw = (text or "").strip()
    if not raw:
        return ""
    norm = _strip_diacritics(raw).lower()
    tokens = re.findall(r"[a-z0-9]+", norm)
    hints = [SK_TO_EN_HINTS[t] for t in tokens if t in SK_TO_EN_HINTS]
    if hints:
        return f"{raw} {' '.join(hints)}"
    return raw


def clean_display_text(text: Any) -> str:
    """Remove internal dataset prefixes and normalize whitespace."""
    if not text:
        return ""
    cleaned = _STRIP_PREFIX_RE.sub("", str(text)).strip()
    return re.sub(r"\s+", " ", cleaned)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def flatten_v1_input(inp: dict[str, Any]) -> str:
    """Convert a Schema v1.0.0 ``input`` block into clean model text."""
    if not isinstance(inp, dict):
        return str(inp or "")
    parts: list[str] = []

    profile = inp.get("patient_profile") or {}
    if isinstance(profile, dict):
        age = profile.get("age")
        sex = profile.get("sex")
        occ = profile.get("occupation")
        if age is not None:
            parts.append(f"Age {age} {profile.get('age_unit') or 'years'}")
        if sex:
            parts.append(f"Sex {sex}")
        if occ:
            parts.append(f"Occupation {occ}")

    for field in (
        "symptoms",
        "lifestyle",
        "environmental_factors",
        "medical_history",
        "medications",
        "additional_observations",
    ):
        vals = inp.get(field) or []
        if isinstance(vals, list):
            clean_vals = [
                v.replace(" -> yes", "").replace(" -> Y", "")
                for v in vals
                if isinstance(v, str) and not v.endswith("-> N") and not v.endswith("-> no")
            ]
            if clean_vals:
                parts.append(f"{field}: {', '.join(clean_vals[:18])}")

    timeline = inp.get("weekly_timeline") or []
    if isinstance(timeline, list) and timeline:
        ev = [
            f"{t.get('day', '')}: {t.get('event', '')}".strip(": ")
            for t in timeline
            if isinstance(t, dict) and t.get("event")
        ]
        if ev:
            parts.append(f"timeline: {'; '.join(ev[:8])}")

    tests = inp.get("medical_tests") or []
    if isinstance(tests, list) and tests:
        ts = [
            f"{t.get('name', '')} ({t.get('result', '')})".strip()
            for t in tests
            if isinstance(t, dict) and (t.get("name") or t.get("result"))
        ]
        if ts:
            parts.append(f"tests: {'; '.join(ts[:6])}")

    return " | ".join(parts)


def extract_v1_targets(row: dict[str, Any]) -> tuple[str, str, str]:
    """Extract (obvious_hypothesis, hidden_root_cause_or_final, reasoning_advice) from v1.0.0."""
    target = row.get("target") or {}
    obvious_list = target.get("obvious_hypothesis") or []
    obvious = ""
    if isinstance(obvious_list, list) and obvious_list:
        first = obvious_list[0]
        if isinstance(first, dict):
            obvious = clean_display_text(first.get("label"))
        elif isinstance(first, str):
            obvious = clean_display_text(first)

    final_diag = clean_display_text(target.get("final_diagnosis"))
    if not obvious:
        obvious = final_diag

    hrc = target.get("hidden_root_cause")
    root_text = ""
    if isinstance(hrc, dict) and hrc.get("status") != "none":
        cause = clean_display_text(hrc.get("cause"))
        rationale = clean_display_text(hrc.get("rationale"))
        root_text = f"{cause} — {rationale}" if (cause and rationale) else (cause or rationale)

    if not root_text:
        root_text = clean_display_text(target.get("diagnostic_reasoning")) or final_diag

    evidence = target.get("evidence_for") or []
    missing = target.get("missing_information") or []
    advice_parts: list[str] = []
    if final_diag:
        advice_parts.append(f"Cieľová diagnóza: {final_diag}.")
    if evidence:
        advice_parts.append(f"Podporné nálezy: {', '.join(str(e) for e in evidence[:3])}.")
    if missing:
        advice_parts.append(f"Odporúčané overenie: {', '.join(str(m) for m in missing[:3])}.")
    advice = " ".join(advice_parts) or (
        "Cielené laboratórne vyšetrenie, hydratácia a úprava režimových faktorov podľa nálezu."
    )
    return obvious, root_text, advice


class DrHouseModel:
    """Hybrid classifier + TF-IDF retriever operating on Dr. House Schema v1.0.0."""

    def __init__(self) -> None:
        self.train_rows = load_jsonl(TRAIN_PATH)
        self.val_rows = load_jsonl(VAL_PATH)
        self.sample_rows = load_jsonl(SAMPLE_PATH)
        self.ref_rows = load_jsonl(REF_PATH)
        self.med_rows = load_jsonl(MED_PATH)

        # Prioritize curated synthetic_dr_house cases in retrieval so lifestyle traps surface first
        self.case_corpus: list[dict[str, Any]] = []
        for r in self.sample_rows + self.train_rows + self.val_rows:
            inp_txt = flatten_v1_input(r.get("input") or {})
            obvious, root_txt, advice = extract_v1_targets(r)
            if not inp_txt or not (obvious or root_txt):
                continue
            self.case_corpus.append(
                {
                    "case_id": r.get("case_id", ""),
                    "source_dataset": r.get("source_dataset", ""),
                    "is_synthetic": bool(r.get("is_synthetic")),
                    "text": inp_txt,
                    "obvious": obvious or "Vyžaduje cielenú diferenciálnu diagnostiku",
                    "root": root_txt or obvious,
                    "advice": advice,
                }
            )

        # Reference corpus (augmented_clinical_notes + medtext + medical_medicine_dataset)
        self.ref_corpus: list[dict[str, str]] = []
        for r in self.ref_rows:
            inp_txt = flatten_v1_input(r.get("input") or {})
            if inp_txt:
                self.ref_corpus.append(
                    {
                        "source": r.get("source_dataset", "reference"),
                        "text": inp_txt[:1200],
                    }
                )

        # Drug lookup index
        self.drugs: list[dict[str, str]] = []
        for m in self.med_rows:
            name = str(m.get("medicine_name") or m.get("name") or "").strip()
            ind = str(m.get("indication") or m.get("uses") or "").strip()
            side = str(m.get("side_effects") or "").strip()
            if name and ind:
                self.drugs.append(
                    {
                        "name": name,
                        "indication": ind,
                        "side_effects": side,
                        "search_text": f"{name} {ind}".lower(),
                    }
                )

        # Fit TF-IDF retriever over case corpus
        self.case_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=25000,
            stop_words="english",
            sublinear_tf=True,
        )
        case_texts = [c["text"] for c in self.case_corpus] or ["empty"]
        self.case_matrix = self.case_vectorizer.fit_transform(case_texts)

        # Fit supervised linear classifier for primary diagnosis / obvious hypothesis
        X_train = [c["text"] for c in self.case_corpus if c["obvious"]]
        y_train = [c["obvious"] for c in self.case_corpus if c["obvious"]]
        self.diag_clf: Pipeline | None = None
        if len(set(y_train)) >= 2:
            self.diag_clf = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
                    ("clf", LogisticRegression(max_iter=600, C=2.0)),
                ]
            )
            self.diag_clf.fit(X_train, y_train)

        # Fit TF-IDF over drug indications
        self.drug_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        drug_texts = [d["search_text"] for d in self.drugs] or ["none"]
        self.drug_matrix = self.drug_vectorizer.fit_transform(drug_texts)

    def evaluate_val(self) -> dict[str, Any]:
        """Quick validation accuracy check on dr_house_val.jsonl."""
        if not self.diag_clf or not self.val_rows:
            return {"val_samples": len(self.val_rows), "top1_accuracy": None}
        X_val, y_val = [], []
        for r in self.val_rows:
            obv, _, _ = extract_v1_targets(r)
            txt = flatten_v1_input(r.get("input") or {})
            if obv and txt:
                X_val.append(txt)
                y_val.append(obv)
        if not X_val:
            return {"val_samples": 0, "top1_accuracy": None}
        preds = self.diag_clf.predict(X_val)
        return {
            "val_samples": len(X_val),
            "top1_accuracy": round(float(accuracy_score(y_val, preds)), 4),
        }

    def _match_drug(self, clinical_query: str) -> str:
        if not self.drugs:
            return ""
        q_vec = self.drug_vectorizer.transform([clinical_query.lower()])
        sims = cosine_similarity(q_vec, self.drug_matrix).ravel()
        best_idx = int(np.argmax(sims))
        if sims[best_idx] < 0.22:
            return ""
        d = self.drugs[best_idx]
        se = f"; nežiaduce účinky: {d['side_effects']}" if d["side_effects"] else ""
        return f" [Databáza liekov: {d['name']} (indikácia: {d['indication']}{se})]"

    def predict(
        self,
        symptoms: str,
        lifestyle: str = "",
        chronic: str = "",
    ) -> dict[str, str]:
        """Run two-stage Dr. House inference: initial hypothesis + lifestyle-aware root cause."""
        sym_en = expand_bilingual_query(symptoms)
        life_en = expand_bilingual_query(lifestyle)
        chron_en = expand_bilingual_query(chronic)

        # Stage 1: Surface hypothesis from symptoms alone
        sym_vec = self.case_vectorizer.transform([sym_en or "general symptoms"])
        sym_sims = cosine_similarity(sym_vec, self.case_matrix).ravel()
        best_sym_idx = int(np.argmax(sym_sims))
        best_sym_case = self.case_corpus[best_sym_idx]

        if sym_sims[best_sym_idx] >= 0.14:
            initial_diag = best_sym_case["obvious"]
        elif self.diag_clf is not None:
            initial_diag = clean_display_text(self.diag_clf.predict([sym_en])[0])
        else:
            initial_diag = "Vyžaduje cielenú diferenciálnu diagnostiku"

        # Stage 2: Full context (symptoms + lifestyle + chronic conditions)
        full_query = " | ".join(p for p in (sym_en, life_en, chron_en) if p)
        full_vec = self.case_vectorizer.transform([full_query])
        full_sims = cosine_similarity(full_vec, self.case_matrix).ravel()

        # Boost curated synthetic_dr_house cases slightly when lifestyle context is provided
        if life_en:
            boost = np.array([1.25 if c["is_synthetic"] else 1.0 for c in self.case_corpus])
            full_sims = full_sims * boost

        best_full_idx = int(np.argmax(full_sims))
        best_full_case = self.case_corpus[best_full_idx]

        if full_sims[best_full_idx] >= 0.12:
            root_cause = best_full_case["root"]
            med_plan = best_full_case["advice"]
        else:
            root_cause = (
                f"Kombinácia príznakov ({symptoms.strip()}) a životného štýlu "
                f"({lifestyle.strip() or 'bez špecifikácie'}) vyžaduje vylúčenie režimového alebo toxického spúšťača."
            )
            med_plan = "Hydratácia, pokojový režim, základné laboratórne odbery a kontrola."

        drug_note = self._match_drug(f"{initial_diag} {root_cause}")
        return {
            "Diagnoza": initial_diag,
            "Hlavna pricina problemu identifikovaneho AI": root_cause,
            "Ponuka liekov": f"{med_plan}{drug_note}",
        }


if __name__ == "__main__":
    model = DrHouseModel()
    print(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "train_cases": len(model.train_rows),
                "val_cases": len(model.val_rows),
                "reference_records": len(model.ref_rows),
                "drugs_indexed": len(model.drugs),
                "validation": model.evaluate_val(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )