#!/usr/bin/env python3
"""Dual ML classifiers, bilingual RAG retriever, and interactive doctor conversation engine."""

from __future__ import annotations

import ast
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "dr_house_train.jsonl"
VAL_FILE = ROOT / "data" / "dr_house_val.jsonl"
MEDICINE_FILE = ROOT / "data" / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"

# Fallback strings the dataset builder emits when a source record has no real label.
# They must never reach the user as a diagnosis.
PLACEHOLDER_DIAGNOSIS = "Requires differential evaluation"
PLACEHOLDER_ROOT_CAUSE = "See clinical reasoning"

SK_TO_EN_HINTS: dict[str, str] = {
    "alkohol": "alcohol drinks bar",
    "drinkov": "alcohol drinks",
    "spala": "sleep hours deprivation",
    "spánku": "sleep hours deprivation",
    "spánok": "sleep hours deprivation",
    "vodu": "water hydration dehydration",
    "dehydrat": "dehydration water",
    "hrdla": "sore throat pharyngitis",
    "kašeľ": "dry cough",
    "saun": "sauna heat sweat",
    "diét": "low-carb diet",
    "tlak": "hypertension blood pressure",
    "závrat": "dizziness standing orthostatic",
    "slabosť": "muscle weakness",
    "zmäten": "confusion",
    "energetick": "energy drinks caffeine",
    "kofeín": "caffeine",
    "pseudoefedrín": "pseudoephedrine decongestant",
    "nádchu": "cold tablets decongestant",
    "búšenie": "palpitations tachycardia",
    "tachykard": "tachycardia heart rate",
    "tras": "tremor",
    "nespavosť": "insomnia",
    "lisinopril": "lisinopril ace inhibitor",
    "hydrochlorotiazid": "hydrochlorothiazide thiazide diuretic",
    "antibiot": "antibiotic courses",
    "nočný": "night-time lying flat",
    "ľahu": "lying flat",
    "brúsil": "sanding stripping paint",
    "farb": "lead-based paint renovation",
    "rekonštrukc": "renovation apartment",
    "respirátor": "respirator unventilated",
    "pleseň": "mould damp bedroom",
    "vlhk": "damp condensation",
    "kotol": "furnace flue carbon monoxide",
    "kúren": "heating furnace",
    "warfarín": "warfarin inr bleeding",
    "ibuprofén": "ibuprofen nsaid",
    "krvác": "bleeding gums bruise",
    "smoothie": "green smoothies vitamin k",
    "brucha": "abdominal pain gastrointestinal stomach",
    "brucho": "abdominal pain gastrointestinal stomach",
    "brušn": "abdominal gastrointestinal",
}


def expand_slovak_query(text: str) -> str:
    lower = text.lower()
    en_tokens = [en for sk, en in SK_TO_EN_HINTS.items() if sk in lower]
    return text + (" | " + " ".join(en_tokens) if en_tokens else "")


def load_jsonl(path: Path, exclude_eval_only: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if exclude_eval_only and row.get("split_policy") == "eval_only":
                continue
            rows.append(row)
    return rows


def format_case_text(row: dict[str, Any]) -> str:
    return (
        f"Presentation: {row.get('patient_presentation', '')} | "
        f"Weekly Context & Meds: {row.get('weekly_context_and_meds', '')} | "
        f"Obvious Hypothesis: {row.get('obvious_hypothesis', '')}"
    )


def _is_placeholder(value: str) -> bool:
    return value.strip().lower() in {
        PLACEHOLDER_DIAGNOSIS.lower(),
        PLACEHOLDER_ROOT_CAUSE.lower(),
        "blame the treated condition: attribute every new complaint to a flare of the primary disease",
        "unknown",
        "unspecified clinical syndrome",
    }


def _parse_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return []


def infer_chronic_condition(text: str) -> str:
    """Infer chronic disease & regular therapy from patient symptoms and weekly context."""
    low = text.lower()
    if "hydrochlorotiazid" in low or ("tlak" in low and "saun" in low):
        return "Arteriálna hypertenzia (liečená hydrochlorotiazidom a lisinoprilom)"
    if "lisinopril" in low or ("tlak" in low and "kašeľ" in low):
        return "Arteriálna hypertenzia (užíva ACE inhibítor / lisinopril)"
    if "warfarín" in low or "inr" in low:
        return "Fibrilácia predsiení / tromboembolické ochorenie (antikoagulácia warfarínom)"
    if "tlak" in low or "hypertenz" in low:
        return "Arteriálna hypertenzia"
    if "cukrovk" in low or "diabet" in low or "metformín" in low:
        return "Diabetes mellitus 2. typu"
    if "astm" in low or "inhalátor" in low:
        return "Bronchiálna astma"
    return "Žiadne"


class DrHouseRetriever:
    """In-memory bilingual TF-IDF retriever over dr_house_train.jsonl + medical_medicine_dataset.jsonl."""

    def __init__(self, train_path: Path = TRAIN_FILE, medicine_path: Path = MEDICINE_FILE) -> None:
        self.records = load_jsonl(train_path)
        corpus = [format_case_text(r) for r in self.records]
        self.vectorizer = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

        self.medicines = load_jsonl(medicine_path)
        if self.medicines:
            med_corpus = [
                f"{m.get('medicine_name', '')} | uses: {', '.join(_parse_list(m.get('uses')))} | "
                f"side_effects: {', '.join(_parse_list(m.get('side_effects')))}"
                for m in self.medicines
            ]
            self.med_vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
            self.med_matrix = self.med_vectorizer.fit_transform(med_corpus)
        else:
            self.med_vectorizer = None
            self.med_matrix = None

    def search(
        self,
        patient_presentation: str,
        weekly_context_and_meds: str = "",
        obvious_hypothesis: str = "",
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        raw_query = (
            f"Presentation: {patient_presentation} | "
            f"Weekly Context & Meds: {weekly_context_and_meds} | "
            f"Obvious Hypothesis: {obvious_hypothesis}"
        )
        query = expand_slovak_query(raw_query)
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()

        for idx, rec in enumerate(self.records):
            if rec.get("source") == "curated_dr_house":
                scores[idx] *= 1.35
            elif "mismatch" in str(rec.get("example_type", "")) or rec.get("example_type") == "medication_masking":
                scores[idx] *= 1.15

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            rec = dict(self.records[int(idx)])
            rec["similarity_score"] = round(float(scores[int(idx)]), 4)
            results.append(rec)
        return results

    def search_medication_advice(
        self,
        patient_presentation: str,
        weekly_context_and_meds: str = "",
        obvious_hypothesis: str = "",
    ) -> str:
        hits = self.search(patient_presentation, weekly_context_and_meds, obvious_hypothesis, top_k=1)
        primary_action = hits[0]["clinical_reasoning"] if hits and hits[0]["similarity_score"] >= 0.08 else ""

        med_note = ""
        if self.med_vectorizer is not None and self.med_matrix is not None:
            q = expand_slovak_query(f"{patient_presentation} {weekly_context_and_meds}")
            q_vec = self.med_vectorizer.transform([q])
            scores = cosine_similarity(q_vec, self.med_matrix).ravel()
            best_idx = int(np.argmax(scores))
            if scores[best_idx] >= 0.12:
                med = self.medicines[best_idx]
                name = med.get("medicine_name", "")
                uses = ", ".join(_parse_list(med.get("uses"))[:2])
                effects = ", ".join(_parse_list(med.get("side_effects"))[:3])
                med_note = f" [Databáza liekov: {name} (indikácia: {uses}; známe nežiaduce účinky: {effects})]"

        return (primary_action + med_note).strip()


def train_and_evaluate() -> tuple[Pipeline, Pipeline, Pipeline]:
    train_rows = load_jsonl(TRAIN_FILE)
    val_rows = load_jsonl(VAL_FILE, exclude_eval_only=True)

    X_train = [format_case_text(r) for r in train_rows]
    y_train_cause = [r.get("hidden_root_cause", "Unknown").strip() for r in train_rows]
    y_train_diag = [
        r.get("hidden_root_cause", "Unspecified clinical syndrome").strip()
        if _is_placeholder(r.get("obvious_hypothesis", ""))
        else r.get("obvious_hypothesis", "Unspecified clinical syndrome").strip()
        for r in train_rows
    ]
    y_train_meds = [r.get("clinical_reasoning", "See clinical reasoning").strip() for r in train_rows]

    X_val = [format_case_text(r) for r in val_rows]
    y_val_cause = [r.get("hidden_root_cause", "Unknown").strip() for r in val_rows]

    root_cause_clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    diagnosis_clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    medication_clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    print(f"Training Dr. House models (root cause + diagnosis + medication plan) on {len(X_train)} records...")
    root_cause_clf.fit(X_train, y_train_cause)
    diagnosis_clf.fit(X_train, y_train_diag)
    medication_clf.fit(X_train, y_train_meds)

    val_preds = root_cause_clf.predict(X_val)
    acc = accuracy_score(y_val_cause, val_preds)
    print(f"Validation Accuracy on {len(X_val)} non-MCQ cases: {acc:.4f}")

    return root_cause_clf, diagnosis_clf, medication_clf


class DrHouseConversationEngine:
    """Stateful multi-turn doctor consultation engine producing the exact patient record JSON."""

    def __init__(self) -> None:
        self.root_cause_clf, self.diagnosis_clf, self.medication_clf = train_and_evaluate()
        self.retriever = DrHouseRetriever()
        self.sessions: dict[str, dict[str, Any]] = {}

    def evaluate_record(self, record: dict[str, Any], allow_chronic_inference: bool = True) -> dict[str, Any]:
        """Populate AI columns on a patient record."""
        out = dict(record)
        symptoms = out.get("Symptomy", "")
        weekly = out.get("Zivot pacienta za posledny tyzden", "")
        existing_chronic = out.get("Chronicke ochorenie, ak existuje", "").strip()

        if existing_chronic:
            chronic = existing_chronic
        elif allow_chronic_inference:
            chronic = infer_chronic_condition(f"{symptoms} {weekly}")
        else:
            chronic = ""
        out["Chronicke ochorenie, ak existuje"] = chronic

        presentation = f"{symptoms} | Chronické ochorenia: {chronic or 'Neznáme'}"
        expanded = expand_slovak_query(f"Presentation: {presentation} | Weekly Context & Meds: {weekly}")

        hits = self.retriever.search(presentation, weekly, "", top_k=1)
        best_hit = hits[0] if hits else None

        if best_hit and best_hit["similarity_score"] >= 0.08:
            out["Hlavna pricina problemu identifikovaneho AI"] = best_hit["hidden_root_cause"]
            # A retrieved row with a placeholder hypothesis still carries the real
            # answer in hidden_root_cause - never surface the placeholder to the user.
            if _is_placeholder(best_hit.get("obvious_hypothesis", "")):
                out["Diagnoza"] = best_hit["hidden_root_cause"]
            else:
                out["Diagnoza"] = best_hit["obvious_hypothesis"]
        else:
            out["Hlavna pricina problemu identifikovaneho AI"] = self.root_cause_clf.predict([expanded])[0]
            out["Diagnoza"] = self.diagnosis_clf.predict([expanded])[0]

        med_advice = self.retriever.search_medication_advice(presentation, weekly, out["Diagnoza"])
        out["Ponuka liekov"] = med_advice if med_advice else self.medication_clf.predict([expanded])[0]
        return out

    def _pick_next_question(self, record: dict[str, Any], asked_fields: list[str]) -> tuple[str, str]:
        """Ask only about genuinely missing columns, then finish."""
        weekly = record.get("Zivot pacienta za posledny tyzden", "").strip()
        chronic = record.get("Chronicke ochorenie, ak existuje", "").strip()
        symptoms = record.get("Symptomy", "").strip()

        if not symptoms and "Symptomy" not in asked_fields:
            return ("Symptomy", "Aké hlavné príznaky pacient udáva a ako dlho trvajú?")
        if len(weekly) < 15 and "Zivot pacienta za posledny tyzden" not in asked_fields:
            return (
                "Zivot pacienta za posledny tyzden",
                "Čo robil pacient posledný týždeň (spánok, alkohol, kofeín, prostredie doma/v práci, fyzická záťaž)?",
            )
        if not chronic and "Chronicke ochorenie, ak existuje" not in asked_fields:
            return (
                "Chronicke ochorenie, ak existuje",
                "Má pacient nejaké chronické ochorenie alebo pravidelne užíva lieky? (Ak nie, napíšte 'Žiadne')",
            )
        return ("done", "")

    def start_conversation(self, initial_data: dict[str, Any]) -> dict[str, Any]:
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        record = {
            "Id-pacienta": initial_data.get("Id-pacienta") or f"PAC-{uuid.uuid4().hex[:3].upper()}",
            "Meno-Priezvisko": initial_data.get("Meno-Priezvisko") or "Neznámy pacient",
            "Symptomy": initial_data.get("Symptomy", ""),
            "Zivot pacienta za posledny tyzden": initial_data.get("Zivot pacienta za posledny tyzden", ""),
            "Pricina problemu pacienta": initial_data.get("Pricina problemu pacienta", ""),
            "Hlavna pricina problemu identifikovaneho AI": "",
            "Diagnoza": "",
            "Ponuka liekov": "",
            "Chronicke ochorenie, ak existuje": initial_data.get("Chronicke ochorenie, ak existuje", ""),
        }
        target_col, question = self._pick_next_question(record, asked_fields=[])
        is_done = target_col == "done"

        evaluated = self.evaluate_record(record, allow_chronic_inference=is_done)
        if not is_done:
            evaluated["Hlavna pricina problemu identifikovaneho AI"] = ""
            evaluated["Diagnoza"] = ""
            evaluated["Ponuka liekov"] = ""

        self.sessions[session_id] = {
            "record": evaluated,
            "asked_fields": [target_col] if not is_done else [],
            "pending_column": target_col,
            "history": [
                {"role": "doctor", "text": f"Symptómy: {record['Symptomy']} | Týždeň: {record['Zivot pacienta za posledny tyzden']}"},
                *([] if is_done else [{"role": "ai", "target_column": target_col, "text": question}]),
            ],
        }

        return {
            "session_id": session_id,
            "status": "completed" if is_done else "needs_more_info",
            "ai_question": None if is_done else question,
            "target_column": target_col,
            "patient_record": evaluated,
            "conversation": self.sessions[session_id]["history"],
        }

    def reply(self, session_id: str, doctor_answer: str) -> dict[str, Any]:
        session = self.sessions[session_id]
        record = dict(session["record"])
        pending_col = session["pending_column"]

        session["history"].append({"role": "doctor", "text": doctor_answer})

        if pending_col == "Chronicke ochorenie, ak existuje":
            record["Chronicke ochorenie, ak existuje"] = doctor_answer.strip()
        elif pending_col in ("Symptomy", "Zivot pacienta za posledny tyzden"):
            prev = record.get(pending_col, "").strip()
            record[pending_col] = f"{prev} | {doctor_answer.strip()}".strip(" |")

        next_col, next_q = self._pick_next_question(record, asked_fields=session["asked_fields"])
        is_done = next_col == "done"

        if not is_done:
            session["asked_fields"].append(next_col)
            session["pending_column"] = next_col
            session["history"].append({"role": "ai", "target_column": next_col, "text": next_q})
            evaluated = record
        else:
            session["pending_column"] = "done"
            evaluated = self.evaluate_record(record, allow_chronic_inference=True)
            session["history"].append(
                {
                    "role": "ai",
                    "target_column": "done",
                    "text": "Všetky údaje sú kompletné. Vygeneroval som finálny záznam pacienta.",
                }
            )

        session["record"] = evaluated

        return {
            "session_id": session_id,
            "status": "completed" if is_done else "needs_more_info",
            "ai_question": None if is_done else next_q,
            "target_column": next_col,
            "patient_record": evaluated,
            "conversation": session["history"],
        }


if __name__ == "__main__":
    engine = DrHouseConversationEngine()
    print("\n--- Ukážka konverzácie s lekárom (PAC-002 Lucia Horváthová) ---")
    turn1 = engine.start_conversation(
        {
            "Id-pacienta": "PAC-002",
            "Meno-Priezvisko": "Lucia Horváthová",
            "Symptomy": "Bolesť hrdla, suchý kašeľ, pulzujúca bolesť hlavy a celková slabosť od rána.",
            "Zivot pacienta za posledny tyzden": "Do 3:00 ráno vypila 7+ alkoholických drinkov v hlučnom bare, kričala cez hudbu, spala 3,5 hodiny a nepila takmer žiadnu vodu.",
            "Pricina problemu pacienta": "Ťažká dehydratácia, akútna spánková deprivácia, alkoholom vyvolaná bolesť hlavy a mechanické presilenie hlasiviek.",
        }
    )
    print(f"AI otázka [{turn1['target_column']}]: {turn1['ai_question']}")
    turn2 = engine.reply(turn1["session_id"], "Žiadne")
    print(f"Stav: {turn2['status']}")
    print(json.dumps(turn2["patient_record"], indent=2, ensure_ascii=False))