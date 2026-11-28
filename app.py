#!/usr/bin/env python3
"""Postupný klinický workflow (step-by-step) pre Dr. House."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.train import DrHouseConversationEngine

ROOT = Path(__file__).resolve().parent
DEMO_EVALUATED = ROOT / "data" / "demo_cases_evaluated.json"
DEMO_RAW = ROOT / "data" / "demo_cases.json"

app = FastAPI(title="Dr. House Step-by-Step Clinical Workflow API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DrHouseConversationEngine()


class PatientRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id_pacienta: str = Field(default="PAC-001", alias="Id-pacienta")
    meno_priezvisko: str = Field(default="", alias="Meno-Priezvisko")
    symptomy: str = Field(default="", alias="Symptomy")
    zivot_tyzden: str = Field(default="", alias="Zivot pacienta za posledny tyzden")
    pricina_pacienta: str = Field(default="", alias="Pricina problemu pacienta")
    ai_pricina: str = Field(default="", alias="Hlavna pricina problemu identifikovaneho AI")
    diagnoza: str = Field(default="", alias="Diagnoza")
    ponuka_liekov: str = Field(default="", alias="Ponuka liekov")
    chronicke_ochorenie: str = Field(default="", alias="Chronicke ochorenie, ak existuje")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/demo-cases")
def get_demo_cases() -> list[dict[str, Any]]:
    path = DEMO_EVALUATED if DEMO_EVALUATED.exists() else DEMO_RAW
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


@app.post("/consult")
def consult(patient: PatientRecord) -> dict[str, Any]:
    record = patient.model_dump(by_alias=True)

    # KROK 0: Chýbajú symptómy
    if not record["Symptomy"].strip():
        return {
            "krok": 0,
            "hotovo": False,
            "doplneny_stlpec_ai": None,
            "chybajuci_stlpec": "Symptomy",
            "ai_otazka": "Aké symptómy pacient udáva?",
            "pacient": record,
        }

    # Vypočítame odhad na pozadí, ale uvoľňujeme ho postupne po 1 stĺpci
    full_eval = engine.evaluate_record(record, allow_chronic_inference=False)

    # KROK 1: Lekár zadal iba Symptomy -> AI určí prvotnú 'Diagnoza' a pýta sa na život za posledný týždeň
    if not record["Zivot pacienta za posledny tyzden"].strip():
        record["Diagnoza"] = full_eval["Diagnoza"]
        return {
            "krok": 1,
            "hotovo": False,
            "doplneny_stlpec_ai": "Diagnoza",
            "chybajuci_stlpec": "Zivot pacienta za posledny tyzden",
            "ai_otazka": "Čo robil pacient posledný týždeň (spánok, alkohol, kofeín, prostredie, záťaž)?",
            "pacient": record,
        }

    # KROK 2: Lekár doplnil posledný týždeň -> AI odhalí 'Hlavna pricina problemu identifikovaneho AI'
    # a pýta sa na chronické ochorenia / lieky pred návrhom liečby
    if not record["Chronicke ochorenie, ak existuje"].strip():
        record["Diagnoza"] = record["Diagnoza"] or full_eval["Diagnoza"]
        record["Hlavna pricina problemu identifikovaneho AI"] = full_eval[
            "Hlavna pricina problemu identifikovaneho AI"
        ]
        return {
            "krok": 2,
            "hotovo": False,
            "doplneny_stlpec_ai": "Hlavna pricina problemu identifikovaneho AI",
            "chybajuci_stlpec": "Chronicke ochorenie, ak existuje",
            "ai_otazka": "Má pacient nejaké chronické ochorenie alebo pravidelne užíva lieky? (Ak nie, zadajte 'Žiadne')",
            "pacient": record,
        }

    # KROK 3: Lekár doplnil chronické ochorenia -> AI doplní finálnu 'Ponuka liekov' a uzavrie prípad
    record["Diagnoza"] = record["Diagnoza"] or full_eval["Diagnoza"]
    record["Hlavna pricina problemu identifikovaneho AI"] = full_eval[
        "Hlavna pricina problemu identifikovaneho AI"
    ]
    record["Ponuka liekov"] = full_eval["Ponuka liekov"]

    return {
        "krok": 3,
        "hotovo": True,
        "doplneny_stlpec_ai": "Ponuka liekov",
        "chybajuci_stlpec": None,
        "ai_otazka": None,
        "pacient": record,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)