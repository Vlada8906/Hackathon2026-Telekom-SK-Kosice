"""FastAPI backend for Dr. House Clinical Co-Pilot (Schema v1.0.0)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.train import DrHouseModel, clean_display_text, extract_v1_targets, flatten_v1_input, load_jsonl

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DEMO_CASES_PATH = DATA_DIR / "demo_cases.json"
SAMPLE_PATH = DATA_DIR / "dr_house_sample.jsonl"

app = FastAPI(title="Dr. House Clinical Co-Pilot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = DrHouseModel()


class ConsultRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    id_pacienta: str | None = Field(default=None, alias="Id-pacienta")
    meno_priezvisko: str | None = Field(default=None, alias="Meno-Priezvisko")
    symptomy: str | None = Field(default=None, alias="Symptomy")
    zivot_tyzden: str | None = Field(default=None, alias="Zivot pacienta za posledny tyzden")
    pricina_pacienta: str | None = Field(default=None, alias="Pricina problemu pacienta")
    diagnoza: str | None = Field(default=None, alias="Diagnoza")
    hlavna_pricina_ai: str | None = Field(default=None, alias="Hlavna pricina problemu identifikovaneho AI")
    ponuka_liekov: str | None = Field(default=None, alias="Ponuka liekov")
    chronicke_ochorenie: str | None = Field(default=None, alias="Chronicke ochorenie, ak existuje")


def _clean(val: str | None) -> str:
    return (val or "").strip()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "schema_version": "1.0.0",
        "train_cases": len(MODEL.train_rows),
        "val_cases": len(MODEL.val_rows),
        "reference_records": len(MODEL.ref_rows),
        "drugs_indexed": len(MODEL.drugs),
    }


@app.get("/demo-cases")
def demo_cases() -> list[dict[str, Any]]:
    if DEMO_CASES_PATH.exists():
        try:
            data = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except json.JSONDecodeError:
            pass

    # Fallback: build demo cases directly from Danylo's synthetic sample rows
    cases: list[dict[str, Any]] = []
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
def consult(req: ConsultRequest) -> dict[str, Any]:
    pid = _clean(req.id_pacienta) or f"PAC-{uuid.uuid4().hex[:4].upper()}"
    name = _clean(req.meno_priezvisko) or "Neznámy pacient"
    symptoms = _clean(req.symptomy)
    lifestyle = _clean(req.zivot_tyzden)
    chronic = _clean(req.chronicke_ochorenie)

    record: dict[str, Any] = {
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

    pred = MODEL.predict(symptoms=symptoms, lifestyle=lifestyle, chronic=chronic)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)