#!/usr/bin/env python3
"""Vyhodnotí data/demo_cases.json (generuje Diagnoza, AI pricinu, Ponuku liekov aj Chronicke ochorenie)
a demonštruje konverzáciu s lekárom."""

from __future__ import annotations

import json
from pathlib import Path
from train import DrHouseConversationEngine

ROOT = Path(__file__).resolve().parents[1]
DEMO_IN = ROOT / "data" / "demo_cases.json"
DEMO_OUT = ROOT / "data" / "demo_cases_evaluated.json"


def main() -> None:
    cases = json.loads(DEMO_IN.read_text(encoding="utf-8"))
    engine = DrHouseConversationEngine()

    evaluated_cases = []
    print("\n" + "=" * 90)
    print("BATCH EVALUÁCIA VŠETKÝCH DEMO PRÍPADOV (AI generuje Diagnózu, Príčinu, Lieky aj Chronické ochorenie)")
    print("=" * 90)

    for case in cases:
        res = engine.evaluate_record(case)
        evaluated_cases.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False))

    DEMO_OUT.write_text(json.dumps(evaluated_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nUložené do: {DEMO_OUT.relative_to(ROOT)}")

    print("\n" + "=" * 90)
    print("UKÁŽKA INTERAKTÍVNEJ KONVERZÁCIE LEKÁR <-> DR. HOUSE AI (PAC-003)")
    print("=" * 90)
    pac3 = dict(cases[2])
    turn1 = engine.start_conversation(pac3)
    print(f"[1. Kolo - Lekár posiela vstup] -> AI sa pýta ({turn1['target_column']}): {turn1['ai_question']}")

    turn2 = engine.reply(turn1["session_id"], "Arteriálna hypertenzia (liečená hydrochlorotiazidom a lisinoprilom)")
    print("[2. Kolo - Lekár odpovedá] -> AI aktualizovala celý JSON záznam pacienta:")
    print(json.dumps(turn2["patient_record"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()