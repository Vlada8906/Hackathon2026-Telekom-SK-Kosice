"""Dr.House dataset: 6 klinických datasetov + slovenský lifestyle kontext.

python3 src/build_dr_house_dataset.py
"""

from __future__ import annotations

import ast
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import lifestyle_synthesis as L

DATA = Path(__file__).resolve().parents[1] / "data"
FIELDS = ("id_pacienta meno_priezvisko symptomy zivot_posledny_tyzden skutocna_pricina "
          "ai_hlavna_pricina diagnoza navrh_liekov chronicke_ochorenia").split()
UNKNOWN = "Nešpecifikovaný klinický obraz"
Case = tuple[str, str, str, list[str]]  # diagnóza, symptómy, anamnéza, lieky navyše
LEXICON = {  # anglické podreťazce -> slovenské symptómy
    "cough": "kašeľ", "fever": "horúčka", "headache": "bolesť hlavy", "nausea": "nevoľnosť",
    "vomit": "vracanie", "diarrh": "hnačka", "dyspn": "dýchavica", "breath": "dýchavica", "rash": "vyrážka",
    "chest pain": "bolesť na hrudníku", "fatigue": "únava", "tired": "únava", "sore throat": "bolesť hrdla",
    "dizz": "závraty", "palpitation": "búšenie srdca", "runny": "nádcha", "nasal": "upchatý nos",
    "wheez": "piskoty", "sputum": "vykašliavanie hlienu", "chill": "zimnica", "sweat": "potenie",
    "hoarse": "chrapot", "abdominal": "bolesť brucha", "joint": "bolesť kĺbov", "back pain": "bolesť chrbta",
    "insomnia": "nespavosť", "swell": "opuch", "weight loss": "chudnutie", "itch": "svrbenie",
    "sneez": "kýchanie", "blurred": "rozmazané videnie", "syncope": "krátke bezvedomie", "tachycard": "rýchly pulz",
}
CHRONIC_HINTS = {  # kľúč z datasetu -> ochorenie z lifestyle_synthesis.CHRONIC
    "hypertension": "artériová hypertenzia", "diabet": "diabetes mellitus 2. typu",
    "asthma": "astma bronchiale", "hypothyroid": "hypotyreóza", "depress": "depresívna porucha",
    "reflux": "gastroezofageálny reflux", "renal": "chronická choroba obličiek", "cholesterol": "dyslipidémia",
    "thrombos": "stav po hlbokej venóznej trombóze", "hyperlipid": "dyslipidémia",
}
# vety, ktorými MedText/odôvodnenia pomenúvajú diagnózu
DX_PATTERNS = [re.compile(p, re.I) for p in (
    r"(?:possible|likely|probable) diagnosis (?:is|might be) ([^.;\n]{3,60})",
    r"diagnosis (?:is|of) ([^.;\n]{3,60})", r"consistent with ([^.;\n]{3,60})",
    r"indicative of ([^.;\n]{3,60})", r"suggest(?:s|ing)? (?:the possibility of )?([^.;\n]{3,60})")]
STOP = {"a", "v", "na", "s", "do", "po", "od", "za", "je", "sa", "so", "to", "aj", "z", "k",  # bez významu
        "the", "and", "or", "of", "with", "for", "bez", "pri", "ale", "bol", "bola", "má", "mal"}

def _stems(text: str) -> set[str]:  # prvé 4 znaky slova = jednoduchý kmeň
    return {w[:4] for w in re.findall(r"[a-zá-ž0-9]+", text.lower()) if len(w) > 2 and w not in STOP}

def _clean(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"", "none", "nan", "null"} else text

def _match(text: str, mapping: dict[str, str], limit: int) -> list[str]:
    return list(dict.fromkeys(v for k, v in mapping.items() if k in text.lower()))[:limit]

def _merge(*groups: Iterable[str]) -> list[str]:  # symptómy bez duplikátov
    return list(dict.fromkeys(s.strip()[:120] for group in groups for s in group if s.strip()))

def _rows(path: Path, limit: int) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for index, row in enumerate(csv.DictReader(fh)):
            if index >= limit:
                return
            yield row

def _jsonl(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for index, line in enumerate(fh):
            if index >= limit:
                return
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

def ddxplus(limit: int = 260) -> Iterator[Case]:
    evidences = json.loads((DATA / "ddxplus/release_evidences.json").read_text(encoding="utf-8"))
    questions = {k: v.get("question_en", "") for k, v in evidences.items()
                 if _clean(v.get("is_antecedent")).lower() not in {"true", "1"}}
    for row in _rows(DATA / "ddxplus/train.csv", limit):
        try:
            codes = ast.literal_eval(row.get("EVIDENCES") or "[]")
        except (ValueError, SyntaxError):
            codes = []
        text = " ".join(questions.get(str(code).split("@")[0], "") for code in codes)
        yield _clean(row.get("PATHOLOGY")) or UNKNOWN, text, "", []

def augmented_notes(limit: int = 180) -> Iterator[Case]:
    for rec in _jsonl(DATA / "augmented-clinical-notes/augmented_notes_30K.jsonl", limit):
        try:
            note = json.loads(rec.get("summary") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(note, dict):
            continue
        symptoms = [s for s in note.get("symptoms") or [] if isinstance(s, dict)]
        treatments = [t for t in note.get("treatments") or [] if isinstance(t, dict)]
        conditions = [_clean(t.get("related condition") or t.get("name")) for t in treatments]
        discharge = note.get("discharge")
        diagnosis = next((c for c in conditions if c), "")
        diagnosis = diagnosis or (_clean(discharge.get("reason")) if isinstance(discharge, dict) else "")
        names = " ".join(_clean(s.get("name of symptom")) for s in symptoms)
        yield diagnosis or UNKNOWN, names, json.dumps(note, ensure_ascii=False), []

def medcasereasoning(limit: int = 220) -> Iterator[Case]:
    for row in _rows(DATA / "medcasereasoning/medcasereasoning_core.csv", limit):
        prompt = _clean(row.get("case_prompt") or row.get("text"))[:1200]
        history = f"{prompt} {_clean(row.get('text'))[:1200]}"
        yield _clean(row.get("final_diagnosis")) or UNKNOWN, prompt, history, []

def diagnosis_arena(limit: int = 120) -> Iterator[Case]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return
    path = DATA / "diagnosisarena/data/test-00000-of-00001.parquet"
    if not path.exists():
        return
    columns = ["Case Information", "Physical Examination", "Final Diagnosis"]
    for rec in pq.read_table(path, columns=columns).to_pylist()[:limit]:
        text = f"{_clean(rec.get('Case Information'))} {_clean(rec.get('Physical Examination'))}"
        yield _clean(rec.get("Final Diagnosis")) or UNKNOWN, text, text, []

def medicines(limit: int = 100) -> Iterator[Case]:
    for rec in _jsonl(DATA / "medical_medicine_dataset/medical_medicine_dataset.jsonl", limit):
        name = _clean(rec.get("medicine_name"))
        if not name:
            continue
        uses = [_clean(u) for u in rec.get("uses") or [] if _clean(u)]
        side = [_clean(s) for s in rec.get("side_effects") or [] if _clean(s)][:2]
        extra = [f"{name} podľa indikácie"]
        if side:
            extra.append(f"monitorovať nežiaduce účinky: {', '.join(side)}")
        diagnosis = f"Indikácia {name}: {', '.join(uses[:2])}" if uses else f"Použitie {name}"
        yield diagnosis, " ".join(uses), "", extra

def medtext(limit: int = 120) -> Iterator[Case]:
    for row in _rows(DATA / "MedText/medtext_2.csv", limit):
        prompt = _clean(row.get("Prompt"))[:1200]
        completion = _clean(row.get("Completion"))
        found = next((m.group(1).split(",")[0] for p in DX_PATTERNS
                      for m in [p.search(completion)] if m), "")
        yield _clean(found) or UNKNOWN, prompt, prompt, []

TRIGGER_INDEX = [_stems(" ".join(t["symptomy"])) for t in L.TRIGGERS]  # pre výber kontextu
SOURCES: dict[str, Callable[[], Iterator[Case]]] = {
    "ddxplus": ddxplus, "augmented_clinical_notes": augmented_notes,
    "medcasereasoning": medcasereasoning, "diagnosisarena": diagnosis_arena,
    "medical_medicine_dataset": medicines, "medtext": medtext,
}

def _pick_trigger(rng: random.Random, text: str) -> dict[str, Any]:
    """Trigger so zhodou aspoň 2 kmeňov symptómov; inak rovnomerne náhodný (vyvážené zastúpenie)."""
    keys = _stems(text)
    scores = [len(keys & stems) for stems in TRIGGER_INDEX]
    best = max(scores, default=0)
    if best >= 2:
        return rng.choice([t for t, s in zip(L.TRIGGERS, scores) if s == best])
    return rng.choice(L.TRIGGERS)

def _name(rng: random.Random) -> str:
    return (f"{rng.choice(L.MUZI)} {rng.choice(L.PRIEZVISKA_M)}" if rng.random() < 0.5
            else f"{rng.choice(L.ZENY)} {rng.choice(L.PRIEZVISKA_Z)}")

def _record(rng: random.Random, diagnosis: str, symptoms: str, history: str,
            extra: list[str]) -> dict[str, Any]:
    trigger = _pick_trigger(rng, f"{symptoms} {history} {diagnosis}")
    diag = _clean(diagnosis)
    chronic = _match(f"{symptoms} {history}", CHRONIC_HINTS, 2)
    if not chronic and rng.random() < 0.75:
        chronic = rng.sample(list(L.CHRONIC), rng.choice([1, 1, 2]))
    meds = list(dict.fromkeys(m for condition in chronic for m in L.CHRONIC[condition]))[:4]
    lieky = [*extra, *trigger["lieky"]]
    zivot = L.pick_zivot(rng, trigger)
    if meds:
        lieky.append(f"pokračovať v chronickej medikácii: {', '.join(meds)}")
        zivot += f" Pravidelne užíva: {', '.join(meds)}."
    return {
        "id_pacienta": "",
        "meno_priezvisko": _name(rng),
        "symptomy": _merge(_match(symptoms, LEXICON, 4), L.pick_symptoms(rng, trigger))[:6],
        "zivot_posledny_tyzden": zivot,
        "skutocna_pricina": trigger["skutocna"],
        "ai_hlavna_pricina": trigger["ai"],
        "diagnoza": trigger["diagnoza"] if diag in {"", UNKNOWN} else diag[:160],
        "navrh_liekov": list(dict.fromkeys(lieky))[:6],
        "chronicke_ochorenia": chronic,
    }

def build(seed: int = 42) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    rows = [(source, _record(rng, *case)) for source, loader in SOURCES.items() for case in loader()]
    rows += [("lifestyle_synthesis", {**case, "id_pacienta": ""})
             for case in L.generate_cases(60, seed=seed + 1)]
    rng.shuffle(rows)
    for position, (_, record) in enumerate(rows, 1):
        record["id_pacienta"] = f"DH-{position:06d}"
    return rows

def split(rows: list[dict[str, Any]], sample_n: int = 30) -> tuple[list, list, list]:
    val_n = max(120, round(len(rows) * 0.18))
    if len(rows) < 600 + val_n + sample_n:
        raise SystemExit(f"Nedostatok záznamov: {len(rows)}, treba {600 + val_n + sample_n}")
    return rows[sample_n + val_n:], rows[sample_n:sample_n + val_n], rows[:sample_n]

def validate(rows: list[dict[str, Any]]) -> None:
    if len({row["id_pacienta"] for row in rows}) != len(rows):
        raise SystemExit("Duplicitné id_pacienta")
    if any(list(row) != FIELDS for row in rows):
        raise SystemExit("Nesprávna štruktúra polí")
    empty = [r["id_pacienta"] for r in rows if not (r["diagnoza"] and r["skutocna_pricina"] and r["symptomy"])]
    if empty:
        raise SystemExit(f"Prázdne povinné polia: {empty[:5]}")

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path

def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    """CSV s JSON-zoznamami v bunkách, aby split/parquet mali rovnaké polia."""
    cells: list[dict[str, Any]] = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                                    for k, v in r.items()} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(cells)  # type: ignore[arg-type]
    return path

def write_parquet(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Parquet cez pyarrow; bez knižnice zapíšeme CSV s rovnakým základom názvu."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), path, compression="snappy")
        return path
    except ImportError:
        return write_csv(path.with_suffix(".csv"), rows)

def main() -> None:
    rows = build()
    train, val, sample = split([record for _, record in rows])
    validate(train + val + sample)
    parts = {"train": train, "val": val, "sample": sample}
    outputs = [write_jsonl(DATA / f"dr_house_{name}.jsonl", part) for name, part in parts.items()]
    outputs += [write_parquet(DATA / f"dr_house_{name}.parquet", part)
                for name, part in parts.items() if name != "sample"]
    outputs.append(write_csv(DATA / "dr_house_sample.csv", sample))
    lifestyle = [record for source, record in rows if source == "lifestyle_synthesis"]
    print(f"Celkom {len(rows)} záznamov | train {len(train)} | val {len(val)} | sample {len(sample)}")
    print("Zdroje:", dict(Counter(source for source, _ in rows)))
    print(f"Triggery: {len(L.TRIGGERS)} | naivná AI presnosť: {L.evaluate(lifestyle)['ai_accuracy']:.3f}")
    print("Výstupy:", ", ".join(str(p.relative_to(DATA.parent)) for p in outputs))
    for record in sample[:2]:
        print(json.dumps(record, ensure_ascii=False)[:700])

if __name__ == "__main__":
    main()
