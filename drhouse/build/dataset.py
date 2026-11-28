"""Unified training-set builder: Stage 1 + Stage 2 + hand-written cases.

Produces one chat-format corpus from every pair family the project has:

* **Stage 1** — DDXPlus diagnostic contrasts, MedCaseReasoning published
  funnels, and medication-masking notes.
* **Stage 2** — medication masking from clinical notes, and MedText
  cause -> management plan -> prognosis pairs.
* **Manual** — two worked cases that the public datasets do not contain:
  lead exposure during a renovation, and dehydration plus vocal strain after
  a night of drinking.

DiagnosisArena is deliberately excluded: it is the evaluation set, and training
on it would make the Stage 3 numbers meaningless.

Output is split into `dr_house_train.jsonl`, `dr_house_val.jsonl` and a small
`dr_house_sample.jsonl` that is the only artefact meant to be committed.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from drhouse.build import stage1_pairs, stage2_medication
from drhouse.build.common import write_jsonl

SYSTEM = stage1_pairs.SYSTEM

TRAIN_FILE = "dr_house_train.jsonl"
VAL_FILE = "dr_house_val.jsonl"
SAMPLE_FILE = "dr_house_sample.jsonl"


# ---------------------------------------------------------------------------
# Hand-written cases
# ---------------------------------------------------------------------------

def _manual_case(user: str, assistant: str, *, topic: str, source: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ],
        "meta": {"stage": "manual", "source": source, "topic": topic},
    }


def manual_pairs() -> list[dict]:
    """Two worked cases covering exposures the datasets miss.

    Both follow the same funnel the other pairs use, so they can be mixed into
    the corpus without teaching a different answer shape.
    """
    return [_lead_paint_case(), _late_night_alcohol_case()]


def _lead_paint_case() -> dict:
    user = """\
Patient record:
A 41-year-old man presents with 3 weeks of cramping abdominal pain, constipation,
headache and unusual irritability. He reports feeling "foggy" and has noticed
dropping objects and weakness in both wrists. He has no fever, no diarrhoea and
no vomiting. His partner eats the same food and is well.

He mentions that he has spent the last six weeks stripping paint from the walls
of a 1930s apartment, sanding it dry without a mask. He eats lunch on site and
has not been able to wash his hands properly because the water is turned off.

Differential probabilities:
- Acute gastroenteritis (probability 0.34)
- Irritable bowel syndrome (probability 0.21)
- Migraine (probability 0.15)
- Carpal tunnel syndrome (probability 0.09)
"""

    assistant = """\
1. OBVIOUS HYPOTHESIS
Acute gastroenteritis leading to cramping pain and constipation. A single-pass
assistant stops here because abdominal pain plus headache is a common pairing.

2. CONTRADICTIONS
- There is no fever, no diarrhoea and no vomiting, and the partner who shares
  his meals is well, so an infective or food-borne cause is unlikely.
- Constipation rather than diarrhoea is the wrong direction for gastroenteritis.
- Headache, irritability, memory complaints and bilateral wrist weakness are not
  explained by any single gut diagnosis; the four symptoms share no mechanism
  unless something systemic is involved.
- The time course tracks the renovation, not a meal.

3. HIDDEN TRIGGERS
- Dry sanding of paint in a 1930s building: paint of that era routinely contains
  lead, and sanding aerosolises it as fine respirable dust.
- No respiratory protection during a high-dust demolition task.
- Eating on site with unwashed hands converts inhaled dust into ingested lead.
- Abdominal colic ("lead colic"), constipation, headache, irritability and
  bilateral wrist drop are the classic constellation of lead toxicity.

4. REFINED HYPOTHESIS
Lead poisoning (plumbism) from inhaled and ingested lead-based paint dust. The
abdominal pain is lead colic, and the wrist weakness suggests early peripheral
neuropathy rather than a compressive lesion.

5. ASK THE DOCTOR
- Exactly how was the paint removed, and was any respiratory protection used?
- Blood lead level, and a full blood count looking for basophilic stippling.
- Was the apartment built before lead paint was restricted, and are children or
  pregnant people also living there?
- Any known anaemia, hypertension or renal impairment, which lead aggravates?

6. PLAN AND PROGNOSIS
- Stop the exposure immediately; no further sanding until the area is assessed.
- Measure blood lead level and repeat it, since a single value can lag exposure.
- Chelation is considered for symptomatic patients with a high blood lead level,
  decided with a clinical toxicologist; it is not a substitute for removing the
  source.
- Screen household members, especially children, because they absorb lead more
  readily.
- Prognosis is good if exposure stops early; established neuropathy and renal
  damage recover slowly or incompletely, so the exposure history is the single
  most valuable thing to act on now.
"""
    return _manual_case(user, assistant, topic="lead_paint_renovation", source="manual")


def _late_night_alcohol_case() -> dict:
    user = """\
Patient record:
A 28-year-old woman presents the morning after a party with a hoarse, weak voice,
a dry mouth and throat, a dull frontal headache and general fatigue. She was out
until 3 a.m., drinking alcohol in a bar where she had to shout to be heard over
the music. She drank little water, smoked more than usual and slept about four
hours.

She has no fever, no runny nose, no cough and no unwell contacts. She mentions
that her voice is already slightly better after drinking a large glass of water.

Differential probabilities:
- Acute viral laryngitis (probability 0.41)
- Streptococcal pharyngitis (probability 0.22)
- Allergic rhinitis (probability 0.12)
- Gastro-oesophageal reflux (probability 0.08)
"""

    assistant = """\
1. OBVIOUS HYPOTHESIS
Acute viral laryngitis. Hoarseness with a sore throat is the textbook picture,
and a single-pass assistant stops at "you have a throat infection".

2. CONTRADICTIONS
- There is no fever, no rhinorrhoea, no cough and no contact with anyone unwell,
  which is not how an infective laryngitis usually presents.
- Onset is within hours of a specific event rather than the one to three days of
  a viral prodrome.
- The voice is already improving after a glass of water, which infection does
  not do.
- The headache is bifrontal and dull rather than the focal pain of sinusitis.

3. HIDDEN TRIGGERS
- Vocal overuse: hours of shouting over amplified music strains the vocal folds
  in a way that a normal speaking day does not.
- Alcohol suppresses antidiuretic hormone, causing diuresis; combined with little
  water intake and a long night, that produces real dehydration and the dry
  mouth and throat.
- Dehydrated vocal folds vibrate less efficiently, so strain and dehydration
  compound each other.
- Smoking and a short sleep slow mucosal recovery; neither indicates infection.

4. REFINED HYPOTHESIS
Acute dysphonia from vocal overuse on a background of alcohol-related
dehydration. This is a mechanical and osmotic problem, not an infection, so
antibiotics have no role.

5. ASK THE DOCTOR
- Is there any fever, purulent sputum or contact with a confirmed infection?
- Does the voice improve with voice rest and fluids over 24 to 48 hours?
- Any occupational voice demand, reflux symptoms or smoking history that would
  make this recurrent?
- Any stridor, drooling, breathing difficulty or neck swelling, which would
  change the urgency entirely?

6. PLAN AND PROGNOSIS
- Rehydrate with water and avoid further alcohol for a day or two.
- Voice rest: avoid both shouting and whispering, because whispering loads the
  vocal folds more than quiet speech.
- Do not start antibiotics; there is no evidence of bacterial infection.
- Humidified air and simple analgesia for the headache are sufficient.
- Reassess if hoarseness lasts beyond two weeks, or immediately for stridor,
  breathing difficulty or difficulty swallowing.
- Prognosis is excellent, with recovery usually within two to three days once
  hydration and voice rest are in place.
"""
    return _manual_case(
        user, assistant, topic="alcohol_dehydration_voice_strain", source="manual"
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

@dataclass
class DatasetStats:
    """Counts and shape of the built corpus."""

    per_source: Counter = field(default_factory=Counter)
    per_stage: Counter = field(default_factory=Counter)
    splits: dict[str, int] = field(default_factory=dict)
    collected: int = 0
    duplicates_removed: int = 0
    avg_user_chars: int = 0
    avg_assistant_chars: int = 0

    def to_dict(self) -> dict:
        return {
            "collected": self.collected,
            "total": sum(self.per_source.values()),
            "per_stage": dict(sorted(self.per_stage.items())),
            "per_source": dict(sorted(self.per_source.items())),
            "splits": self.splits,
            "duplicates_removed": self.duplicates_removed,
            "avg_user_chars": self.avg_user_chars,
            "avg_assistant_chars": self.avg_assistant_chars,
        }


def _fingerprint(pair: dict) -> str:
    """Hash the user turn; identical prompts teach the same lesson twice."""
    user = ""
    for message in pair.get("messages") or []:
        if message.get("role") == "user":
            user = message.get("content") or ""
            break
    return hashlib.sha1(user.strip().encode("utf-8")).hexdigest()


def collect_pairs(
    *,
    ddx_limit: int = 20000,
    medcase_limit: int = 6000,
    notes_limit: int = 4000,
    med_limit: int = 1500,
    medtext_limit: int = 1412,
    include_manual: bool = True,
    progress=None,
) -> list[dict]:
    """Gather every Stage 1 / Stage 2 pair plus the hand-written cases."""
    pairs: list[dict] = []

    def add(family: str, stage: str, rows: Iterable[dict]) -> None:
        for row in rows:
            meta = row.setdefault("meta", {})
            meta.setdefault("stage", stage)
            meta.setdefault("family", family)
            pairs.append(row)
        if progress:
            progress(family, len(pairs))

    add("stage1.ddxplus", "1", stage1_pairs.ddxplus_pairs(limit=ddx_limit))
    add("stage1.medcase", "1", stage1_pairs.medcase_pairs(limit=medcase_limit))
    add("stage1.medication", "1", stage1_pairs.medication_pairs(limit=notes_limit))
    add("stage2.masking", "2", stage2_medication.medication_masking_pairs(limit=notes_limit))
    add("stage2.cause_plan", "2", stage2_medication.cause_plan_pairs(limit=medtext_limit))

    if include_manual:
        add("manual", "manual", manual_pairs())

    return pairs


def _attach_rejected(pair: dict) -> None:
    """Record the plausible surface answer next to the reasoned one.

    `to_dpo` only knows the Stage 1 shapes, so Stage 2 rows fall back to the
    medication-blind reading, which is exactly the answer those pairs exist to
    overturn.
    """
    dpo = stage1_pairs.to_dpo(pair)
    if dpo and dpo["rejected"]:
        pair["meta"]["rejected_answer"] = dpo["rejected"]


def split_pairs(
    pairs: list[dict],
    *,
    val_ratio: float = 0.1,
    sample_size: int = 25,
    seed: int = 13,
) -> tuple[list[dict], list[dict], list[dict], int]:
    """Deduplicate, shuffle and split into (train, val, sample, duplicates)."""
    rng = random.Random(seed)

    unique: dict[str, dict] = {}
    duplicates = 0
    for pair in pairs:
        key = _fingerprint(pair)
        if key in unique:
            duplicates += 1
            continue
        unique[key] = pair

    rows = list(unique.values())
    rng.shuffle(rows)

    n_val = max(1, round(len(rows) * val_ratio))
    val, train = rows[:n_val], rows[n_val:]

    sample = _stratified_sample(train, sample_size, rng)
    return train, val, sample, duplicates


def _stratified_sample(rows: list[dict], size: int, rng: random.Random) -> list[dict]:
    """Sample across sources so one family does not dominate the preview."""
    if size >= len(rows):
        return list(rows)

    buckets: dict[str, list[dict]] = {}
    for row in rows:
        meta = row.get("meta") or {}
        buckets.setdefault(meta.get("family") or meta.get("source") or "unknown", []).append(row)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    picked: list[dict] = []
    while len(picked) < size and any(buckets.values()):
        for name in sorted(buckets):
            if buckets[name] and len(picked) < size:
                picked.append(buckets[name].pop())

    rng.shuffle(picked)
    return picked


def build_dataset(
    out_dir: Path,
    *,
    ddx_limit: int = 20000,
    medcase_limit: int = 6000,
    notes_limit: int = 4000,
    med_limit: int = 1500,
    medtext_limit: int = 1412,
    val_ratio: float = 0.1,
    sample_size: int = 25,
    seed: int = 13,
    include_manual: bool = True,
    progress=None,
) -> DatasetStats:
    """Build train/val/sample and return statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(
        ddx_limit=ddx_limit,
        medcase_limit=medcase_limit,
        notes_limit=notes_limit,
        med_limit=med_limit,
        medtext_limit=medtext_limit,
        include_manual=include_manual,
        progress=progress,
    )

    for pair in pairs:
        _attach_rejected(pair)

    train, val, sample, duplicates = split_pairs(
        pairs, val_ratio=val_ratio, sample_size=sample_size, seed=seed
    )

    stats = DatasetStats(duplicates_removed=duplicates, collected=len(pairs))
    for pair in train + val:
        meta = pair.get("meta") or {}
        stats.per_source[str(meta.get("family") or meta.get("source") or "unknown")] += 1
        stats.per_stage[str(meta.get("stage", "?"))] += 1

    stats.splits = {
        TRAIN_FILE: write_jsonl(out_dir / TRAIN_FILE, train),
        VAL_FILE: write_jsonl(out_dir / VAL_FILE, val),
        SAMPLE_FILE: write_jsonl(out_dir / SAMPLE_FILE, sample),
    }

    every = train + val
    if every:
        stats.avg_user_chars = round(
            sum(len(_turn(p, "user")) for p in every) / len(every)
        )
        stats.avg_assistant_chars = round(
            sum(len(_turn(p, "assistant")) for p in every) / len(every)
        )
    return stats


def _turn(pair: dict, role: str) -> str:
    for message in pair.get("messages") or []:
        if message.get("role") == role:
            return message.get("content") or ""
    return ""
