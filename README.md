# Dr.House

AI doctor's assistant that challenges obvious diagnoses, analyzes lifestyle context, and uncovers the hidden root cause of symptoms.

Hackathon 2026, Telekom SK Košice.

## Datasets

All datasets are hosted on Hugging Face. We do not store them in this repository because they are too large for GitHub.

| Dataset | Link | Purpose |
|---|---|---|
| DDXPlus | https://huggingface.co/datasets/aai530-group6/ddxplus | Symptoms and differential diagnosis (the "obvious diagnosis" baseline) |
| MedCaseReasoning | https://huggingface.co/datasets/zou-lab/MedCaseReasoning | Main corpus of real clinical cases with diagnostic reasoning |
| DiagnosisArena | https://huggingface.co/datasets/shzyk/DiagnosisArena | Evaluation only (do not train on it) |
| augmented-clinical-notes | https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes | Doctor-patient dialogues with structured lifestyle history |
| medical_medicine_dataset | https://huggingface.co/datasets/darkknight25/medical_medicine_dataset | Medication reference (uses, side effects) |
| MedText | https://huggingface.co/datasets/BI55/MedText | Clinical Q&A pairs, including deliberately misleading presentations |

## Getting the data

The raw datasets total 1.68 GB (1.57 GiB) and several files are stored with git-LFS. The
largest is `data/ddxplus/train.csv` — 1,025,602 rows, 639.5 MiB.

```bash
pip install -r requirements.txt          # only huggingface_hub is needed
python scripts/download_data.py          # downloads all six datasets into data/
```

If the files under `data/` are only a few hundred bytes each, they are still git-LFS
pointers — materialize them with:

```bash
git lfs install
git lfs pull
```

## Building the Dr. House dataset

`src/build_dr_house_dataset.py` normalizes all six raw datasets into one record schema and
injects a hand-authored set of *obvious hypothesis vs. hidden root cause* cases built from
lifestyle, weekly context, medications and environmental exposure. It uses the Python
standard library only — no pandas, pyarrow or `datasets` required.

```bash
python3 src/build_dr_house_dataset.py
```

Useful flags:

| Flag | Effect |
|---|---|
| `--max-per-dataset ddxplus=500 medtext=100` | Override the per-dataset row caps. Valid names: `ddxplus`, `medcasereasoning`, `augmented_clinical_notes`, `medtext`, `medicine_kb`, `diagnosisarena`; an unknown name is an error |
| `--sample-size 40` | Change the size of the committed sample |
| `--seed 7` | Seed for the ddxplus per-pathology sample. Train/val splits are hash-based on the record id and do not depend on it |
| `--out-dir DIR` | Write the four output files somewhere other than `data/` |
| `--allow-missing NAME...` | Build even though the named datasets are missing. Without it a missing dataset (or an un-pulled git-LFS pointer) aborts the build with exit code 1 and writes nothing |
| `--no-remote` | Never call the Hugging Face datasets-server API (uses whatever cache exists) |
| `--no-stats` | Skip the statistics printout |

Outputs in `data/`:

| File | Contents | In Git? |
|---|---|---|
| `dr_house_train.jsonl` | Training split | no (reproducible) |
| `dr_house_val.jsonl` | Validation split (~12%) | no (reproducible) |
| `dr_house_sample.jsonl` | Compact 25-row sample, every curated case included | **yes** |
| `dr_house_eval_diagnosisarena.jsonl` | DiagnosisArena with `eval_only: true` — never train on it | no |

### Record schema

Every row has the same keys (`schema_version` `1.2`; `1.2` added
`presentation.negative_findings`):

```jsonc
{
  "id": "cur-001-lead-paint-renovation",
  "source_dataset": "curated_hidden_root_cause",
  "source_split": "hand_authored",
  "task": "hidden_root_cause",   // hidden_root_cause | differential_diagnosis |
                                 // case_reasoning | clinical_dialogue |
                                 // clinical_qa | medication_knowledge |
                                 // differential_diagnosis_benchmark
  "eval_only": false,
  "split": "train",              // train | val | eval
  "patient":  { "age": 41,       // int years or null; raw text in provenance.age_raw
                "sex": "male", "occupation": "...", "context": "...",
                "medical_history": [] },   // past conditions, allergies, family history
  "presentation": { "chief_complaint": "...", "symptoms": [], "vitals": {},
                    // Findings the record explicitly rules out. Kept apart from
                    // `symptoms` so "no" is never read as "yes", but not thrown
                    // away: a negative answer is still clinical information.
                    "negative_findings": [],
                    "physical_exam": null,
                    "diagnostic_tests": null,  // lab / imaging results known at presentation
                    "dialogue": "...", "notes": "..." },
  "obvious_hypothesis": { "diagnosis": "...", "why_it_looks_obvious": "...",
                          "supporting_evidence": [] },
  "hidden_root_cause":  { "diagnosis": "...", "why_it_was_missed": "...",
                          "supporting_evidence": [] },
  // Initial differential, ranked so that the obvious hypothesis comes first.
  // DiagnosisArena options use the same shape: probability null, plus "option": "A".."D".
  "differential": [{ "diagnosis": "...", "probability": 0.38 }],
  "lifestyle_context": { "alcohol": "...", "sleep": "...", "renovation": "..." },
  "weekly_context":    { "week_1": "...", "week_2": "..." },
  "medications": [ { "name": "...", "dosage": "...", "frequency": "...",
                     "started": "...", "reason": "..." } ],
  "exposures": ["lead-based paint dust (pre-1978 building)"],
  "reasoning_steps": [],
  "followup_questions": [],
  "red_flags": [],
  "ground_truth_diagnosis": null,
  "tags": [],
  "provenance": { "file": "data/ddxplus/train.csv", "row_index": 0 }
}
```

### What the generated fields mean

Every `supporting_evidence` item is taken from the record itself — nothing is invented.

- **curated** — `supporting_evidence` only cites facts that appear in the presentation,
  dialogue, context or medications. Tests that still have to be ordered are reasoning steps,
  not evidence.
- **ddxplus** — `obvious_hypothesis` is the top-ranked entry of the DDXPlus reference
  differential. `hidden_root_cause` is set only when the confirmed `PATHOLOGY` is *not* that
  entry (tag `top_candidate_wrong`). Its `supporting_evidence` lists the patient's findings
  that belong to the hidden condition's profile in `release_conditions.json` but not to the
  top candidate's, and may be empty. The text does not claim why the reference differential
  ranked it lower. The DDXPlus differential is computed from *all* evidence, antecedents
  included. The sample is drawn by per-pathology reservoir sampling over the whole file
  (all 49 pathologies, balanced). A non-default answer becomes a `symptom`; a default-valued
  answer goes to `presentation.negative_findings` instead (3,150 entries in the default
  build), so "no" never reads as "yes" and is not silently discarded either. An `NA` answer
  is dropped — the question does not apply.
- **medicine_kb** — drug reference only: side effects live in `medications[].side_effects`,
  and `hidden_root_cause` is empty.

Only the 12 curated cases are true *obvious vs. hidden* teaching cases (10 in train, 2 in
val). That is about 0.1% of the training rows, so oversample them or add more curated cases
before training the Dr. House behaviour.

### `lifestyle_context` keys for ddxplus

**Rule: one key = one fact.** Every ddxplus antecedent code gets its own unique key, and a
value is never built by joining two answers. ddxplus asks several separate yes/no questions
per theme (current smoker? former smoker? second-hand smoke?), and collapsing them into one
key both produced impossible strings such as `"current cigarette smoker; former smoker"` and
silently dropped whichever answer came second. The builder enforces this twice: a duplicate
key in `LIFESTYLE_ANTECEDENTS` fails at import time, and `assert_one_key_one_fact()` fails
the build before anything is written if a ddxplus value contains `"; "`.

| key | code | question it answers |
| --- | --- | --- |
| `alcohol` | `E_78` | drinks alcohol excessively / dependence |
| `smoking_current` | `E_79` | smokes cigarettes |
| `smoking_former` | `E_191` | former smoker |
| `smoking_secondhand` | `E_222` | daily second-hand smoke |
| `exercise` | `E_143` | exercises 4+ times per week |
| `nutrition` | `E_7` | poor diet |
| `energy_drinks` | `E_60` | regular energy drinks |
| `caffeine` | `E_35` | regular coffee/tea |
| `stimulant_drugs` | `E_62` | regular stimulant drugs |
| `decongestants` | `E_213` | recent decongestants |
| `substance_use` | `E_61` | current IV drug use |
| `sleep_apnoea` | `E_186` | known obstructive sleep apnoea |
| `immobility` | `E_110` | immobile >3 days in the last 4 weeks |
| `overweight` | `E_70` | significantly overweight |
| `underweight` | `E_208` | BMI < 18.5 |
| `occupation_construction` | `E_199` | works in construction |
| `occupation_mining` | `E_200` | works in the mining sector |
| `occupation_agriculture` | `E_198` | works in agriculture |
| `travel` | `E_204` | travelled abroad in the last 4 weeks (region in the value) |
| `household` | `E_48` | lives with 4+ people |
| `environment_city` | `E_207` | lives in a big city |
| `environment_suburbs` | `E_195` | lives in the suburbs |
| `environment_rural` | `E_183` | lives in a rural area |
| `depression` | `E_80` | diagnosed with depression |
| `anxiety_chronic` | `E_81` | chronic anxiety |
| `anxiety_current` | `E_16` | currently feels anxious |

Keys are **not** shared with the curated cases or with augmented-clinical-notes, because the
same word means different things there — curated `sleep` is hours slept, ddxplus
`sleep_apnoea` is a diagnosis; curated `environment` is "dry office air", ddxplus
`environment_*` is where the patient lives. Treat the three sources as three key namespaces
until they are explicitly mapped.

Themes that ddxplus splits are re-merged **only for rendering** of the
`reasoning_steps` context line, so splitting a key cannot push a real finding out of that
line's six slots. The stored data stays one-key-one-fact.

### `source_conflict:<group>` tags

ddxplus samples antecedents of a condition independently, so it sometimes records answers
that cannot both be true. Both facts are kept — dropping one would invent data — and the
contradiction is recorded as a tag on the record.

The counts below are for the default build (`--seed 2026 --max-per-dataset ddxplus=3000`, the
built-in defaults); other seeds or limits resample the corpus, so the numbers move. The tag
mechanism itself does not depend on them.

| tag | members | rows at default seed/limit |
| --- | --- | --- |
| `source_conflict:environment` | `environment_city`, `environment_suburbs`, `environment_rural` | 22 (all `Bronchiolitis`) |
| `source_conflict:body_weight` | `overweight`, `underweight` | 0 |
| `source_conflict:smoking_status` | `smoking_current`, `smoking_former` | 84 (`Pulmonary neoplasm` 51, `Possible NSTEMI / STEMI` 33) |

These are **data-quality** tags, not clinical ones. `red_flags` is reserved for findings that
are dangerous for the patient; a contradictory questionnaire must never be written there, or
a model would learn that "contradiction in the intake form" equals "dangerous symptom".

### Known schema quirks in the raw data

- **ddxplus** — `EVIDENCES` and `DIFFERENTIAL_DIAGNOSIS` are Python `repr` strings, not JSON
  (parsed with `ast.literal_eval`). Evidence tokens are encoded as `E_54_@_V_161`, so symptom
  text has to be rebuilt from `release_evidences.json` / `release_conditions.json`. Those
  metadata files are also the only place where lifestyle and medication context lives
  (`is_antecedent: true`).
  **`default_value` means "not synthesized", so a default answer is an absence, not a
  finding.** The dataset's own README says it outright: *"the default value of the evidence.
  If this value is used to characterize the evidence, then it is as if the evidence was not
  synthesized."* `E_204_@_V_10` reads "travelled out of the country? → N" — no travel. Only
  non-default values are positive (an earlier version tagged all 3000 sampled patients as
  travellers). This holds for graded scales too, where the default is `0`, and the builder
  applies one uniform rule instead of guessing scale by scale:

  | code | question | `default_value` | non-default rows | 0 share | pathologies that are 100% `0` |
  | --- | --- | --- | --- | --- | --- |
  | `E_56` | how intense is the pain? | `0` | 798,938 | 1.4% | none of 34 |
  | `E_58` | how precisely is the pain located? | `0` | 798,938 | 3.4% | none of 34 |
  | `E_59` | how fast did the pain appear? | `0` | 798,938 | 11.0% | none of 34 |
  | `E_132` | is the rash swollen? | `0` | 200,072 | 29.1% | `Sarcoidosis` |
  | `E_134` | how intense is the pain caused by the rash? | `0` | 188,205 | 29.2% | `Sarcoidosis` |
  | `E_136` | how severe is the itching? | `0` | 200,072 | 46.8% | `HIV (initial infection)`, `Sarcoidosis`, `Inguinal hernia` |

  All six scales appear only in rows whose condition profile in `release_conditions.json`
  contains them, and the `0` rate swings from 0.0% (`Viral pharyngitis`) to 100% depending on
  the pathology — the corpus-wide average (1.4%–46.8%) is a Simpson's-paradox artefact of
  which pathologies are large. A pathology that emits a scale *and* reports `0` for every
  one of its rows (above) is documenting that the scale was not synthesized for that patient,
  not that a clinician examined them and measured zero. So `0` on a scale goes to
  `presentation.negative_findings` exactly like any other default answer, and an `NA` gloss
  (`E_54_@_V_11`, `E_130_@_V_11`, 143 tokens in the default build) means "the question does
  not apply" and is dropped from both lists. Numbers are rendered verbatim (`→ 7`); an
  unglossed `V_<n>` code is never written into prose, and
  `assert_readable_evidence_text()` fails the build if one leaks.

  Evidence is **not** listed for every patient, only for the ones the sampled condition
  expects (77.3% of emitted tokens belong to the row's own condition profile; the rest are
  antecedents such as `E_204` and unrelated background questions).
  `E_104` / `E_71` mean "has high BP / cholesterol **or** takes medication for it", so they
  go to `patient.medical_history`, not `medications`.
- **augmented-clinical-notes** — `summary` is a JSON blob that is *not* valid JSON about 26%
  of the time (curly quotes, raw control characters, `""None"` doubling, missing commas).
  The loader tries five repair strategies and reports `summary_json_repaired` versus
  `summary_unparsable`. Symptoms are keyed `"name of symptom"`. `"patient medical history"`
  mixes lifestyle habits with past medical history: `physiological context`,
  `psychological context` and `allergies` go to `patient.medical_history`, not
  `lifestyle_context`. `recent travels` sits under `"patient information"`. `age` is free
  text (`"Sixteen years old"`) and is parsed into whole years.
- **medical_medicine_dataset** — line **280** (`Apomorphine`) is malformed
  (`""Off" episodes"`); it is skipped and reported.
- **medcasereasoning** — the CSV has an unnamed index column (`Unnamed: 0`) and is duplicated
  as a `.pqt` file; the loader uses the `.csv`. The CSV mixes the official `train` / `val` /
  `test` splits in one file (`split` column). The 897 official **test** rows are a published
  benchmark, so they are never put into train/val (reported as `skipped_official_test`).
- **diagnosisarena** — ships only a Parquet file. When pyarrow is not installed the loader
  falls back to the Hugging Face datasets-server rows API and caches the result under
  `data/.cache/`. `Options` is a nested struct (`A`…`D`). Eval records keep all three case
  sections untruncated: `Case Information` → `presentation.notes`, `Physical Examination` →
  `presentation.physical_exam`, `Diagnostic Tests` → `presentation.diagnostic_tests`.
  The cache is **resumable**: rows stream into `<stem>.part` and are only promoted to
  `<stem>.jsonl` (with a `.meta.json` row count) once every row the API advertises has
  arrived. The public API rate-limits (`HTTP 429`), and an interrupted fetch used to leave a
  truncated split that looked complete; now a rerun resumes from the saved offset, and an
  incomplete split is flagged as `!! INCOMPLETE` in the statistics instead of silently
  shrinking the eval set. Nothing is committed from `data/.cache/`.
- **MedText** — plain two-column CSV (`Prompt`, `Completion`); some prompts are intentionally
  misleading, which is useful signal but must not be treated as ground truth.
