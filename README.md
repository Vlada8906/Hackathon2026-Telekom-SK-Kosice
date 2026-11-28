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
| Synthetic_Medical_Dataset_v2 | https://huggingface.co/datasets/Sumitkumar098/Synthetic_Medical_Dataset_v2 | Structured patient data with medications and polypharmacy risk |

## Getting the data

1. Install dependencies: `pip install -r requirements.txt`
2. Run the download script: `python scripts/download_data.py`

The data will appear in the `data/` folder (ignored by Git).

## Building the Dr.House dataset

```bash
python3 src/build_dr_house_dataset.py
```

The script merges the six downloaded datasets with synthetic Slovak lifestyle cases from
[src/lifestyle_synthesis.py](src/lifestyle_synthesis.py) (daily-life triggers that hide the real root
cause) and writes:

| File | Rows | Tracked in Git |
|---|---|---|
| `data/dr_house_train.jsonl` + `.parquet` | 800 | no (too large) |
| `data/dr_house_val.jsonl` + `.parquet` | 182 | no (too large) |
| `data/dr_house_sample.jsonl` + `.csv` | 30 | yes (small showcase sample) |

Every record has exactly these fields: `id_pacienta`, `meno_priezvisko`, `symptomy`,
`zivot_posledny_tyzden`, `skutocna_pricina`, `ai_hlavna_pricina`, `diagnoza`, `navrh_liekov`,
`chronicke_ochorenia`. The `ai_hlavna_pricina` field holds the naive "obvious" guess while
`skutocna_pricina` holds the true hidden cause, so the model can be scored on how often it digs
deeper than a surface-level diagnosis. If `pandas`/`pyarrow` are unavailable, Parquet exports fall
back to CSV automatically.
## Training and evaluation

```bash
python3 -m venv .venv
.venv/bin/pip install numpy==1.26.4 scikit-learn==1.6.1 pandas==2.3.3

.venv/bin/python src/train_dr_house.py            # data as-is ("leaky" view)
.venv/bin/python src/train_dr_house.py --deleak   # trigger-leak channels stripped
.venv/bin/python src/train_dr_house.py --tier all # + slovakbert LoRA (needs torch, see below)
```

Each run writes `runs/<timestamp>_<view>_<tier>/` (gitignored) with `config.json`,
`metrics.json`, `diagnostics.json`, `predictions_val.jsonl`, `confusion_matrix.csv`
and a human-readable `report.md` whose prediction cards show, per patient, the true
`skutocna_pricina`, the naive `ai_hlavna_pricina` guess, and the model's answer.

### Read the accuracy number carefully

The headline validation accuracy is **1.0**, and that is still a leakage artifact — but the
paraphrase expansion (112 formulations for 14 causes) has moved the *honest* number a lot.
`diagnostics.json` reports what the headline hides:

| Signal | Value | Meaning |
|---|---|---|
| `variant_disjoint.accuracy` | **0.62 / 0.33** | generalisation to *unseen formulations* (leaky / de-leaked view); random is 0.071 |
| `clinical_only_ablation.klinicke_bez_zivota` | **0.25** | real generalisation from clinical fields alone, no lifestyle text |
| `clinical_only_ablation.len_diagnoza` | 0.21 | the `diagnoza` field alone |
| `clinical_only_ablation.symptomy_deleaked` | 0.13 | symptoms with all 161 trigger symptom forms stripped |
| `robustness.*` | 1.0 | paraphrases are still lexically separable within a split |
| `unique_zivot_templates` | **116** | up from 16 — many formulations per cause |
| `unique_symptom_sets` | **946** | symptom phrasing is now varied per record |
| `splits_disjoint.disjoint` | `false` | every formulation still appears in both splits |

**The number to quote is `variant_disjoint`, not `accuracy`.** It retrains using only
formulations absent from validation, which is the only setting where the model cannot lean on a
memorised template. For a genuinely clean score the *split itself* must be variant-disjoint;
`splits_disjoint` is reported so the gap is never hidden.

Note `trigger_symptom_share_median` is **0.83**: trigger symptoms are still injected into
`symptomy`, so use `--deleak` (which strips all 161 forms) when reporting honest results.

### Beating the naive AI hypothesis

`ai_hlavna_pricina` is the surface/distractor guess: it differs from `skutocna_pricina` in
**100 %** of validation cases. But its *text* maps 1:1 to one gold class, so the obvious
baseline ("most frequent gold for this AI text") is an identity oracle scoring 1.0 — which is
why `beat_naive_rate` used to be structurally 0.

The baseline is now derived from the **surface category** (`L.SURFACE_BY_TEXT`, only 5
categories for 14 causes), which is genuinely naive and beatable:

| Metric | Value | Meaning |
|---|---|---|
| `surface_distractor_rate` | **1.0** | share of val where the AI hypothesis ≠ the true cause |
| `naive_ai_accuracy` | 0.3132 | surface-category baseline accuracy |
| `beatable_share` | 0.6868 | share of val where the baseline is *wrong* (room to win) |
| `beat_naive_rate` | **0.6868** | model correct **and** baseline wrong = 125/182 |
| `beat_surface_distractor_rate` | **1.0** | model correct **and** the AI hypothesis was a distractor |
| `beat_naive_identity_rate` | 0.0 | vs the identity oracle — structurally 0, kept for contrast |

`beat_naive_rate` is now capped by `beatable_share`: the model can never exceed 0.6868 because
the baseline is right on the other 31 %. These numbers still inherit the 1.0 accuracy caveat
above — they show the *comparison logic* is now sound, not that the model generalises.

### Tier 1 (optional, needs torch)

`--tier tier1` fine-tunes `gerulata/slovakbert` with LoRA on MPS. It is dormant until the
dependencies exist; the script prints the exact command when they are missing:

```bash
.venv/bin/pip install torch==2.8.0 transformers==4.46.3 peft==0.14.0 accelerate==1.1.1 sentencepiece==0.2.2
```

These are the newest pins with cp39/arm64 wheels — the system Python is 3.9.6, while current
releases require ≥3.11.
