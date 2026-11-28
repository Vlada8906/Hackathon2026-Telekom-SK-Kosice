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