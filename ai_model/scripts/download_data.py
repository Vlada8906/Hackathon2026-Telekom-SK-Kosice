from huggingface_hub import snapshot_download

DATASETS = {
    "aai530-group6/ddxplus": "data/ddxplus",
    "zou-lab/MedCaseReasoning": "data/medcasereasoning",
    "shzyk/DiagnosisArena": "data/diagnosisarena",
    "AGBonnet/augmented-clinical-notes": "data/augmented-clinical-notes",
    "darkknight25/medical_medicine_dataset": "data/medical_medicine_dataset",
    "BI55/MedText": "data/MedText"
}

for repo_id, folder in DATASETS.items():
    print(f"Downloading {repo_id} -> {folder}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=folder)

print("Done!")