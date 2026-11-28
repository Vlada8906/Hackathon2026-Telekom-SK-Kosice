from huggingface_hub import snapshot_download

DATASETS = {
    "aai530-group6/ddxplus": "data/ddxplus",
    "zou-lab/MedCaseReasoning": "data/medcasereasoning",
    "shzyk/DiagnosisArena": "data/diagnosisarena",
    "Sumitkumar098/Synthetic_Medical_Dataset_v2": "data/synthetic_medical_v2",
}

for repo_id, folder in DATASETS.items():
    print(f"Downloading {repo_id} -> {folder}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=folder)

print("Done!")