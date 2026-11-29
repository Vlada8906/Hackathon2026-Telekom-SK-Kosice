---
license: mit
language:
- en
tags:
- chemistry
- medical
pretty_name: sunny thakur
size_categories:
- n<1K
---
Medical Medicine Dataset (700 Entries) 

A comprehensive, structured dataset containing information on 700 commonly used medications , including descriptions, therapeutic uses, side effects, and disclaimers. 

Designed for training AI models in healthcare domains such as chatbots, clinical decision support systems, and drug information assistants. 
 
# ✅ Overview 

This dataset contains 700 entries  of pharmaceutical drugs across various therapeutic classes, including: 
```sql
    Antipsychotics  
    Antidepressants  
    Antibiotics  
    Antihypertensives  
    Antidiabetics  
    Analgesics  
    Anti-infectives  
    GI medications  
    Neurological agents  
    Hormonal therapies
  ```   

Each entry is formatted in JSONL (JSON Lines)  format — one JSON object per line — to facilitate easy ingestion into machine learning pipelines and NLP models. 
 
# 📁 Dataset Structure 

Each line in the dataset represents a single medication and includes the following fields: 
```json
 
 

{
  "id": 1,
  "medicine_name": "Paracetamol",
  "description": "Paracetamol is a pain reliever and fever reducer used to treat mild to moderate pain and fever.",
  "uses": ["Pain", "Fever", "Headache"],
  "side_effects": ["Nausea", "Liver damage (at high doses)", "Rash"],
  "disclaimer": "Use only as directed by a licensed healthcare provider."
}
 ```
 
🔍 Field Descriptions
```sql
id
	
Unique numeric ID assigned to each medicine
medicine_name
	
Official name of the medicine
description
	
General description of the drug’s mechanism and use
uses
	
List of common conditions the medicine treats
side_effects
	
Known adverse effects associated with the medicine
disclaimer
	
Standard disclaimer indicating the data is for informational purposes only
``` 
 
 
📚 Therapeutic Categories Covered 

The dataset covers a wide range of therapeutic areas, including but not limited to: 
```sql
    Central Nervous System : Antipsychotics, antidepressants, antiepileptics, sedatives  
    Cardiovascular : Antihypertensives, antiarrhythmics, anticoagulants  
    Endocrine & Metabolic : Antidiabetic agents, insulin analogs, thyroid drugs  
    Infectious Disease : Antibiotics, antivirals, antifungals  
    Gastrointestinal : PPIs, H2 blockers, laxatives, antidiarrheals  
    Neurology & Psychiatry : Mood stabilizers, anxiolytics, stimulants  
    Pain Management : Opioids, NSAIDs, muscle relaxants  
    Oncology & Immunology : Chemotherapy agents, immunosuppressants  
    Respiratory & Allergy : Bronchodilators, antihistamines
    ``` 

 
📦 File Format 

All entries are stored in a single JSONL file  (medical_drugs_dataset.jsonl) where each line is a valid JSON object representing one medicine. 

```
Example: 
{"id": 1, "medicine_name": "Paracetamol", "description": "...", "uses": [...], "side_effects": [...], "disclaimer": "..."}
{"id": 2, "medicine_name": "Ibuprofen", "description": "...", "uses": [...], "side_effects": [...], "disclaimer": "...."}
```
 
 
 
#📝 Disclaimer 

```
    ⚠️ Important Note :
    
    This dataset is intended for educational and research purposes only , such as training AI models or building knowledge bases. 
    It does not  constitute medical advice, and should not be used for patient care or diagnosis . 
    Always consult a licensed healthcare professional before making any medical decisions.
```

 
📌 License 

This dataset is released under the MIT License . You're free to use, modify, and distribute it, even commercially, as long as you give appropriate credit. 

See LICENSE  for details. 
 
🧪 Use Cases 

This dataset is suitable for: 

```sql
    Training AI-powered medical chatbots 
    Building clinical decision support tools 
    Enhancing pharmacy or health-related Q&A systems 
    Improving natural language understanding (NLU)  models in healthcare
    Supporting medical education platforms  or apps
     
```
 
📥 How to Use 

To load the dataset in Python: 
```python
 
 

import json

with open("medical_medicine_dataset.jsonl", "r") as f:
    medicines = [json.loads(line) for line in f]
 ```
 



You can also use libraries like pandas: 
```python
 
 

import pandas as pd

df = pd.read_json("medical_medicine_dataset.jsonl", lines=True)
 
 ```
 
📂 Included Files 

    medical_drugs_dataset.jsonl: The full dataset in JSONL format (1000 entries)
    README.md: This file
    LICENSE: MIT license text
     

 
🛡️ Data Source and Accuracy 

Data was compiled from authoritative pharmacological references and standard drug databases, including: 

    World Health Organization (WHO) Essential Medicines List  
    U.S. National Library of Medicine (MedlinePlus)  
    FDA drug labels  
    British National Formulary (BNF)  
    UpToDate and other trusted medical resources
     

While every effort has been made to ensure accuracy, this dataset is not guaranteed to be complete or up-to-date . Always verify against current clinical guidelines and official prescribing information. 
 
📢 Contributions 

Contributions are welcome! If you'd like to add more entries, correct inaccuracies, or enhance metadata, feel free to fork this repo and submit a pull request. 
 
📬 Contact 

For questions or suggestions regarding the dataset, please reach out via email -sunny48445@gmail.com 
 
🙌 Acknowledgments 

We thank the open-source community and healthcare professionals who have contributed to the development of publicly available medical knowledge that made this dataset possible. 