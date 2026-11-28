---
license: mit
---

# Dataset Card for Synthetic Medical Dataset (v2)

<!-- Provide a quick summary of the dataset. -->

A fully synthetic CSV of 15 000 patient records, designed to train and evaluate a multi‐output medical prediction pipeline (diagnosis, medication regimens, polypharmacy risk and recommendations). Contains demographics, symptom flags, vital signs and model‐generated “ground truth” targets.  

## Dataset Details

### Dataset Description

This dataset was generated to simulate an electronic health record with both input features (demographics, symptoms, vitals) and target outputs (diagnosis, causes, up to three medications with dosing/instructions, personalized health tips, polypharmacy risk/recommendations). It is intended for development, testing and demonstration of machine‐learning workflows—particularly multi‐output pipelines and interactive front-ends (e.g. Streamlit).

- **Curated by:** Sumit Kumar (Bharati Vidyapeeth University)  
- **Funded by:** N/A (self-funded/development)  
- **Shared by:** Sumit Kumar  
- **Language(s) (NLP):** N/A (tabular, English text in some fields)  
- **License:** MIT  

### Dataset Sources

- **Repository:** https://github.com/YourUsername/streamlit-ml-frontend  
- **Paper:** N/A  
- **Demo:** Hosted via Streamlit on Hugging Face Spaces (see README in repo)  

## Uses

### Direct Use

- Training multi‐output classification/regression models for medical diagnosis, treatment planning and risk assessment.  
- Demonstrating end-to-end ML pipelines in Jupyter notebooks and Streamlit front-ends.  
- Benchmarking data preprocessing and feature engineering techniques on mixed numeric/categorical/text data.

### Out-of-Scope Use

- Any real-world clinical decision making or patient care.  
- Regulatory submissions or medical device validation.  
- Epidemiological or demographic analysis of real populations.

## Dataset Structure

Each row is one synthetic patient. The 36 columns are:

1. Patient_ID  
2. Age  
3. Gender  
4. Blood_Group  
5. Weight_kg  
6. Has_Fever, Has_Cough, Has_Fatigue, Has_Pain, Has_Hypertension, Has_Diabetes  
7. Temperature_C, Heart_Rate, BP_Systolic, WBC_Count, Glucose_Level  
8. Predicted_Disease, Disease_Causes  
9. Medicine_1, Dosage_1, Frequency_1, Duration_1, Instructions_1  
10. Medicine_2, Dosage_2, Frequency_2, Duration_2, Instructions_2  
11. Medicine_3, Dosage_3, Frequency_3, Duration_3, Instructions_3  
12. Personalized_Health_Tips  
13. Polypharmacy_Risk, Polypharmacy_Recommendation  

No predefined train/test splits—users can subset as needed.

## Dataset Creation

### Curation Rationale

To bootstrap development of a medical‐diagnosis prototype where real patient data is unavailable or restricted.  

### Source Data

All values were algorithmically generated:

- Demographics and vitals sampled from medically plausible distributions.  
- Symptom flags assigned by probability distributions reflecting typical prevalence.  
- Target fields (disease, causes, medications, tips, polypharmacy) selected from a controlled vocabulary and templated text.

#### Data Collection and Processing

- Python scripts generated random values for each feature within defined ranges.  
- Medication and risk fields drawn from static lists of common conditions and treatments.  
- CSV output validated for schema consistency.

#### Who are the source data producers?

Automated generator scripts written by Sumit Kumar. No human-collected personal data.

### Annotations

N/A – all fields are generated, not manually annotated.

### Personal and Sensitive Information

No real patient data. All records are synthetic; no PII or sensitive identifiers beyond simulated “gender” and “age” distributions.

## Bias, Risks, and Limitations

- Synthetic distributions may not reflect real clinical correlations or comorbidities.  
- Medication regimens and risk assessments are illustrative, not clinically validated.  
- Over- or under-representation of certain demographics is possible.

### Recommendations

- Use strictly for prototyping and educational demos.  
- Validate any resulting model on real clinical data before deployment.  
- Be aware of synthetic biases—avoid over-interpreting patterns as medically sound.

## Citation

N/A (this is an internally generated dataset)

## Glossary

- **Polypharmacy:** Use of multiple medications concurrently.  
- **Polypharmacy_Risk:** Qualitative risk assessment (Low, Medium, High).  

## More Information

See the repository’s README and notebooks (`New_Dataset_Model.ipynb`, `app.py`) for usage examples and code.

## Dataset Card Authors

Sumit Kumar

## Dataset Card Contact

sumitthundarok@gmail.com