"""Thirty fully synthetic Dr. House scenarios.

Every record here is **invented** for demonstration and pipeline testing. It is
NOT medically reviewed, NOT derived from any patient, and every record carries
``target.hidden_root_cause.verified = False`` plus a provenance note saying so.

Design choices that matter for the project:

* ``hidden_root_cause.status`` distinguishes ``confirmed`` (a confirmatory test
  is described in the scenario), ``suspected``, ``unconfirmed`` and ``none``.
* ``status="none"`` is used where the evidence genuinely does not identify a
  root cause -- those cases are deliberately included.
* ``obvious_hypothesis`` entries are candidates, never claims of falsity.
"""

from __future__ import annotations

from typing import Any

from dr_house_schema import make_case, root_cause, test_entry, timeline_entry

_SPLIT_PLAN = (
    ["train"] * 22 + ["val"] * 4 + ["test"] * 4 + ["train"] * 6
)  # deterministic assignment: the first 30 slots keep their original splits and
# the appended training slots cover the extra training-only scenarios, so no
# existing held-out case is ever moved into training.

UNVERIFIED = "SYNTHETIC AND MEDICALLY UNVERIFIED: invented scenario, not reviewed by a clinician."


def _obvious(label: str, rationale: str, confidence: str = "plausible", rank: int = 1):
    return {
        "label": label,
        "rationale": rationale,
        "status": "candidate",
        "confidence": confidence,
        "rank": rank,
        "probability": None,
    }


def _build(spec: dict[str, Any], index: int, split: str) -> dict[str, Any]:
    slug = spec["slug"]
    timeline = [timeline_entry(*entry) for entry in spec.get("timeline", [])]
    tests = [test_entry(*entry) for entry in spec.get("tests", [])]

    return make_case(
        case_id="",
        source_dataset="synthetic_dr_house",
        source_id=f"SYNTH-{index:03d}",
        source_url=None,
        is_synthetic=True,
        split=split,
        record_type="patient_case",
        input_payload={
            "patient_profile": spec.get("profile", {}),
            "symptoms": spec.get("symptoms", []),
            "medical_history": spec.get("history", []),
            "medications": spec.get("medications", []),
            "lifestyle": spec.get("lifestyle", []),
            "environmental_factors": spec.get("environment", []),
            "weekly_timeline": [item for item in timeline if item],
            "medical_tests": [item for item in tests if item],
            "additional_observations": spec.get("observations", []),
        },
        target_payload={
            "obvious_hypothesis": spec.get("obvious", []),
            "final_diagnosis": spec.get("final_diagnosis"),
            "hidden_root_cause": spec.get("root"),
            "evidence_for": spec.get("evidence_for", []),
            "evidence_against": spec.get("evidence_against", []),
            "contradictions": spec.get("contradictions", []),
            "missing_information": spec.get("missing", []),
            "diagnostic_reasoning": spec.get("reasoning"),
        },
        license_text="CC0-1.0 (project-internal synthetic content)",
        source_kind="synthetic",
        synthetic_components=["hand_written_scenario"],
        notes=[UNVERIFIED, f"scenario slug: {slug}"]
        + [f"review_status: {note}" for note in spec.get("notes", [])],
    )


SCENARIOS: list[dict[str, Any]] = [
    # 1. heavy metal after renovation -------------------------------------
    {
        "slug": "lead-renovation",
        "profile": {"age": 41.0, "age_unit": "years", "sex": "female",
                    "occupation": "teacher", "family_history": []},
        "symptoms": [
            "Diffuse abdominal pain, worse at night, for six weeks",
            "Constipation alternating with cramping",
            "New bilateral wrist weakness when carrying bags",
            "Pervasive fatigue",
        ],
        "history": [
            "Previously healthy",
            "No known anaemia; never had a transfusion",
            "Occasional alcohol use, no smoking",
        ],
        "medications": ["Ibuprofen as needed", "Ferrous sulfate started empirically two weeks ago"],
        "lifestyle": [
            "Home-cooked meals, no unusual diet",
            "No alcohol excess; two coffees daily",
            "Sleeps six hours on workdays",
        ],
        "environment": [
            "Renovating a 1920s apartment since ten weeks ago",
            "Sanding painted window frames and door casings herself, no respirator",
            "Two young children in the same household",
            "No recent travel",
        ],
        "timeline": [
            ("Week 1", -42, "Sanding of painted window frames begins", "no protective equipment"),
            ("Week 3", -28, "First episode of cramping abdominal pain", None),
            ("Week 5", -14, "Constipation becomes daily; fatigue noted", None),
            ("Week 6", -7, "Wrist drop noted when lifting shopping bags", None),
            ("Week 7", 0, "Presents to clinic; empiric iron started", "iron trial without labs"),
        ],
        "tests": [
            ("Complete blood count", "Microcytic anaemia, haemoglobin 96 g/L", "baseline"),
            ("Peripheral blood smear", "Basophilic stippling reported", "subtle"),
            ("Blood lead level", "Elevated, above reference range", "confirmatory"),
            ("Ferritin", "Normal to high", "argues against iron deficiency"),
        ],
        "observations": [
            "Patient attributes symptoms to stress from the renovation",
            "Household includes two children with no symptoms reported yet",
        ],
        "obvious": [
            _obvious("Iron-deficiency anaemia",
                     "Microcytic anaemia plus fatigue suggests iron deficiency, reinforced "
                     "by the empiric iron trial.", "plausible"),
            _obvious("Irritable bowel syndrome",
                     "Chronic cramping abdominal pain with constipation is a common IBS "
                     "pattern.", "possible", 2),
            _obvious("Carpal tunnel syndrome",
                     "Bilateral wrist weakness during repetitive renovation work.",
                     "possible", 3),
        ],
        "final_diagnosis": "Lead poisoning from renovation dust",
        "root": root_cause(
            "Inhalation and ingestion of lead-containing paint dust during home renovation",
            status="confirmed",
            rationale="Elevated blood lead with basophilic stippling, normal-to-high "
            "ferritin and no other exposure explains the anaemia, colic and wrist drop.",
            evidence_for=[
                "Elevated blood lead level",
                "Basophilic stippling on smear",
                "Ferritin normal or high, so iron deficiency is not the driver",
                "Temporal link to sanding painted 1920s joinery",
            ],
            evidence_against=["No encephalopathy", "Anaemia is only moderate"],
            alternatives_considered=["Iron-deficiency anaemia", "Irritable bowel syndrome",
                                    "Carpal tunnel syndrome"],
        ),
        "evidence_for": [
            "Colic plus constipation plus motor neuropathy is a classic lead triad",
            "Exposure began ten weeks before symptom onset",
        ],
        "evidence_against": ["Anaemia is mild"],
        "contradictions": [
            "Empiric iron was started before ferritin was known; ferritin was not low",
        ],
        "missing": [
            "Household screening of the two children",
            "Occupational or hobby exposure history for the partner",
        ],
        "reasoning": "Synthetic teaching logic: microcytic anaemia in an adult is usually "
        "iron deficiency, but normal-to-high ferritin plus colic plus a focal motor "
        "deficit reframes the case as a toxin. The renovation is the exposure clue.",
    },
    # 2. arsenic in treated wood ------------------------------------------
    {
        "slug": "arsenic-treated-wood",
        "profile": {"age": 58.0, "age_unit": "years", "sex": "male",
                    "occupation": "carpenter"},
        "symptoms": [
            "Numbness and burning in both feet for three months",
            "Patchy brown pigmentation on the trunk",
            "Recurrent diarrhoea",
        ],
        "history": ["Type 2 diabetes for eight years", "No alcohol use"],
        "medications": ["Metformin 1 g twice daily"],
        "lifestyle": ["Non-smoker", "Home cooks on a wood stove"],
        "environment": [
            "Burns offcuts of old pressure-treated timber indoors for heating",
            "Workshop adjoins the living area",
            "Rural property, private well water, never tested",
        ],
        "timeline": [
            ("Month 1", -90, "Burns treated timber offcuts in the wood stove", None),
            ("Month 2", -60, "Burning becomes daily through winter", None),
            ("Month 3", -30, "Numbness begins in the toes", None),
            ("Month 4", 0, "Presents with painful feet and pigmentation", None),
        ],
        "tests": [
            ("Nerve conduction study", "Length-dependent sensory axonal neuropathy", None),
            ("Urinary arsenic", "Elevated", "confirmatory"),
            ("Well water arsenic", "Above reference limit", None),
        ],
        "observations": ["Patient assumed the foot pain was diabetic neuropathy"],
        "obvious": [
            _obvious("Diabetic peripheral neuropathy",
                     "Eight years of type 2 diabetes with a length-dependent sensory "
                     "pattern is the default explanation.", "plausible"),
            _obvious("Diabetic diarrhoea", "Long-standing metformin and diabetes.",
                     "possible", 2),
        ],
        "final_diagnosis": "Chronic arsenic exposure",
        "root": root_cause(
            "Chronic arsenic exposure from burning pressure-treated timber and a "
            "contaminated private well",
            status="confirmed",
            rationale="Elevated urinary arsenic plus a contaminated well, with "
            "pigmentation and painful neuropathy that do not fit diabetes alone.",
            evidence_for=["Elevated urinary arsenic", "Raindrop-like trunk pigmentation",
                          "Well water above limit"],
            evidence_against=["Diabetes could contribute to the neuropathy"],
            alternatives_considered=["Diabetic peripheral neuropathy", "Diabetic diarrhoea"],
        ),
        "evidence_for": ["Trunk pigmentation is not explained by diabetes"],
        "evidence_against": ["Diabetes is a plausible partial contributor"],
        "contradictions": ["Diabetic neuropathy usually does not cause burning pain this early"],
        "missing": ["Household water testing for the family", "Skin biopsy"],
        "reasoning": "Synthetic teaching logic: a known chronic disease can absorb every "
        "new symptom. The discriminating findings are the pigmentation and the "
        "exposure route, not the neuropathy itself.",
    },
    # 3. medication adverse effect: ACE inhibitor cough --------------------
    {
        "slug": "ace-inhibitor-cough",
        "profile": {"age": 63.0, "age_unit": "years", "sex": "male",
                    "occupation": "bus driver"},
        "symptoms": ["Dry persistent cough for four months", "Hoarse voice in the evening"],
        "history": ["Hypertension for five years", "No asthma, no reflux symptoms"],
        "medications": [
            "Perindopril 5 mg daily, started five months ago",
            "Atorvastatin 20 mg nightly",
        ],
        "lifestyle": ["Non-smoker", "Two glasses of wine at weekends"],
        "environment": ["Lives in a dry apartment, no pets, no mould"],
        "timeline": [
            ("Month 0", -150, "Perindopril started after a raised home BP reading", None),
            ("Month 1", -120, "Dry cough begins", None),
            ("Month 4", 0, "Cough now disrupts sleep and shifts", None),
        ],
        "tests": [
            ("Chest radiograph", "Normal", None),
            ("Spirometry", "Normal, no reversibility", None),
        ],
        "observations": ["Cough started after the drug and is worse lying flat"],
        "obvious": [
            _obvious("Asthma", "Chronic dry cough with nocturnal worsening.", "possible"),
            _obvious("Gastro-oesophageal reflux", "Nocturnal cough, worse lying flat.",
                     "possible", 2),
        ],
        "final_diagnosis": "ACE-inhibitor-induced cough",
        "root": root_cause(
            "Bradykinin-mediated cough from perindopril",
            status="confirmed",
            rationale="Synthetic scenario describes resolution within two weeks of "
            "stopping the drug and recurrence on rechallenge.",
            evidence_for=["Onset one month after starting the drug", "Normal spirometry",
                          "Resolution after withdrawal (as described in the scenario)"],
            evidence_against=["Weekend alcohol could worsen reflux"],
            alternatives_considered=["Asthma", "Gastro-oesophageal reflux"],
        ),
        "evidence_for": ["Clear temporal relationship to the drug"],
        "evidence_against": ["Nocturnal worsening also fits reflux"],
        "contradictions": ["A normal chest radiograph does not exclude drug-induced cough"],
        "missing": ["Formal reflux assessment before rechallenge"],
        "reasoning": "Synthetic teaching logic: the iatrogenic cause is common and cheap "
        "to test, yet it is often missed because the symptom mimics a new disease.",
    },
    # 4. metformin and B12 ------------------------------------------------
    {
        "slug": "metformin-b12-neuropathy",
        "profile": {"age": 67.0, "age_unit": "years", "sex": "female"},
        "symptoms": [
            "Progressive imbalance and unsteadiness over a year",
            "Tingling in both feet",
            "Low mood",
        ],
        "history": ["Type 2 diabetes for twelve years", "Osteoarthritis of the knees"],
        "medications": ["Metformin 1 g twice daily for twelve years", "Amlodipine 5 mg daily"],
        "lifestyle": ["Vegetarian for twenty years", "No alcohol", "Non-smoker"],
        "environment": ["Lives alone, stairs at home"],
        "timeline": [
            ("Month 1", -365, "Unsteadiness in the dark noted", None),
            ("Month 6", -180, "Falls twice on stairs", None),
            ("Month 12", 0, "Referred for gait assessment", None),
        ],
        "tests": [
            ("Vitamin B12", "Low-normal with raised methylmalonic acid", "confirmatory"),
            ("HbA1c", "At target", None),
            ("Vibration sense", "Reduced at the toes", None),
        ],
        "observations": ["Long-standing vegetarian diet is a second risk factor"],
        "obvious": [
            _obvious("Diabetic neuropathy", "Twelve years of diabetes explains distal "
                     "sensory loss.", "plausible"),
            _obvious("Age-related balance decline", "Age 67 with knee osteoarthritis.",
                     "possible", 2),
        ],
        "final_diagnosis": "Vitamin B12 deficiency with dorsal column dysfunction",
        "root": root_cause(
            "Long-term metformin plus a vegetarian diet causing functional B12 deficiency",
            status="confirmed",
            rationale="Raised methylmalonic acid with low-normal B12 is functional "
            "deficiency; imbalance points to dorsal column involvement, not just "
            "small-fibre neuropathy.",
            evidence_for=["Raised methylmalonic acid", "Twelve years of metformin",
                          "Vegetarian diet", "Proprioceptive-pattern unsteadiness"],
            evidence_against=["Diabetes may coexist as a contributor"],
            alternatives_considered=["Diabetic neuropathy", "Age-related balance decline"],
        ),
        "evidence_for": ["Imbalance rather than pain suggests dorsal columns"],
        "evidence_against": ["B12 was low-normal, easy to dismiss"],
        "contradictions": ["Diabetic neuropathy rarely causes marked imbalance early"],
        "missing": ["Homocysteine", "Dietary B12 intake record"],
        "reasoning": "Synthetic teaching logic: the obvious chronic disease is present and "
        "wrong. The discriminating clue is the pattern of the deficit, not its severity.",
    },
    # 5. statin myopathy --------------------------------------------------
    {
        "slug": "statin-myalgia",
        "profile": {"age": 55.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Proximal muscle aching for two months", "Difficulty rising from a chair"],
        "history": ["Hyperlipidaemia", "No thyroid disease"],
        "medications": ["Simvastatin 40 mg nightly, started three months ago",
                        "Verapamil 120 mg daily"],
        "lifestyle": ["Runs three times weekly", "One to two beers weekly"],
        "environment": ["No recent travel, no unusual exertion"],
        "timeline": [("Month 0", -90, "Simvastatin started", None),
                     ("Month 1", -60, "Muscle aching begins", None),
                     ("Month 3", 0, "Cannot climb stairs without help", None)],
        "tests": [("Creatine kinase", "Mildly elevated", None),
                  ("Thyroid function", "Normal", None)],
        "observations": ["Verapamil inhibits simvastatin metabolism"],
        "obvious": [
            _obvious("Overuse injury from running", "Regular runner with proximal aches.",
                     "possible"),
            _obvious("Polymyalgia rheumatica", "Proximal aching in a man over 50.",
                     "possible", 2),
        ],
        "final_diagnosis": "Statin-associated muscle symptoms",
        "root": root_cause(
            "Simvastatin toxicity potentiated by verapamil",
            status="confirmed",
            rationale="Synthetic scenario resolves with statin withdrawal.",
            evidence_for=["Onset after starting the drug", "Verapamil interaction",
                          "Symptom resolution after withdrawal (as described)"],
            evidence_against=["Mildly raised CK is non-specific"],
            alternatives_considered=["Overuse injury", "Polymyalgia rheumatica"],
        ),
        "evidence_for": ["Proximal pattern with a plausible drug interaction"],
        "evidence_against": ["Runner, so exertion is a competing explanation"],
        "contradictions": ["CK elevation is mild despite marked weakness"],
        "missing": ["Inflammatory markers to exclude polymyalgia"],
        "reasoning": "Synthetic teaching logic: an interaction rather than the drug alone "
        "explains the severity.",
    },
    # 6. PPI hypomagnesaemia ---------------------------------------------
    {
        "slug": "ppi-hypomagnesaemia",
        "profile": {"age": 72.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Palpitations", "Muscle cramps", "Episodic confusion"],
        "history": ["Barrett oesophagus", "Hypertension"],
        "medications": ["Omeprazole 40 mg daily for six years", "Hydrochlorothiazide 25 mg daily"],
        "lifestyle": ["Non-smoker", "Rare alcohol"],
        "environment": ["Lives at home with family"],
        "timeline": [("Year 1", -365, "Cramps attributed to diuretic", None),
                     ("Week 1", -7, "Palpitations with dizziness", None),
                     ("Day 0", 0, "Attends emergency department", None)],
        "tests": [("Serum magnesium", "Low", "confirmatory"),
                  ("ECG", "Prolonged QT with runs of ectopy", None)],
        "observations": ["Two drugs that both lower magnesium"],
        "obvious": [
            _obvious("Diuretic-induced hypokalaemia", "Thiazide use with cramps and "
                     "palpitations.", "plausible"),
            _obvious("Anxiety", "Episodic palpitations with dizziness.", "possible", 2),
        ],
        "final_diagnosis": "Hypomagnesaemia with QT prolongation",
        "root": root_cause(
            "Chronic proton-pump inhibitor use combined with a thiazide diuretic",
            status="confirmed",
            rationale="Synthetic scenario describes magnesium and QT normalising after "
            "PPI withdrawal.",
            evidence_for=["Low magnesium", "QT prolongation", "Two magnesium-lowering drugs"],
            evidence_against=["Potassium was also low, so an isolated culprit is unclear"],
            alternatives_considered=["Diuretic-induced hypokalaemia", "Anxiety"],
        ),
        "evidence_for": ["Correcting potassium alone did not resolve symptoms"],
        "evidence_against": ["Both drugs contribute"],
        "contradictions": ["Heart rhythm disturbance with a reassuring cardiac history"],
        "missing": ["Parathyroid hormone", "24-hour urinary magnesium"],
        "reasoning": "Synthetic teaching logic: long-term 'benign' medication becomes part "
        "of the differential only when electrolytes are checked.",
    },
    # 7. occupational solvent exposure -----------------------------------
    {
        "slug": "solvent-exposure-painter",
        "profile": {"age": 46.0, "age_unit": "years", "sex": "male",
                    "occupation": "industrial painter"},
        "symptoms": ["Headache most afternoons", "Irritability and poor concentration",
                     "Dizziness in enclosed spaces"],
        "history": ["No migraine history", "No head injury"],
        "medications": ["Occasional paracetamol"],
        "lifestyle": ["Non-smoker", "Moderate alcohol on Fridays"],
        "environment": [
            "Sprays two-component paints in a booth with extraction that is often off",
            "No respiratory protection while mixing solvents",
            "Symptoms improve at weekends and on holiday",
        ],
        "timeline": [
            ("Week 1", -21, "Booth extraction broken, work continues", None),
            ("Week 2", -14, "Daily afternoon headaches begin", None),
            ("Week 3", -7, "Concentration problems noticed by colleagues", None),
            ("Week 4", 0, "Presents to occupational health", None),
        ],
        "tests": [("Neurological examination", "Normal", None),
                  ("Brain MRI", "Normal", None)],
        "observations": ["Symptom-free for two weeks of annual leave"],
        "obvious": [
            _obvious("Tension-type headache", "Daily afternoon headaches in a stressed "
                     "worker.", "plausible"),
            _obvious("Migraine", "Recurrent headaches with irritability.", "possible", 2),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            "Occupational solvent exposure",
            status="suspected",
            rationale="Weekend and holiday resolution plus a documented extraction failure "
            "make an exposure cause probable, but no biological monitoring exists in the "
            "scenario.",
            evidence_for=["Symptoms resolve away from work", "Documented ventilation failure",
                          "Normal MRI argues against structural causes"],
            evidence_against=["No air sampling or urinary metabolites"],
            alternatives_considered=["Tension-type headache", "Migraine"],
        ),
        "evidence_for": ["Temporal pattern tracks exposure"],
        "evidence_against": ["No biological monitoring"],
        "contradictions": ["Normal examination and imaging despite clear functional symptoms"],
        "missing": ["Workplace air sampling", "Urinary solvent metabolites",
                    "Baseline before exposure"],
        "reasoning": "Synthetic teaching logic: the occupational pattern is the evidence. "
        "Without biomonitoring the cause stays suspected, not confirmed.",
    },
    # 8. baker's asthma ---------------------------------------------------
    {
        "slug": "bakers-asthma",
        "profile": {"age": 29.0, "age_unit": "years", "sex": "female", "occupation": "baker"},
        "symptoms": ["Wheeze and chest tightness on night shifts",
                     "Rhinitis after flour dust exposure", "Cough improving on days off"],
        "history": ["No childhood asthma", "Eczema as a child"],
        "medications": ["Salbutamol inhaler as needed, started last month"],
        "lifestyle": ["Non-smoker", "Runs outdoors twice weekly, no symptoms when running"],
        "environment": ["Small bakery with flour dust during night shifts",
                        "No local exhaust on the mixing line"],
        "timeline": [
            ("Month 1", -120, "Night-shift rota begins", None),
            ("Month 2", -90, "Rhinitis and cough appear", None),
            ("Month 3", -30, "Wheeze on most night shifts", None),
            ("Day 0", 0, "Symptoms eased after five days off", None),
        ],
        "tests": [("Spirometry", "Reversible airflow obstruction", None),
                  ("Peak flow diary", "Diurnal variation worse on work days", None)],
        "observations": ["Symptoms are absent on holiday"],
        "obvious": [
            _obvious("Adult-onset asthma", "Reversible obstruction with wheeze.",
                     "plausible"),
            _obvious("Allergic rhinitis", "Rhinitis after dust exposure.", "possible", 2),
        ],
        "final_diagnosis": "Occupational asthma",
        "root": root_cause(
            "Flour-dust sensitisation in a bakery",
            status="suspected",
            rationale="Work-related peak-flow pattern plus reversibility is characteristic, "
            "but specific sensitisation testing is not present in the scenario.",
            evidence_for=["Worse on work days", "Reversible obstruction", "Rhinitis follows "
                          "the same exposure pattern"],
            evidence_against=["No specific IgE or challenge test"],
            alternatives_considered=["Adult-onset asthma", "Allergic rhinitis"],
        ),
        "evidence_for": ["Peak flow variation tracks the rota, not the season"],
        "evidence_against": ["Running causes no symptoms, arguing against exercise-induced asthma"],
        "contradictions": ["Athletic tolerance contradicts generalised bronchial hyperresponsiveness"],
        "missing": ["Specific IgE to flour allergens", "Serial peak flow with rota dates"],
        "reasoning": "Synthetic teaching logic: reversible obstruction is the obvious answer; "
        "the exposure pattern identifies the occupational root cause.",
    },
    # 9. mould in the home ------------------------------------------------
    {
        "slug": "household-mould",
        "profile": {"age": 34.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Persistent dry cough for three months", "Itchy eyes and sneezing",
                     "Worse at night"],
        "history": ["No asthma", "Seasonal hay fever as a teenager"],
        "medications": ["Cetirizine as needed"],
        "lifestyle": ["Non-smoker", "Works from home"],
        "environment": [
            "Moved into a basement flat eight months ago",
            "Visible black mould around the bedroom window",
            "Damp patch behind a wardrobe",
        ],
        "timeline": [
            ("Month 0", -240, "Moves into basement flat", None),
            ("Month 5", -90, "Cough begins", None),
            ("Month 8", 0, "Symptoms improve during a two-week trip away", None),
        ],
        "tests": [("Spirometry", "Normal", None), ("Chest radiograph", "Normal", None)],
        "observations": ["Partner has milder symptoms in the same flat"],
        "obvious": [
            _obvious("Allergic rhinitis", "Sneezing and itchy eyes in a hay-fever sufferer.",
                     "plausible"),
            _obvious("Post-viral cough", "Persistent dry cough after a winter illness.",
                     "possible", 2),
        ],
        "final_diagnosis": "Indoor mould-related respiratory irritation",
        "root": root_cause(
            "Damp housing with visible mould growth",
            status="suspected",
            rationale="Symptom resolution away from the flat plus a symptomatic cohabitant "
            "is strong circumstantial evidence; no environmental sampling exists.",
            evidence_for=["Improvement away from home", "Affected cohabitant",
                          "Visible mould and damp"],
            evidence_against=["No air or surface sampling"],
            alternatives_considered=["Allergic rhinitis", "Post-viral cough"],
        ),
        "evidence_for": ["Household clustering"],
        "evidence_against": ["Hay fever history muddies attribution"],
        "contradictions": ["Normal spirometry despite three months of cough"],
        "missing": ["Mould spore sampling", "IgE to mould allergens", "Humidity readings"],
        "reasoning": "Synthetic teaching logic: home environment is the discriminator, and "
        "the cohabitant is the key corroborating clue.",
    },
    # 10. carbon monoxide ------------------------------------------------
    {
        "slug": "carbon-monoxide-boiler",
        "profile": {"age": 38.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Headache every evening", "Nausea", "Drowsiness",
                     "Symptoms ease outdoors"],
        "history": ["Migraine as a teenager", "No hypertension"],
        "medications": ["Combined oral contraceptive"],
        "lifestyle": ["Non-smoker", "Works from home"],
        "environment": ["Old gas boiler, last serviced four years ago",
                        "New double glazing installed last winter",
                        "No carbon monoxide alarm"],
        "timeline": [
            ("Week 1", -21, "Heating switched on for the season", None),
            ("Week 2", -14, "Evening headaches begin", None),
            ("Week 3", -7, "Partner also reports headaches", None),
            ("Day 0", 0, "Both feel better after a weekend away", None),
        ],
        "tests": [
            ("Pulse oximetry", "Normal saturation", "misleading"),
            ("Carboxyhaemoglobin", "Elevated", "confirmatory"),
            ("Boiler inspection", "Incomplete combustion found", None),
        ],
        "observations": ["Wearable device recorded normal oxygen saturation throughout"],
        "obvious": [
            _obvious("Migraine", "Recurrent evening headaches in a previous migraine sufferer.",
                     "plausible"),
            _obvious("Tension headache", "Evening headaches after screen work.",
                     "possible", 2),
        ],
        "final_diagnosis": "Carbon monoxide poisoning",
        "root": root_cause(
            "Incomplete combustion from an unserviced gas boiler in a draught-proofed flat",
            status="confirmed",
            rationale="Elevated carboxyhaemoglobin with a defective boiler and two "
            "symptomatic occupants.",
            evidence_for=["Elevated carboxyhaemoglobin", "Boiler fault confirmed",
                          "Partner affected", "Symptoms resolve away from home"],
            evidence_against=["Normal pulse oximetry is a known false reassurance"],
            alternatives_considered=["Migraine", "Tension headache"],
        ),
        "evidence_for": ["Household clustering with evening onset"],
        "evidence_against": ["Pulse oximetry was normal"],
        "contradictions": [
            "Wearable oxygen saturation stayed normal while carboxyhaemoglobin was raised",
        ],
        "missing": ["Second measurement after removal from exposure",
                    "Paediatric assessment if children present"],
        "reasoning": "Synthetic teaching logic: pulse oximetry cannot distinguish "
        "carboxyhaemoglobin, so a reassuring wearable reading is actively misleading.",
    },
    # 11. wearable contradiction -----------------------------------------
    {
        "slug": "wearable-afib-anxiety",
        "profile": {"age": 44.0, "age_unit": "years", "sex": "male", "occupation": "analyst"},
        "symptoms": ["Episodes of racing heart lasting minutes", "Anticipatory anxiety",
                     "Poor sleep"],
        "history": ["No known heart disease", "Anxiety treated five years ago"],
        "medications": ["None regular"],
        "lifestyle": ["Four espressos daily", "Energy drink most afternoons",
                      "Sedentary", "Alcohol three nights a week"],
        "environment": ["High-pressure desk job, night-time on-call rotation"],
        "timeline": [
            ("Week 1", -21, "Wearable flags irregular rhythm twice", None),
            ("Week 2", -14, "Episodes increase after starting a new project", None),
            ("Week 3", 0, "Presents with a wearable report showing irregular rhythm", None),
        ],
        "tests": [
            ("12-lead ECG", "Sinus rhythm with frequent premature atrial contractions", None),
            ("Ambulatory ECG", "No atrial fibrillation over 48 hours", "discordant"),
            ("Thyroid function", "Normal", None),
        ],
        "observations": [
            "Wearable flagged irregular rhythm, but ambulatory ECG did not confirm it",
            "Episodes cluster after caffeine and poor sleep",
        ],
        "obvious": [
            _obvious("Atrial fibrillation", "Wearable flagged irregular rhythm and the "
                     "patient reports palpitations.", "plausible"),
            _obvious("Panic disorder", "Anticipatory anxiety and previous anxiety history.",
                     "possible", 2),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            "Caffeine and sleep deprivation driving frequent premature atrial contractions",
            status="unconfirmed",
            rationale="The ambulatory recording does not confirm the wearable's rhythm "
            "label, and the caffeine/sleep pattern is plausible but not tested.",
            evidence_for=["Episodes follow caffeine and short sleep", "Premature atrial "
                          "contractions on ECG"],
            evidence_against=["No structured reduction trial", "Anxiety may amplify symptoms"],
            alternatives_considered=["Atrial fibrillation", "Panic disorder"],
        ),
        "evidence_for": ["Temporal clustering with stimulants and sleep loss"],
        "evidence_against": ["Anxiety is a competing and overlapping explanation"],
        "contradictions": [
            "Wearable reported irregular rhythm; 48-hour ambulatory ECG did not confirm it",
        ],
        "missing": ["Longer rhythm monitoring", "Structured caffeine withdrawal trial",
                    "Sleep study"],
        "reasoning": "Synthetic teaching logic: a consumer device is a prompt for "
        "investigation, not a diagnosis. The two data sources disagree and the "
        "disagreement is the finding.",
    },
    # 12. contradictory activity data ------------------------------------
    {
        "slug": "pedometer-contradiction",
        "profile": {"age": 51.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Weight gain of 6 kg in a year", "Daytime sleepiness",
                     "Early-morning headaches"],
        "history": ["No diabetes", "No thyroid disease"],
        "medications": ["None regular"],
        "lifestyle": ["Reports 12,000 steps daily", "Wearable logs 3,000 steps daily",
                      "Sleeps five hours, snores loudly"],
        "environment": ["Lives in a walkable city, works in an office"],
        "timeline": [
            ("Month 0", -365, "Weight gain begins", None),
            ("Month 6", -180, "Snoring noticed by partner", None),
            ("Month 12", 0, "Presents about weight gain and sleepiness", None),
        ],
        "tests": [("Sleep study", "Apnoea-hypopnoea index 42 per hour, oxygen desaturations to 78%",
                   "confirmatory"),
                  ("Thyroid function", "Normal", None)],
        "observations": [
            "Patient's reported step count does not match her own device data",
            "The discrepancy is explained by the device being carried in a bag",
        ],
        "obvious": [
            _obvious("Sedentary lifestyle", "Weight gain with reported low activity on the "
                     "device.", "plausible"),
            _obvious("Hypothyroidism", "Weight gain, fatigue and sleepiness.", "possible", 2),
        ],
        "final_diagnosis": "Obstructive sleep apnoea",
        "root": root_cause(
            "Untreated obstructive sleep apnoea driving fatigue and weight gain",
            status="confirmed",
            rationale="Sleep study confirms severe apnoea; thyroid function is normal.",
            evidence_for=["Severe apnoea on sleep study", "Loud snoring reported by partner",
                          "Morning headaches"],
            evidence_against=["Activity data was internally inconsistent"],
            alternatives_considered=["Sedentary lifestyle", "Hypothyroidism"],
        ),
        "evidence_for": ["Morning headaches and witnessed snoring"],
        "evidence_against": ["Reported and recorded activity disagree"],
        "contradictions": ["Patient reports 12,000 steps; the device logged 3,000"],
        "missing": ["Diet history", "Body composition measurement"],
        "reasoning": "Synthetic teaching logic: contradictory patient and device data must "
        "be resolved before it is used as evidence. Here the contradiction had a mundane "
        "explanation and the real cause was sleep-disordered breathing.",
    },
    # 13. shift work and insomnia ----------------------------------------
    {
        "slug": "shift-work-insomnia",
        "profile": {"age": 33.0, "age_unit": "years", "sex": "female", "occupation": "nurse"},
        "symptoms": ["Difficulty falling asleep on days off", "Daytime fatigue",
                     "Irritability"],
        "history": ["No depression diagnosis", "No sleep apnoea symptoms"],
        "medications": ["Melatonin occasionally"],
        "lifestyle": ["Rotating day/night shifts for four years", "Caffeine at 22:00",
                      "Exercises at midnight after shifts"],
        "environment": ["Bedroom faces a bright streetlight, no blackout curtains"],
        "timeline": [
            ("Week 1", -21, "Four consecutive night shifts", None),
            ("Week 2", -14, "Sleeps only four hours on days off", None),
            ("Week 3", 0, "Asks for a sleep aid", None),
        ],
        "tests": [("Sleep diary", "Irregular sleep-wake pattern", None),
                  ("Epworth sleepiness scale", "Moderately raised", None)],
        "observations": ["No primary insomnia features before shift work began"],
        "obvious": [
            _obvious("Primary insomnia", "Chronic difficulty falling asleep.",
                     "plausible"),
            _obvious("Depression", "Fatigue and irritability.", "possible", 2),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            "Circadian misalignment from rotating shifts plus evening caffeine and light exposure",
            status="suspected",
            rationale="Pattern is consistent with shift-work disorder, but no actigraphy or "
            "structured intervention trial is available.",
            evidence_for=["Onset with shift work", "Evening caffeine", "Light-exposed bedroom"],
            evidence_against=["No actigraphy", "No intervention trial"],
            alternatives_considered=["Primary insomnia", "Depression"],
        ),
        "evidence_for": ["Sleep pattern tracks the rota"],
        "evidence_against": ["Mood symptoms could be primary"],
        "contradictions": ["Sleeps well after night shifts but poorly on days off"],
        "missing": ["Actigraphy", "Depression screening score", "Blackout trial"],
        "reasoning": "Synthetic teaching logic: prescribing a hypnotic would treat the "
        "symptom and miss the schedule-driven cause.",
    },
    # 14. dehydration and vocal strain -----------------------------------
    {
        "slug": "alcohol-dehydration-vocal-strain",
        "profile": {"age": 27.0, "age_unit": "years", "sex": "male", "occupation": "singer"},
        "symptoms": ["Hoarse voice for five days", "Dry throat", "Mild headache",
                     "Dark urine"],
        "history": ["No reflux", "No smoking"],
        "medications": ["None"],
        "lifestyle": [
            "Sang a three-hour set on Friday and Saturday nights",
            "Drank spirits late into the night on both evenings",
            "Slept four hours per night over the weekend",
            "No water during performances",
        ],
        "environment": ["Smoke-filled venue", "Air-conditioned dressing room"],
        "timeline": [
            ("Day 1 (Fri)", -5, "Three-hour performance, alcohol afterwards", "no water intake"),
            ("Day 2 (Sat)", -4, "Second performance with a sore throat", None),
            ("Day 3 (Sun)", -3, "Hoarseness and dry cough begin", None),
            ("Day 5 (Tue)", -1, "Voice still rough, dark urine noted", None),
            ("Day 6 (Wed)", 0, "Presents worried about permanent voice damage", None),
        ],
        "tests": [("Flexible laryngoscopy", "Bilateral vocal fold oedema, no lesion", None),
                  ("Urine specific gravity", "High", "consistent with dehydration")],
        "observations": ["Weekend pattern of late alcohol, poor sleep and heavy voice use"],
        "obvious": [
            _obvious("Acute laryngitis", "Hoarseness after heavy voice use.", "plausible"),
            _obvious("Vocal cord nodule", "Professional singer with persistent hoarseness.",
                     "possible", 2),
        ],
        "final_diagnosis": "Acute vocal fold oedema from phonotrauma and dehydration",
        "root": root_cause(
            "Late-night alcohol, dehydration and sustained vocal strain",
            status="confirmed",
            rationale="Laryngoscopy shows oedema without a lesion, and urine "
            "concentration supports dehydration; the scenario describes resolution after "
            "voice rest and rehydration.",
            evidence_for=["Oedema without lesion", "High urine specific gravity",
                          "Clear three-day exposure window"],
            evidence_against=["Smoke exposure also irritates the folds"],
            alternatives_considered=["Acute laryngitis", "Vocal cord nodule"],
        ),
        "evidence_for": ["Timeline of three nights of strain and alcohol"],
        "evidence_against": ["Venue smoke is a co-contributor"],
        "contradictions": ["Symptoms sound infective but there is no fever or systemic illness"],
        "missing": ["Hydration status before the weekend", "Baseline voice assessment"],
        "reasoning": "Synthetic teaching logic: 'laryngitis' is the label people reach for, "
        "but the reversible mechanical and hydration causes are identifiable from the "
        "weekly timeline.",
    },
    # 15. misleading: hypothyroidism vs depression -----------------------
    {
        "slug": "misleading-hypothyroid-depression",
        "profile": {"age": 49.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Low mood for eight months", "Cold intolerance", "Constipation",
                     "Weight gain", "Heavy menstrual bleeding"],
        "history": ["Postpartum depression twenty years ago", "No thyroid disease"],
        "medications": ["Sertraline 50 mg daily for six months"],
        "lifestyle": ["Non-smoker", "Little exercise", "Sleeps nine hours and still tired"],
        "environment": ["No recent stressors reported by the patient"],
        "timeline": [
            ("Month 0", -240, "Low mood begins, attributed to workload", None),
            ("Month 2", -180, "Sertraline started", None),
            ("Month 8", 0, "No improvement; asks about dose increase", None),
        ],
        "tests": [("TSH", "Markedly raised", "confirmatory"),
                  ("Free T4", "Low", None)],
        "observations": ["Patient is convinced this is a relapse of depression"],
        "obvious": [
            _obvious("Recurrent major depression", "Prior postpartum depression and "
                     "persistent low mood.", "plausible"),
            _obvious("Antidepressant non-response", "No improvement after six months of "
                     "sertraline.", "possible", 2),
        ],
        "final_diagnosis": "Primary hypothyroidism presenting as depression",
        "root": root_cause(
            "Untreated primary hypothyroidism",
            status="confirmed",
            rationale="Raised TSH with low free T4 plus cold intolerance, constipation and "
            "menorrhagia.",
            evidence_for=["Raised TSH with low free T4", "Cold intolerance", "Constipation",
                          "Menorrhagia"],
            evidence_against=["Prior depressive episode makes recurrence plausible"],
            alternatives_considered=["Recurrent major depression", "Antidepressant non-response"],
        ),
        "evidence_for": ["Physical features accompany the mood change"],
        "evidence_against": ["Mood symptoms are the patient's main complaint"],
        "contradictions": ["Sleeping nine hours contradicts classic insomnia of depression"],
        "missing": ["Thyroid peroxidase antibodies", "Full blood count"],
        "reasoning": "Synthetic teaching logic: the psychiatric history is real and "
        "distracting. Somatic features that do not fit depression are the discriminator.",
    },
    # 16. misleading: cardiac vs reflux ----------------------------------
    {
        "slug": "misleading-cardiac-vs-reflux",
        "profile": {"age": 56.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Chest burning after meals", "Exertional tightness",
                     "Symptoms relieved by rest"],
        "history": ["Hypertension", "Smoker for thirty years"],
        "medications": ["Amlodipine 10 mg daily", "Antacid as needed"],
        "lifestyle": ["Smokes twenty cigarettes daily", "High-fat diet", "Sedentary"],
        "environment": ["No occupational exposure"],
        "timeline": [
            ("Week 1", -21, "Exertional tightness during stairs", None),
            ("Week 2", -14, "Tightness after large meals too", None),
            ("Week 3", 0, "Presents with 'heartburn and a bit of angina'", None),
        ],
        "tests": [("Resting ECG", "Normal", "misleading"),
                  ("Troponin", "Normal", "misleading"),
                  ("Exercise stress test", "Inducible ischaemia", "confirmatory")],
        "observations": ["Patient and clinician both anchored on reflux"],
        "obvious": [
            _obvious("Gastro-oesophageal reflux", "Post-prandial burning with antacid use.",
                     "plausible"),
            _obvious("Musculoskeletal chest pain", "Exertional tightness with normal "
                     "resting ECG.", "possible", 2),
        ],
        "final_diagnosis": "Stable angina with reflux as a coexisting condition",
        "root": root_cause(
            "Atherosclerotic coronary disease",
            status="confirmed",
            rationale="Inducible ischaemia on stress testing in a smoker with exertional "
            "reproducible symptoms.",
            evidence_for=["Inducible ischaemia", "Exertional pattern relieved by rest",
                          "Heavy smoking history"],
            evidence_against=["Post-prandial burning genuinely fits reflux"],
            alternatives_considered=["Gastro-oesophageal reflux", "Musculoskeletal chest pain"],
        ),
        "evidence_for": ["Reproducible exertional threshold"],
        "evidence_against": ["Normal resting ECG and troponin"],
        "contradictions": ["Two conditions coexist, so symptom relief with antacid is not "
                          "evidence against ischaemia"],
        "missing": ["Coronary angiography", "Lipid profile"],
        "reasoning": "Synthetic teaching logic: a correct but incomplete diagnosis can mask "
        "a dangerous one. Relief from an antacid is not reassurance.",
    },
    # 17. obvious diagnosis is correct: UTI ------------------------------
    {
        "slug": "obvious-correct-uti",
        "profile": {"age": 24.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Dysuria for two days", "Urinary frequency", "Suprapubic discomfort"],
        "history": ["One previous urinary tract infection"],
        "medications": ["Combined oral contraceptive"],
        "lifestyle": ["Non-smoker", "Adequate fluid intake"],
        "environment": ["No travel"],
        "timeline": [("Day 1", -2, "Dysuria begins", None),
                     ("Day 3", 0, "Presents to clinic", None)],
        "tests": [("Urine dipstick", "Positive nitrite and leucocyte esterase", None),
                  ("Urine culture", "Escherichia coli, sensitive to first-line agents", None)],
        "observations": ["No vaginal discharge, no fever, no flank pain"],
        "obvious": [_obvious("Uncomplicated urinary tract infection",
                             "Dysuria, frequency and a positive dipstick.", "plausible")],
        "final_diagnosis": "Uncomplicated urinary tract infection",
        "root": root_cause(
            "Uncomplicated urinary tract infection",
            status="confirmed",
            rationale="Included deliberately: the obvious diagnosis is correct. Not every "
            "case hides a root cause.",
            evidence_for=["Positive nitrite and leucocyte esterase", "Positive culture"],
            evidence_against=["No systemic features, which is expected in uncomplicated disease"],
            alternatives_considered=[],
        ),
        "evidence_for": ["Classic symptom triad with confirmatory culture"],
        "evidence_against": [],
        "contradictions": [],
        "missing": [],
        "reasoning": "Synthetic teaching logic: control case. The model must be able to "
        "accept the obvious answer and must not manufacture a hidden cause.",
    },
    # 18. obvious correct: migraine --------------------------------------
    {
        "slug": "obvious-correct-migraine",
        "profile": {"age": 31.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Unilateral throbbing headache with photophobia",
                     "Nausea", "Aura with flashing lights before onset"],
        "history": ["Similar episodes since her teens", "Mother has migraine"],
        "medications": ["Ibuprofen as needed"],
        "lifestyle": ["Irregular meals", "Poor sleep before attacks"],
        "environment": ["Bright office lighting"],
        "timeline": [("Day 1", -1, "Aura then headache after a skipped meal", None),
                     ("Day 2", 0, "Presents for a sick note", None)],
        "tests": [("Neurological examination", "Normal", None)],
        "observations": ["Identical episodes for fifteen years"],
        "obvious": [_obvious("Migraine with aura", "Recurrent stereotyped attacks with an "
                             "identical pattern for fifteen years.", "plausible")],
        "final_diagnosis": "Migraine with aura",
        "root": root_cause(
            "Migraine with aura",
            status="confirmed",
            rationale="Included deliberately as a second control case where the obvious "
            "diagnosis is correct.",
            evidence_for=["Stereotyped aura", "Family history", "Normal examination"],
            evidence_against=["No imaging, which is appropriate for a stable pattern"],
            alternatives_considered=[],
        ),
        "evidence_for": ["Long stable stereotyped history"],
        "evidence_against": [],
        "contradictions": [],
        "missing": [],
        "reasoning": "Synthetic teaching logic: control case, no hidden cause exists.",
    },
    # 19. heat and dehydration in an older adult -------------------------
    {
        "slug": "heat-dehydration-confusion",
        "profile": {"age": 82.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["New confusion over two days", "Dry mouth", "Reduced urine output",
                     "Dizziness on standing"],
        "history": ["Hypertension", "Mild cognitive impairment"],
        "medications": ["Hydrochlorothiazide 25 mg daily", "Donepezil 10 mg daily"],
        "lifestyle": ["Lives alone", "Drinks little because of fear of incontinence"],
        "environment": ["Heatwave, no air conditioning", "Top-floor flat, south facing"],
        "timeline": [("Day 1", -2, "Heatwave begins, patient stops drinking fluids", None),
                     ("Day 2", -1, "Daughter notices confusion", None),
                     ("Day 3", 0, "Brought to clinic", None)],
        "tests": [("Serum sodium", "Raised", None), ("Creatinine", "Raised", None),
                  ("Urinalysis", "Concentrated, no infection", None)],
        "observations": ["Symptoms follow a three-day heatwave"],
        "obvious": [
            _obvious("Urinary tract infection", "Acute confusion in an older adult.",
                     "plausible"),
            _obvious("Progressive dementia", "Known cognitive impairment.", "possible", 2),
        ],
        "final_diagnosis": "Hypertonic dehydration with acute confusion",
        "root": root_cause(
            "Heat exposure, self-restricted fluid intake and a thiazide diuretic",
            status="confirmed",
            rationale="Hypernatraemia and raised creatinine with concentrated urine and no "
            "infection, resolving with rehydration in the scenario.",
            evidence_for=["Raised sodium", "Raised creatinine", "Heatwave timing",
                          "Thiazide use"],
            evidence_against=["Cognitive impairment makes assessment harder"],
            alternatives_considered=["Urinary tract infection", "Progressive dementia"],
        ),
        "evidence_for": ["Biochemical confirmation of dehydration"],
        "evidence_against": ["Confusion could be multifactorial"],
        "contradictions": ["Confusion without fever or infective urinalysis"],
        "missing": ["Baseline creatinine", "Medication review for sick-day rules"],
        "reasoning": "Synthetic teaching logic: delirium is frequently labelled as "
        "infection. Environmental exposure and iatrogenic fluid loss are actionable and "
        "were missed.",
    },
    # 20. heat stroke in a roofer ---------------------------------------
    {
        "slug": "roofer-rhabdomyolysis",
        "profile": {"age": 25.0, "age_unit": "years", "sex": "male", "occupation": "roofer"},
        "symptoms": ["Severe muscle pain after a hot day", "Dark cola-coloured urine",
                     "Nausea", "Weakness"],
        "history": ["No renal disease", "Uses no regular medication"],
        "medications": ["None"],
        "lifestyle": ["Works long hours outdoors", "Drinks energy drinks, little water",
                      "Does not use sun protection"],
        "environment": ["Roofing in 38 C heat with no shade", "Black roofing membrane"],
        "timeline": [("Day 1", -2, "Ten hours on a black roof at 38 C", None),
                     ("Day 1 eve", -1, "Muscle cramps treated with more energy drinks", None),
                     ("Day 2", 0, "Dark urine and severe myalgia; presents", None)],
        "tests": [("Creatine kinase", "Markedly elevated", "confirmatory"),
                  ("Creatinine", "Rising", None),
                  ("Urine dipstick", "Blood positive without red cells", None)],
        "observations": ["Urine dipstick is blood positive but microscopy shows no red cells"],
        "obvious": [
            _obvious("Heat exhaustion", "Heavy exertion in extreme heat.", "plausible"),
            _obvious("Viral myositis", "Diffuse myalgia and malaise.", "possible", 2),
        ],
        "final_diagnosis": "Exertional rhabdomyolysis with early acute kidney injury",
        "root": root_cause(
            "Sustained exertional heat exposure with inadequate hydration",
            status="confirmed",
            rationale="Markedly elevated creatine kinase with pigmenturia and rising "
            "creatinine after documented heat exposure.",
            evidence_for=["Markedly elevated creatine kinase", "Dipstick blood without red "
                          "cells", "Rising creatinine", "Documented heat exposure"],
            evidence_against=["Energy drink caffeine may worsen dehydration"],
            alternatives_considered=["Heat exhaustion", "Viral myositis"],
        ),
        "evidence_for": ["Pigmenturia with a matching exposure"],
        "evidence_against": ["No baseline creatine kinase"],
        "contradictions": ["Dipstick 'blood' with no red cells would mislead a quick read"],
        "missing": ["Baseline renal function", "Urine output monitoring"],
        "reasoning": "Synthetic teaching logic: the dipstick contradiction is the clue that "
        "the pigment is myoglobin, not blood.",
    },
    # 21. pesticide exposure --------------------------------------------
    {
        "slug": "pesticide-cholinesterase",
        "profile": {"age": 57.0, "age_unit": "years", "sex": "male", "occupation": "gardener"},
        "symptoms": ["Cramping abdominal pain", "Sweating", "Blurred vision",
                     "Muscle twitching", "Diarrhoea"],
        "history": ["No cardiac disease", "No diabetes"],
        "medications": ["None"],
        "lifestyle": ["Works with plants daily"],
        "environment": ["Sprayed an organophosphate insecticide without gloves in a "
                        "closed greenhouse for four hours"],
        "timeline": [("Day 1", -3, "Sprayed insecticide in a sealed greenhouse", "no PPE"),
                     ("Day 1 eve", -2, "Nausea and sweating begin", None),
                     ("Day 2", -1, "Diarrhoea and twitching", None),
                     ("Day 3", 0, "Presents with colic and blurred vision", None)],
        "tests": [("Red cell cholinesterase", "Reduced", "confirmatory"),
                  ("Heart rate", "Bradycardic", None),
                  ("Pupils", "Constricted", None)],
        "observations": ["Clothing was contaminated and not removed until the next day"],
        "obvious": [
            _obvious("Acute gastroenteritis", "Cramping, diarrhoea and sweating.",
                     "plausible"),
            _obvious("Food poisoning", "Abdominal cramps with a plausible meal history.",
                     "possible", 2),
        ],
        "final_diagnosis": "Organophosphate toxicity",
        "root": root_cause(
            "Dermal and inhalational organophosphate exposure in an unventilated greenhouse",
            status="confirmed",
            rationale="Reduced red cell cholinesterase with miosis, bradycardia and "
            "fasciculations in a documented exposure.",
            evidence_for=["Reduced cholinesterase", "Miosis", "Bradycardia",
                          "Fasciculations", "Documented spray exposure"],
            evidence_against=["Gastrointestinal symptoms alone are non-specific"],
            alternatives_considered=["Acute gastroenteritis", "Food poisoning"],
        ),
        "evidence_for": ["Cholinergic toxidrome plus a matching exposure"],
        "evidence_against": ["No baseline cholinesterase"],
        "contradictions": ["Diarrhoea suggests infection while bradycardia and miosis do not"],
        "missing": ["Baseline cholinesterase", "Assessment of colleagues exposed"],
        "reasoning": "Synthetic teaching logic: the toxidrome is only visible when the "
        "exposure history is taken.",
    },
    # 22. long-flight DVT ------------------------------------------------
    {
        "slug": "long-flight-dvt",
        "profile": {"age": 45.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Left calf swelling and pain for three days", "Warmth over the calf"],
        "history": ["No previous thrombosis", "No known thrombophilia"],
        "medications": ["Combined oral contraceptive"],
        "lifestyle": ["Sedentary desk job"],
        "environment": ["Two long-haul flights in the past ten days, window seat, no mobilisation"],
        "timeline": [("Day 1", -10, "Fourteen-hour flight, window seat", None),
                     ("Day 8", -3, "Calf swelling begins", None),
                     ("Day 11", 0, "Presents with a painful swollen calf", None)],
        "tests": [("Venous ultrasound", "Occlusive thrombus in the popliteal vein",
                   "confirmatory"),
                  ("D-dimer", "Elevated", None)],
        "observations": ["Calf circumference 3 cm greater than the other side"],
        "obvious": [
            _obvious("Muscle strain", "Unilateral calf pain after travel.",
                     "plausible"),
            _obvious("Cellulitis", "Warm swollen calf.", "possible", 2),
        ],
        "final_diagnosis": "Deep vein thrombosis provoked by immobility and oestrogen",
        "root": root_cause(
            "Prolonged immobility during long-haul flights combined with oestrogen exposure",
            status="confirmed",
            rationale="Ultrasound confirms an occlusive popliteal thrombus with two "
            "recognised provoking factors.",
            evidence_for=["Confirmatory ultrasound", "Two long flights", "Combined oral "
                          "contraceptive"],
            evidence_against=["No thrombophilia screen yet"],
            alternatives_considered=["Muscle strain", "Cellulitis"],
        ),
        "evidence_for": ["Unilateral swelling with a 3 cm difference"],
        "evidence_against": ["No prior episodes"],
        "contradictions": ["Warmth suggests infection but there is no fever"],
        "missing": ["Thrombophilia screen", "Family history of thrombosis"],
        "reasoning": "Synthetic teaching logic: the environmental exposure is the "
        "provoking factor, and it is only found by asking about travel.",
    },
    # 23. missing information: adolescent abdominal pain -----------------
    {
        "slug": "missing-info-abdominal-pain",
        "profile": {"age": 16.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Recurrent lower abdominal pain for three months",
                     "Pain worse at school", "Normal appetite"],
        "history": ["No previous surgery", "Menstrual history not obtained"],
        "medications": ["None known"],
        "lifestyle": ["No smoking or alcohol reported by the parent"],
        "environment": ["Lives with both parents, no recent travel"],
        "timeline": [("Month 1", -90, "Pain begins", None),
                     ("Month 3", 0, "Attends with a parent; examined briefly", None)],
        "tests": [("Abdominal examination", "Mild lower abdominal tenderness", None),
                  ("Urine dipstick", "Normal", None)],
        "observations": [
            "Patient was seen with a parent present and did not answer questions directly",
            "No menstrual, sexual or mental-health history was obtained",
        ],
        "obvious": [
            _obvious("Irritable bowel syndrome", "Recurrent abdominal pain with normal "
                     "appetite and no red flags.", "plausible"),
            _obvious("Constipation", "Recurrent lower abdominal pain in a teenager.",
                     "possible", 2),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            None,
            status="none",
            rationale="Included deliberately: the history is incomplete, privacy was not "
            "secured and no confirmatory testing was done. A root cause cannot be "
            "identified from the available evidence.",
            evidence_for=["Recurrent pain with a school-related pattern"],
            evidence_against=["No red flags found, but the assessment was incomplete"],
            alternatives_considered=["Irritable bowel syndrome", "Constipation"],
        ),
        "evidence_for": ["Symptom pattern is temporally associated with school"],
        "evidence_against": ["Assessment was incomplete, so 'no red flags' is weak"],
        "contradictions": ["Pain severity does not match the mild examination findings"],
        "missing": [
            "Private menstrual history",
            "Sexual history obtained confidentially",
            "Mental-health and safeguarding screen",
            "Growth chart",
            "Coeliac serology",
        ],
        "reasoning": "Synthetic teaching logic: this is a deliberate 'insufficient evidence' "
        "case. The correct output is to name the missing information, not to guess.",
    },
    # 24. insufficient evidence: fatigue ---------------------------------
    {
        "slug": "insufficient-fatigue",
        "profile": {"age": 39.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Fatigue for four months", "Occasional headaches",
                     "Reduced exercise tolerance"],
        "history": ["No chronic disease", "No weight change"],
        "medications": ["None"],
        "lifestyle": ["Sleeps seven hours", "Moderate exercise", "Two coffees daily",
                      "Minimal alcohol"],
        "environment": ["Office job", "No recent travel", "No known exposures"],
        "timeline": [("Month 1", -120, "Fatigue begins", None),
                     ("Month 4", 0, "Full blood panel requested", None)],
        "tests": [("Full blood count", "Normal", None),
                  ("Thyroid function", "Normal", None),
                  ("HbA1c", "Normal", None),
                  ("Liver and renal panel", "Normal", None),
                  ("Vitamin B12 and folate", "Normal", None)],
        "observations": ["No specific pattern; symptoms are non-specific"],
        "obvious": [
            _obvious("Iron deficiency", "Fatigue with reduced exercise tolerance.",
                     "possible"),
            _obvious("Hypothyroidism", "Fatigue and headaches.", "possible", 2),
            _obvious("Sleep apnoea", "Reduced exercise tolerance and fatigue.",
                     "possible", 3),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            None,
            status="none",
            rationale="Included deliberately: common causes have been excluded and the "
            "remaining evidence is non-specific. Stating a root cause would be fabrication.",
            evidence_for=["Persistent fatigue with reduced exercise tolerance"],
            evidence_against=["All first-line investigations are normal"],
            alternatives_considered=["Iron deficiency", "Hypothyroidism", "Sleep apnoea"],
        ),
        "evidence_for": ["Symptoms are persistent and functionally limiting"],
        "evidence_against": ["No abnormal investigation to anchor a diagnosis"],
        "contradictions": ["Normal sleep duration yet marked fatigue"],
        "missing": [
            "Sleep study",
            "Depression and anxiety screen",
            "Occupational stress history",
            "Repeat bloods in six weeks",
        ],
        "reasoning": "Synthetic teaching logic: deliberate 'insufficient evidence' case. "
        "The target is the missing-information list, and the root cause stays 'none'.",
    },
    # 25. mercury from fish ---------------------------------------------
    {
        "slug": "mercury-fish-diet",
        "profile": {"age": 62.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Tremor in both hands", "Tingling around the mouth",
                     "Irritability", "Unsteady gait"],
        "history": ["No Parkinson disease", "No alcohol excess"],
        "medications": ["Amlodipine 5 mg daily"],
        "lifestyle": ["Eats large predatory fish four times a week for two years",
                      "Previously an occasional fish eater"],
        "environment": ["Retired, no occupational exposure"],
        "timeline": [("Year 1", -730, "Fish-heavy diet begins after a health article", None),
                     ("Year 2", -365, "Tremor noted by family", None),
                     ("Day 0", 0, "Presents with tremor and gait change", None)],
        "tests": [("Blood mercury", "Elevated", "confirmatory"),
                  ("Brain MRI", "Normal", None),
                  ("Neurological examination", "Postural tremor, wide-based gait", None)],
        "observations": ["Household members share the diet but only he is symptomatic"],
        "obvious": [
            _obvious("Essential tremor", "Bilateral postural tremor in an older adult.",
                     "plausible"),
            _obvious("Parkinson disease", "Tremor with gait change.", "possible", 2),
        ],
        "final_diagnosis": "Methylmercury neurotoxicity from dietary fish",
        "root": root_cause(
            "High dietary methylmercury intake from frequent predatory fish consumption",
            status="confirmed",
            rationale="Elevated blood mercury with a compatible neurological syndrome and "
            "normal imaging.",
            evidence_for=["Elevated blood mercury", "Distal paraesthesia", "Dietary history"],
            evidence_against=["Asymmetric findings would argue against a toxic cause"],
            alternatives_considered=["Essential tremor", "Parkinson disease"],
        ),
        "evidence_for": ["Perioral paraesthesia is atypical for the alternatives"],
        "evidence_against": ["Household members on the same diet are asymptomatic"],
        "contradictions": ["Bilateral tremor with normal imaging"],
        "missing": ["Hair mercury", "Detailed portion-size diet record"],
        "reasoning": "Synthetic teaching logic: dietary history is the only route to the "
        "diagnosis; every imaging study is normal.",
    },
    # 26. COPD misattributed to smoking ---------------------------------
    {
        "slug": "occupational-copd",
        "profile": {"age": 60.0, "age_unit": "years", "sex": "male", "occupation": "foundry worker"},
        "symptoms": ["Progressive breathlessness", "Chronic productive cough",
                     "Wheeze"],
        "history": ["Smoked ten pack-years, stopped ten years ago"],
        "medications": ["Salbutamol inhaler"],
        "lifestyle": ["Ex-smoker", "Minimal alcohol"],
        "environment": ["Thirty years of silica and metal-fume exposure in a foundry",
                        "Ventilation frequently inadequate"],
        "timeline": [("Year 1", -365, "Breathlessness on stairs", None),
                     ("Year 3", -1095, "Cough with daily sputum", None),
                     ("Day 0", 0, "Presents with worsening dyspnoea", None)],
        "tests": [("Spirometry", "Obstructive, limited reversibility", None),
                  ("Chest CT", "Emphysema plus upper-lobe fibrosis", "unexpected fibrosis"),
                  ("Transfer factor", "Disproportionately reduced", None)],
        "observations": ["Fibrosis is atypical for smoking alone"],
        "obvious": [
            _obvious("Smoking-related COPD", "Ex-smoker with obstructive spirometry.",
                     "plausible"),
            _obvious("Occupational asthma", "Workplace dust exposure with wheeze.",
                     "possible", 2),
        ],
        "final_diagnosis": None,
        "root": root_cause(
            "Occupational silica and fume exposure as an additional driver alongside "
            "smoking-related COPD",
            status="suspected",
            rationale="Upper-lobe fibrosis and a disproportionately low transfer factor "
            "suggest an occupational contribution, but no cumulative exposure measurement "
            "exists.",
            evidence_for=["Upper-lobe fibrosis on CT", "Disproportionate transfer factor "
                          "reduction", "Thirty years of foundry dust exposure"],
            evidence_against=["Smoking alone could explain the obstruction"],
            alternatives_considered=["Smoking-related COPD", "Occupational asthma"],
        ),
        "evidence_for": ["Fibrosis pattern is not typical of smoking"],
        "evidence_against": ["No quantified exposure history"],
        "contradictions": ["Obstructive spirometry typically has no fibrosis"],
        "missing": ["Cumulative silica exposure estimate", "Occupational hygiene records",
                    "High-resolution CT review"],
        "reasoning": "Synthetic teaching logic: two diagnoses coexist. Attributing "
        "everything to smoking would miss the occupational component.",
    },
    # 27. obstructive sleep apnoea and weight ---------------------------
    {
        "slug": "weight-sedentary-sleep-apnoea",
        "profile": {"age": 47.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Loud snoring", "Witnessed breathing pauses", "Morning headache",
                     "Daytime sleepiness while driving"],
        "history": ["Borderline hypertension"],
        "medications": ["Ramipril 2.5 mg daily"],
        "lifestyle": ["Sedentary", "Sedentary evenings", "Two beers most nights",
                      "Late screens"],
        "environment": ["Bedroom shared, partner has moved to another room"],
        "timeline": [("Month 1", -180, "Partner notices apnoeas", None),
                     ("Month 6", 0, "Near-miss while driving", None)],
        "tests": [("Sleep study", "Apnoea-hypopnoea index 21 per hour, repetitive upper airway "
                   "obstruction", "confirmatory"),
                  ("Epworth sleepiness scale", "High", None)],
        "observations": ["Sleepiness is now a driving safety issue"],
        "obvious": [
            _obvious("Simple hypertension", "Borderline readings on treatment.",
                     "plausible"),
            _obvious("Alcohol-related poor sleep", "Nightly beer before bed.",
                     "possible", 2),
        ],
        "final_diagnosis": "Obstructive sleep apnoea",
        "root": root_cause(
            "Obstructive sleep apnoea, worsened by alcohol and weight",
            status="confirmed",
            rationale="Sleep study confirms moderate apnoea; alcohol is an aggravating "
            "factor rather than the cause.",
            evidence_for=["Confirmatory sleep study", "Witnessed apnoeas", "Morning headaches"],
            evidence_against=["Alcohol contributes but does not explain the apnoea index"],
            alternatives_considered=["Simple hypertension", "Alcohol-related poor sleep"],
        ),
        "evidence_for": ["Witnessed apnoeas are hard to misattribute"],
        "evidence_against": ["Weight could also be downstream of the apnoea"],
        "contradictions": ["Hypertension is treated but sleepiness persists"],
        "missing": ["Body mass index", "Driving safety counselling documentation"],
        "reasoning": "Synthetic teaching logic: the lifestyle factor is real but secondary. "
        "Separating aggravating from causative factors is the point.",
    },
    # 28. cider / sulphite reaction -------------------------------------
    {
        "slug": "sulphite-reaction",
        "profile": {"age": 36.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Wheeze and flushing within twenty minutes of drinking wine",
                     "Nasal congestion", "Occasional urticaria"],
        "history": ["Mild asthma since childhood, well controlled"],
        "medications": ["Salbutamol as needed", "Combined inhaler twice daily"],
        "lifestyle": ["Rare alcohol", "Avoids most processed foods"],
        "environment": ["Restaurant meals trigger symptoms more than home cooking"],
        "timeline": [("Week 1", -21, "Wheeze after a glass of wine", None),
                     ("Week 2", -14, "Similar reaction to dried fruit", None),
                     ("Week 3", 0, "Presents with a food-symptom diary", None)],
        "tests": [("Skin prick testing", "Negative to common aeroallergens", None),
                  ("Peak flow during reaction", "Reduced", None)],
        "observations": ["Symptom diary links wine and dried fruit, both sulphite-rich"],
        "obvious": [
            _obvious("Alcohol intolerance", "Symptoms follow alcohol.",
                     "plausible"),
            _obvious("Poorly controlled asthma", "Wheeze in a known asthmatic.",
                     "possible", 2),
        ],
        "final_diagnosis": "Sulphite sensitivity",
        "root": root_cause(
            "Sulphite additives in wine and dried fruit",
            status="suspected",
            rationale="The diary pattern fits sulphites, but no formal challenge or "
            "additive testing was performed.",
            evidence_for=["Two independent sulphite-rich triggers", "Reduced peak flow "
                          "during a reaction"],
            evidence_against=["No blinded challenge"],
            alternatives_considered=["Alcohol intolerance", "Poorly controlled asthma"],
        ),
        "evidence_for": ["Dried fruit reaction cannot be explained by alcohol"],
        "evidence_against": ["No controlled challenge"],
        "contradictions": ["Asthma is otherwise well controlled"],
        "missing": ["Blinded oral challenge", "Sulphite-specific testing"],
        "reasoning": "Synthetic teaching logic: the second trigger (dried fruit) is what "
        "rules out the alcohol-only explanation.",
    },
    # 29. post-viral fatigue vs anaemia ---------------------------------
    {
        "slug": "post-viral-fatigue",
        "profile": {"age": 28.0, "age_unit": "years", "sex": "female"},
        "symptoms": ["Exhaustion for eight weeks after a febrile illness",
                     "Post-exertional worsening", "Unrefreshing sleep"],
        "history": ["No chronic disease", "Heavy menstrual periods"],
        "medications": ["None"],
        "lifestyle": ["Previously very active", "Now unable to run", "Vegetarian"],
        "environment": ["No exposures, no travel"],
        "timeline": [("Week 1", -56, "Febrile illness with sore throat", None),
                     ("Week 4", -28, "Returns to work but crashes after exertion", None),
                     ("Week 8", 0, "Presents for fatigue assessment", None)],
        "tests": [("Full blood count", "Mild microcytic anaemia", "unexpected"),
                  ("Ferritin", "Low", "confirmatory for iron deficiency"),
                  ("Thyroid function", "Normal", None)],
        "observations": ["Heavy periods plus a vegetarian diet are both risk factors"],
        "obvious": [
            _obvious("Post-viral fatigue", "Exhaustion after a febrile illness with "
                     "post-exertional worsening.", "plausible"),
            _obvious("Chronic fatigue syndrome", "Eight weeks of unrefreshing sleep and "
                     "exertional intolerance.", "possible", 2),
        ],
        "final_diagnosis": "Iron deficiency anaemia",
        "root": root_cause(
            "Iron deficiency from menorrhagia on a low-iron vegetarian diet",
            status="confirmed",
            rationale="Low ferritin with microcytic anaemia explains the fatigue; the "
            "post-viral story is the distractor.",
            evidence_for=["Low ferritin", "Microcytic anaemia", "Menorrhagia"],
            evidence_against=["Post-exertional worsening is atypical for anaemia alone"],
            alternatives_considered=["Post-viral fatigue", "Chronic fatigue syndrome"],
        ),
        "evidence_for": ["Biochemical confirmation"],
        "evidence_against": ["Some post-viral symptoms may coexist"],
        "contradictions": ["Exertional crash pattern suggested a post-viral syndrome"],
        "missing": ["Coeliac serology", "Gynaecological assessment for menorrhagia"],
        "reasoning": "Synthetic teaching logic: a plausible narrative diagnosis can hide a "
        "trivially treatable one. Always check the cheap test.",
    },
    # 30. alcohol and hyponatraemia -------------------------------------
    {
        "slug": "beer-potomania-hyponatraemia",
        "profile": {"age": 53.0, "age_unit": "years", "sex": "male"},
        "symptoms": ["Confusion", "Unsteadiness", "Nausea", "Seizure on the day of admission"],
        "history": ["Alcohol use disorder, no known liver disease"],
        "medications": ["None"],
        "lifestyle": ["Drinks mainly beer, minimal solid food for weeks",
                      "Smokes twenty cigarettes daily"],
        "environment": ["Lives alone, poor diet"],
        "timeline": [("Week 1", -21, "Solid food intake falls further", None),
                     ("Week 2", -14, "Increasing unsteadiness", None),
                     ("Day 0", 0, "Seizure at home, brought in confused", None)],
        "tests": [("Serum sodium", "Markedly low", "confirmatory"),
                  ("Serum osmolality", "Low", None),
                  ("Urine osmolality", "Low", None)],
        "observations": ["Urine is dilute despite hyponatraemia"],
        "obvious": [
            _obvious("Alcohol withdrawal seizure", "Known alcohol use disorder presenting "
                     "with a seizure.", "plausible"),
            _obvious("Hepatic encephalopathy", "Alcohol-related confusion.", "possible", 2),
        ],
        "final_diagnosis": "Beer potomania hyponatraemia",
        "root": root_cause(
            "Severe hyponatraemia from a beer-only diet with very low solute intake",
            status="confirmed",
            rationale="Markedly low sodium with low serum and low urine osmolality fits "
            "beer potomania; withdrawal would give a different picture.",
            evidence_for=["Low serum osmolality", "Dilute urine", "Beer-only diet",
                          "Low solute intake"],
            evidence_against=["Withdrawal may coexist"],
            alternatives_considered=["Alcohol withdrawal seizure", "Hepatic encephalopathy"],
        ),
        "evidence_for": ["Dilute urine despite low serum sodium is diagnostic"],
        "evidence_against": ["Alcohol use disorder makes several causes possible"],
        "contradictions": ["Confusion after a seizure suggests withdrawal, but the "
                          "biochemistry says otherwise"],
        "missing": ["Liver function tests", "Full nutritional assessment"],
        "reasoning": "Synthetic teaching logic: the plausible withdrawal story would lead "
        "to the wrong treatment. Urine osmolality is the discriminating test.",
    },
    # 31. caffeine load on night shifts ----------------------------------
    {
        "slug": "caffeine-energy-drink-palpitations",
        "profile": {"age": 27.0, "age_unit": "years", "sex": "male",
                    "occupation": "warehouse picker", "family_history": []},
        "symptoms": [
            "Palpitations at rest for three weeks",
            "Fine tremor in both hands",
            "Unrefreshing sleep, wakes feeling wired",
            "No chest pain, no breathlessness at rest",
        ],
        "history": [
            "No known heart disease",
            "No known thyroid disease",
            "Never treated for an anxiety disorder",
        ],
        "medications": ["None regular"],
        "lifestyle": [
            "Four to five energy drinks during each night shift",
            "Caffeine tablets before the gym on days off",
            "Sleeps about five hours on shift weeks",
            "No alcohol, non-smoker",
        ],
        "environment": [
            "Rotating day and night shifts in a warm warehouse",
            "No recent travel",
        ],
        "timeline": [
            ("Week 1", -21, "Moved to permanent night shifts", None),
            ("Week 2", -14, "Energy drink intake rises to five per shift", None),
            ("Week 3", 0, "Attends the emergency department with palpitations", None),
        ],
        "tests": [
            ("Resting ECG", "Sinus tachycardia at 108 bpm, no arrhythmia", None),
            ("Thyroid function", "Normal", None),
            ("24-hour Holter", "No atrial or ventricular arrhythmia recorded", None),
            ("Full blood count", "Normal haemoglobin", None),
        ],
        "observations": [
            "Palpitations settled within four days of stopping energy drinks",
            "No palpitations during the gym sessions on days off",
        ],
        "obvious": [
            _obvious("Generalised anxiety disorder", "Palpitations, tremor and poor sleep "
                     "in a young adult under shift-work strain.", "plausible"),
            _obvious("Thyrotoxicosis", "Palpitations with tremor and insomnia.", "possible", 2),
        ],
        "final_diagnosis": "Caffeine-induced palpitations",
        "root": root_cause(
            "High caffeine intake from energy drinks on a background of sleep deprivation",
            status="confirmed",
            rationale="Sinus tachycardia only, with normal thyroid function and a normal "
            "24-hour recording, and complete resolution after the drinks were stopped.",
            evidence_for=[
                "Sinus tachycardia with no arrhythmia on ECG",
                "Normal thyroid function",
                "Normal 24-hour Holter",
                "Symptoms resolved after stopping energy drinks",
            ],
            evidence_against=["Tremor and insomnia would also fit thyrotoxicosis, excluded by testing"],
            alternatives_considered=["Generalised anxiety disorder", "Thyrotoxicosis"],
        ),
        "evidence_for": ["Temporal link to a large daily caffeine load", "Reversible on withdrawal"],
        "evidence_against": ["No symptom diary was kept, so intake is self-reported"],
        "contradictions": ["Tremor suggests an endocrine cause but thyroid function is normal"],
        "missing": ["Quantified caffeine intake", "Sleep study"],
        "reasoning": "Synthetic teaching logic: a symptomatic stimulant load mimics an "
        "anxiety or thyroid presentation. The discriminating step is documenting the "
        "substance history rather than ordering more cardiac tests.",
    },
    # 32. iron deficiency that is not dietary ----------------------------
    {
        "slug": "coeliac-iron-deficiency",
        "profile": {"age": 38.0, "age_unit": "years", "sex": "male",
                    "occupation": "software developer", "family_history": []},
        "symptoms": [
            "Fatigue for six months",
            "Breathlessness climbing two flights of stairs",
            "Recurrent mouth ulcers, three episodes in four months",
            "Intermittent loose stools",
            "Unintentional weight loss of four kilograms",
        ],
        "history": [
            "No known bowel disease",
            "No regular anti-inflammatory painkillers",
            "No family history of bowel cancer",
        ],
        "medications": ["Ferrous sulfate started three months ago with no improvement"],
        "lifestyle": [
            "Balanced diet including red meat three times a week",
            "Non-smoker, alcohol within guidelines",
        ],
        "environment": ["No recent travel", "Office-based work"],
        "timeline": [
            ("Month 1", -180, "Fatigue begins", None),
            ("Month 3", -90, "First mouth ulcer episode", None),
            ("Month 5", -30, "Oral iron started by the GP", None),
            ("Month 6", 0, "Referred because the blood count has not improved", None),
        ],
        "tests": [
            ("Full blood count", "Haemoglobin 92 g/L, microcytic indices", None),
            ("Ferritin", "8 ug/L", None),
            ("Tissue transglutaminase IgA", "Strongly positive", None),
            ("Duodenal biopsy", "Villous atrophy with intraepithelial lymphocytosis", None),
            ("Faecal immunochemical test", "Negative", None),
        ],
        "observations": [
            "No rectal bleeding reported",
            "Iron tablets were taken reliably according to the pharmacy record",
        ],
        "obvious": [
            _obvious("Dietary iron deficiency", "Low ferritin with a microcytic anaemia.",
                     "plausible"),
            _obvious("Colorectal malignancy", "Anaemia with weight loss in an adult.",
                     "possible", 2),
        ],
        "final_diagnosis": "Coeliac disease",
        "root": root_cause(
            "Coeliac disease causing malabsorption and iron deficiency",
            status="confirmed",
            rationale="Positive serology with villous atrophy on biopsy, and anaemia that "
            "did not respond to oral iron despite an iron-rich diet.",
            evidence_for=[
                "Strongly positive tissue transglutaminase IgA",
                "Villous atrophy with intraepithelial lymphocytosis",
                "Iron deficiency unresponsive to oral iron",
                "Recurrent mouth ulcers",
            ],
            evidence_against=["Diet already contained adequate iron, arguing against a purely dietary cause"],
            alternatives_considered=["Dietary iron deficiency", "Colorectal malignancy"],
        ),
        "evidence_for": ["Serology plus histology are concordant", "Mouth ulcers fit malabsorption"],
        "evidence_against": ["The faecal test being negative only lowers, and does not exclude, a bowel lesion"],
        "contradictions": ["A diet high in red meat is hard to reconcile with iron deficiency"],
        "missing": ["Bone density", "Micronutrient screen"],
        "reasoning": "Synthetic teaching logic: the lazy label is dietary deficiency. "
        "Failure of oral iron despite adequate intake is the clue that absorption, not "
        "intake, is the problem.",
    },
    # 33. night-time falls in an older adult -----------------------------
    {
        "slug": "sedative-hypnotic-falls",
        "profile": {"age": 79.0, "age_unit": "years", "sex": "female",
                    "occupation": "retired teacher", "family_history": []},
        "symptoms": [
            "Two falls at night in six weeks",
            "Unsteadiness on standing",
            "Morning grogginess",
            "No loss of consciousness, no injury",
        ],
        "history": [
            "Long-standing insomnia",
            "Knee osteoarthritis",
            "No stroke, no parkinsonian features",
        ],
        "medications": [
            "Zopiclone 7.5 mg at night, started eight weeks ago",
            "Amlodipine 5 mg daily for three years",
            "Paracetamol as needed",
        ],
        "lifestyle": [
            "One glass of wine most evenings",
            "Drinks little during the day to avoid night toilet trips",
            "Sedentary, lives alone",
        ],
        "environment": [
            "Bedroom to bathroom crosses a dark landing with no night light",
            "No recent travel",
        ],
        "timeline": [
            ("Week 1", -56, "Night sedative started for insomnia", None),
            ("Week 3", -35, "First fall on the landing at night", None),
            ("Week 6", -14, "Second fall, again at night", None),
            ("Week 6", 0, "GP review of medication and falls", None),
        ],
        "tests": [
            ("Lying and standing blood pressure", "Systolic falls 25 mmHg on standing", None),
            ("Resting ECG", "Normal sinus rhythm", None),
            ("Vitamin D", "Normal", None),
            ("Cognitive screen", "Normal", None),
        ],
        "observations": [
            "Both falls occurred within two hours of taking the night tablet",
            "No falls during the daytime",
        ],
        "obvious": [
            _obvious("Age-related gait instability", "Two falls in an older adult.",
                     "plausible"),
            _obvious("Orthostatic hypotension from amlodipine",
                     "Systolic pressure falls on standing.", "possible", 2),
        ],
        "final_diagnosis": "Adverse drug effect of a sedative-hypnotic",
        "root": root_cause(
            "Night-time sedative-hypnotic use combined with evening alcohol and low daytime fluid intake",
            status="confirmed",
            rationale="Both falls followed the night tablet within two hours, there were no "
            "daytime falls, and grogginess plus a dark landing complete the mechanism.",
            evidence_for=[
                "Both falls within two hours of the night tablet",
                "Morning grogginess",
                "Evening alcohol",
                "Low daytime fluid intake",
                "No daytime falls",
            ],
            evidence_against=["Amlodipine contributes to the orthostatic drop but predates the falls by years"],
            alternatives_considered=["Age-related gait instability", "Orthostatic hypotension from amlodipine"],
        ),
        "evidence_for": ["Clear temporal association with the new night-time medicine"],
        "evidence_against": ["No fall diary, so timing rests on retrospective recall"],
        "contradictions": ["Orthostatic drop on standing suggests a vascular cause, but that drug is long established"],
        "missing": ["Formal gait and balance assessment", "Home hazard review"],
        "reasoning": "Synthetic teaching logic: attributing falls to age is the shortcut. "
        "A new sedative, evening alcohol and volume depletion together explain the timing, "
        "and all three are modifiable.",
    },
]


def build_synthetic_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (records, skipped). Splits are assigned deterministically."""
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for index, spec in enumerate(SCENARIOS, start=1):
        split = _SPLIT_PLAN[index - 1] if index - 1 < len(_SPLIT_PLAN) else "train"
        try:
            record = _build(spec, index, split)
        except (ValueError, TypeError) as exc:  # pragma: no cover - guards authoring errors
            skipped.append({"reason": f"synthetic scenario {spec.get('slug')}: {exc}"})
            continue
        records.append(record)
    return records, skipped
