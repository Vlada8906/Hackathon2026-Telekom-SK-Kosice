"""Focused tests for the parts most likely to silently break.

Everything here runs against the real datasets on disk and the offline engine,
so `pytest` needs no API key and no network.
"""

from __future__ import annotations

import json

import pytest

from drhouse import config
from drhouse.engine import prompts, reasoner
from drhouse.loaders import arena, ddxplus, medtext, meds
from drhouse.loaders.clinical_notes import parse_summary


# ---------------------------------------------------------------------------
# Clinical note summary repair
# ---------------------------------------------------------------------------

def test_parse_summary_recovers_trailing_comma_payload():
    broken = '{"symptoms": [{"name of symptom": "cough", "details": "dry"},],}'
    parsed = parse_summary(broken)
    assert parsed["symptoms"][0]["name of symptom"] == "cough"


def test_parse_summary_returns_none_on_garbage():
    # None (not {}) is the contract: iter_notes uses it to skip unrepairable rows.
    assert parse_summary("not json at all") is None
    assert parse_summary("") is None


def test_parse_summary_passes_through_valid_json():
    parsed = parse_summary('{"medications": ["Olanzapine"]}')
    assert parsed["medications"] == ["Olanzapine"]


# ---------------------------------------------------------------------------
# DDXPlus evidence rendering
# ---------------------------------------------------------------------------

def test_value_codes_map_yes_no_to_present_absent():
    # E_204 is the travel question; its V_10 value means "N" (no travel),
    # which must render as "absent", not as the literal letter "N".
    assert ddxplus.render_evidence("E_204_@_V_10").lower().endswith("absent")
    # A genuine value must pass through untouched.
    assert ddxplus.render_evidence("E_204_@_V_0").lower().endswith("north africa")


def test_narrative_has_no_questionnaire_artifacts():
    case = next(ddxplus.iter_cases(limit=200, traps_only=True))
    text = case.narrative
    assert "?" not in text, f"question residue in case {case.pathology}"
    assert not any(mark in text for mark in ("_@_", "E_", "V_"))


def test_traps_only_yields_cases_where_surface_differs_from_truth():
    cases = list(ddxplus.iter_cases(limit=50, traps_only=True))
    assert cases
    for case in cases:
        assert case.obvious
        assert case.obvious.strip().lower() != case.pathology.strip().lower()
        assert case.is_trap


# ---------------------------------------------------------------------------
# Pharmacovigilance index
# ---------------------------------------------------------------------------

def test_mined_reactions_aggregates_drug_name_variants():
    # The informative dystonia report is filed under "olanzapine tablets",
    # not under the bare "olanzapine" key, so the lookup must aggregate
    # across note-style variants instead of returning the first match.
    index = meds.build_reaction_index()
    assert not any("contraction" in r.lower() for r in index.get("olanzapine", []))

    reactions = " ".join(meds.mined_reactions(["Olanzapine"]).get("Olanzapine", [])).lower()
    assert "contraction" in reactions


def test_mined_reactions_ignores_unknown_drugs():
    assert meds.mined_reactions(["not-a-real-drug-xyz"]) == {}


def test_masking_candidates_requires_symptom_overlap():
    hits = meds.masking_candidates(
        "sustained neck muscle contraction and abnormal posture",
        ["Olanzapine"],
    )
    assert hits, "expected an iatrogenic candidate for a dystonic presentation"
    assert hits[0]["drug"].lower() == "olanzapine"
    assert len(hits[0]["matched_terms"]) >= 2

    assert meds.masking_candidates("isolated ankle sprain", ["Olanzapine"]) == []


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Answer: B", "B"),
        ("answer - c", "C"),
        ("blah\nAnswer: (D)\ntrailing", "D"),
        ("no letter here", ""),
        ("Answer: Z", ""),
    ],
)
def test_extract_letter(text, expected):
    assert reasoner.extract_letter(text) == expected


def test_extract_json_tolerates_fences_and_prose():
    assert reasoner.extract_json('here:\n```json\n{"a": 1}\n```\nthanks') == {"a": 1}
    assert reasoner.extract_json("nothing structured") is None


# ---------------------------------------------------------------------------
# Prompt contract
# ---------------------------------------------------------------------------

def test_medication_block_is_empty_without_medications():
    ctx = prompts.PatientContext(vignette="sore throat")
    assert ctx.medication_block() == ""


def test_medication_block_surfaces_mined_reactions():
    ctx = prompts.PatientContext(
        vignette="neck spasm",
        medications=["Olanzapine"],
        mined_reactions={"Olanzapine": ["sustained neck contraction"]},
        kb_side_effects={"Olanzapine": ["sedation"]},
    )
    block = ctx.medication_block()
    assert "sustained neck contraction" in block
    assert "sedation" in block
    assert "adverse effect" in block


def test_house_prompt_carries_language_and_schema():
    ctx = prompts.PatientContext(vignette="fever", medications=["Olanzapine"])
    text = prompts.house_prompt(ctx, language=prompts.LANGUAGE_SLOVAK)
    assert "sloven" in text.lower()
    assert "refined_hypothesis" in text
    assert "MEDICATION CONTEXT" in text


def test_mcq_prompt_lists_every_option():
    options = {"A": "URTI", "B": "pneumonia", "C": "asthma", "D": "TB"}
    text = prompts.house_mcq_prompt(prompts.PatientContext(vignette="cough"), options)
    for letter, answer in options.items():
        assert f"{letter}. {answer}" in text


def test_base_mcq_prompt_carries_no_medication_context():
    options = {"A": "URTI", "B": "pneumonia"}
    text = prompts.base_mcq_prompt("cough", options)
    assert "MEDICATION CONTEXT" not in text
    assert "A. URTI" in text


# ---------------------------------------------------------------------------
# Offline engine behaviour
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def _force_offline():
    original = config.offline
    config.offline = lambda: True
    yield
    config.offline = original


def test_offline_funnel_is_complete_and_json_serialisable():
    ctx = reasoner.build_context(
        "A 24-year-old woman with sustained neck muscle contraction and abnormal posture.",
        medications=["Olanzapine"],
        prior_conditions=["Bipolar affective disorder"],
    )
    payload = reasoner.analyze(ctx).to_dict()

    json.dumps(payload)
    assert payload["engine"] == "offline"
    assert payload["obvious_hypothesis"]["diagnosis"]
    assert payload["questions_for_doctor"], "the funnel must always ask something"
    assert payload["plan"]["immediate_actions"]
    assert payload["plan"]["falsifiers"]


def test_offline_flags_masking_as_hidden_trigger():
    ctx = reasoner.build_context(
        "sustained and abnormal contraction of neck muscles with discomfort",
        medications=["Olanzapine"],
    )
    triggers = " ".join(t["trigger"] for t in reasoner.analyze(ctx).hidden_triggers).lower()
    assert "olanzapine" in triggers


def test_offline_plan_matches_the_absence_of_medications():
    ctx = reasoner.build_context("A man with spontaneous bruising and epistaxis.")
    plan = " ".join(reasoner.analyze(ctx).plan["immediate_actions"]).lower()
    assert "ongoing need for" not in plan


def test_offline_never_names_an_unretrievable_diagnosis():
    ctx = reasoner.build_context("qqq zzz vvv")
    result = reasoner.analyze(ctx)
    assert result.refined["diagnosis"] in {"undetermined", "adverse drug reaction (suspected)"}


# ---------------------------------------------------------------------------
# Stage 1 / Stage 2 pair shape
# ---------------------------------------------------------------------------

def test_stage1_pairs_are_training_ready():
    from drhouse.build import stage1_pairs

    pairs = list(stage1_pairs.ddxplus_pairs(limit=40))
    assert pairs
    for pair in pairs[:5]:
        messages = pair["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert messages[1]["content"].strip()
        assert messages[2]["content"].strip()
        assert pair["meta"]["pathology"]


def test_stage1_dpo_pairs_carry_a_distinct_rejected_answer():
    from drhouse.build import stage1_pairs

    pairs = list(stage1_pairs.ddxplus_pairs(limit=40))
    dpo = [d for d in (stage1_pairs.to_dpo(p) for p in pairs) if d]
    assert len(dpo) == len(pairs)
    for row in dpo[:5]:
        assert row["rejected"].strip()
        assert row["chosen"] != row["rejected"]
    # The rejected answer must be the plausible surface reading, not nonsense.
    assert any(p["meta"]["obvious"] in d["rejected"] for p, d in zip(pairs, dpo))


def test_stage2_masking_pairs_name_the_implicated_drug():
    from drhouse.build import stage2_medication

    pairs = list(stage2_medication.medication_masking_pairs(limit=400))
    assert pairs, "expected at least one masking pair in the notes corpus"
    pair = pairs[0]
    answer = pair["messages"][2]["content"].lower()
    assert any(drug.lower() in answer for drug in pair["meta"]["drugs"])


def test_stage2_plan_pairs_are_structured():
    from drhouse.build import stage2_medication

    pairs = list(stage2_medication.cause_plan_pairs(limit=5))
    assert len(pairs) == 5
    for pair in pairs:
        answer = pair["messages"][2]["content"]
        for heading in ("1. LIKELY CAUSE", "2. MANAGEMENT PLAN", "3. RISKS", "4. PROGNOSIS"):
            assert heading in answer


# ---------------------------------------------------------------------------
# Stage 3 evaluation
# ---------------------------------------------------------------------------

def test_arena_cases_are_mcq_shaped():
    case = next(arena.iter_arena(limit=1))
    assert set(case.options) == {"A", "B", "C", "D"}
    assert case.right_option in case.options
    assert case.vignette()


def test_evaluate_scores_both_arms():
    from drhouse.eval import stage3

    summary = stage3.summarize(stage3.evaluate(limit=4))

    assert summary["cases"] == 4
    assert 0.0 <= summary["base_accuracy"] <= 1.0
    assert 0.0 <= summary["house_accuracy"] <= 1.0
    assert summary["cases_where_house_asks_questions"] == 4


def test_medtext_exposes_reusable_flags():
    case = next(medtext.iter_medtext(limit=1))
    assert isinstance(case.has_misdirection, bool)
    assert isinstance(case.risk_notes(), list)


# ---------------------------------------------------------------------------
# Unified dataset (Stage 1 + Stage 2 + manual)
# ---------------------------------------------------------------------------

def test_manual_cases_cover_both_requested_scenarios():
    from drhouse.build import dataset

    pairs = dataset.manual_pairs()
    assert len(pairs) == 2

    topics = {p["meta"]["topic"] for p in pairs}
    assert topics == {"lead_paint_renovation", "alcohol_dehydration_voice_strain"}

    lead, alcohol = pairs
    lead_text = " ".join(m["content"] for m in lead["messages"]).lower()
    assert "paint" in lead_text and "lead" in lead_text
    assert "blood lead level" in lead_text

    alcohol_text = " ".join(m["content"] for m in alcohol["messages"]).lower()
    assert "3 a.m." in alcohol_text
    assert "dehydrat" in alcohol_text and "voice" in alcohol_text
    assert "antibiotic" in alcohol_text


def test_manual_cases_follow_the_six_section_funnel():
    from drhouse.build import dataset

    for pair in dataset.manual_pairs():
        answer = pair["messages"][2]["content"]
        for heading in (
            "1. OBVIOUS HYPOTHESIS",
            "2. CONTRADICTIONS",
            "3. HIDDEN TRIGGERS",
            "4. REFINED HYPOTHESIS",
            "5. ASK THE DOCTOR",
            "6. PLAN AND PROGNOSIS",
        ):
            assert heading in answer, f"{pair['meta']['topic']} missing {heading}"


def test_dataset_build_produces_three_splits_without_arena(tmp_path):
    from drhouse.build import dataset
    from drhouse.build.common import read_jsonl

    stats = dataset.build_dataset(
        tmp_path,
        ddx_limit=200,
        medcase_limit=100,
        notes_limit=200,
        med_limit=200,
        medtext_limit=50,
        sample_size=25,
        seed=7,
    )

    for name in (dataset.TRAIN_FILE, dataset.VAL_FILE, dataset.SAMPLE_FILE):
        assert (tmp_path / name).exists(), f"{name} was not written"

    assert stats.splits[dataset.SAMPLE_FILE] == 25
    assert stats.splits[dataset.TRAIN_FILE] > 0
    assert stats.splits[dataset.VAL_FILE] > 0

    # DiagnosisArena is the eval set; not one row may come from it.
    for name in (dataset.TRAIN_FILE, dataset.VAL_FILE, dataset.SAMPLE_FILE):
        for row in read_jsonl(tmp_path / name):
            blob = json.dumps(row["meta"]).lower()
            assert "diagnosisarena" not in blob
            assert row["meta"].get("source") != "arena"


def test_dataset_sample_is_stratified_and_includes_manual_cases(tmp_path):
    from drhouse.build import dataset
    from drhouse.build.common import read_jsonl

    dataset.build_dataset(
        tmp_path,
        ddx_limit=200,
        medcase_limit=100,
        notes_limit=300,
        med_limit=300,
        medtext_limit=50,
        sample_size=25,
        seed=7,
    )

    sample = read_jsonl(tmp_path / dataset.SAMPLE_FILE)
    assert len(sample) == 25
    families = {r["meta"]["family"] for r in sample}
    assert "manual" in families
    assert len(families) >= 3, "sample should not be dominated by one family"


def test_dataset_rows_have_a_chat_shape_and_rejected_answer(tmp_path):
    from drhouse.build import dataset
    from drhouse.build.common import read_jsonl

    dataset.build_dataset(
        tmp_path,
        ddx_limit=100,
        medcase_limit=50,
        notes_limit=150,
        med_limit=150,
        medtext_limit=20,
        sample_size=10,
        seed=3,
    )

    rows = read_jsonl(tmp_path / dataset.TRAIN_FILE)
    assert rows
    for row in rows[:20]:
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][1]["content"].strip()
        assert row["messages"][2]["content"].strip()
        assert row["meta"]["stage"] in {"1", "2", "manual"}
        assert row["meta"]["rejected_answer"].strip()


def test_dataset_deduplicates_identical_prompts(tmp_path):
    from drhouse.build import dataset

    stats = dataset.build_dataset(
        tmp_path,
        ddx_limit=300,
        medcase_limit=100,
        notes_limit=200,
        med_limit=200,
        medtext_limit=30,
        sample_size=10,
        seed=11,
    )
    assert stats.duplicates_removed >= 0
    total_unique = stats.splits[dataset.TRAIN_FILE] + stats.splits[dataset.VAL_FILE]
    assert total_unique == stats.to_dict()["total"]
    assert stats.collected == total_unique + stats.duplicates_removed



# ---------------------------------------------------------------------------
# Patient table (src/build_dr_house_dataset.py)
# ---------------------------------------------------------------------------

def _patient_module():
    """Import the script under `src/`, which is not an installed package."""
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "src" / "build_dr_house_dataset.py"
    spec = importlib.util.spec_from_file_location("build_dr_house_dataset", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves field annotations through sys.modules[cls.__module__],
    # so the module must be registered before it is executed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_patient_columns_are_the_documented_nine_plus_flags():
    module = _patient_module()
    clinical = module.COLUMNS[:9]
    assert clinical == [
        "patient_id",
        "meno_priezvisko",
        "symptomy",
        "zivot_za_posledny_tyzden",
        "pricina_problemu",
        "hlavna_pricina_ai",
        "diagnoza",
        "ponuka_liekov",
        "chronicke_ochorenie",
    ]
    assert set(module.COLUMNS) >= {"is_synthetic", "generated_context", "zdroj"}


def test_patient_translate_covers_every_ddxplus_label():
    """A missing label would leak raw English into a Slovak column."""
    module = _patient_module()
    labels = set()
    for case in ddxplus.iter_cases(limit=1200):
        for line in case.narrative.splitlines():
            if line.startswith("- "):
                labels.add(line[2:])
            elif line.startswith("Presenting complaint:"):
                labels.add(line.split(":", 1)[1].strip().rstrip("."))
    missing = [label for label in labels if module._translate(label) == label]
    assert not missing, f"untranslated DDXPlus labels: {sorted(missing)[:5]}"


def test_patient_drug_offer_always_carries_the_dosage_caveat():
    module = _patient_module()
    for condition in ("Pneumonia", "GERD", "Anemia", "Atrial fibrillation", "Nonsense condition"):
        assert "dávku určuje lekár" in module.drug_offer(condition)


def test_patient_drug_offer_matches_the_expected_drug_family():
    module = _patient_module()
    offer = module.drug_offer("Pneumonia").lower()
    assert offer != module.drug_offer("No matches here").lower()
    assert "dávku určuje lekár" in offer


def test_patient_drug_offer_uses_clinically_plausible_drugs():
    """Regression: lexical matching alone offered Ciprofloxacin for TB."""
    module = _patient_module()
    tuberculosis = module.drug_offer("Tuberculosis").lower()
    assert "ciprofloxacin" not in tuberculosis
    assert "izoniazid" in tuberculosis
    assert "amoxicillin" in module.drug_offer("Acute otitis media").lower()
    assert "dystóniu" in module.drug_offer("Acute dystonic reactions").lower()
    assert "pyridostigmín" in module.drug_offer("Myasthenia gravis").lower()


def test_patient_drug_offer_hint_is_authoritative():
    """A weak word like 'infection' must not widen the match past the hint."""
    module = _patient_module()
    assert module._CONDITION_HINT[module._key("Tuberculosis")] == "tuberculosis"
    assert module.drug_offer("Tuberculosis").endswith("dávku určuje lekár.")


def test_patient_manual_cases_are_the_four_required_scenarios():
    module = _patient_module()
    rows = module.manual_rows()
    assert len(rows) == 4
    topics = {row.zdroj for row in rows}
    assert topics == {
        "manual:lead-paint",
        "manual:alcohol-voice-strain",
        "manual:olanzapine-dystonia",
        "manual:atropine-drops",
    }
    for row in rows:
        assert row.symptomy.strip()
        assert row.zivot_za_posledny_tyzden.strip()
        assert "dávku určuje lekár" in row.ponuka_liekov
        assert row.is_synthetic is True
        assert row.generated_context is False


def test_patient_lead_case_has_tachycardia_and_blurred_vision():
    module = _patient_module()
    lead = next(row for row in module.manual_rows() if row.zdroj == "manual:lead-paint")
    assert "tachykardiu" in lead.symptomy
    assert "rozmazané videnie" in lead.symptomy
    assert "farby" in lead.zivot_za_posledny_tyzden


def test_patient_ids_are_sequential_in_the_documented_format():
    module = _patient_module()
    rows = [module.PatientRow("A B", "x", "", "y", "", "", "z", "žiadne") for _ in range(3)]
    splits = {"train": [], "val": [], "sample": rows}
    assert module._assign_ids(splits) == 3
    assert [row.patient_id for row in rows] == ["DH-0001", "DH-0002", "DH-0003"]


def test_patient_cause_matches_accepts_slovak_against_english_truth():
    module = _patient_module()
    # Engine answers in Slovak, ground truth is English: both sides must match.
    assert module.cause_matches("Akútna laryngitída", "Acute laryngitis")
    assert module.cause_matches("Pneumónia", "Pneumonia")
    assert not module.cause_matches("", "Pneumonia")
    assert not module.cause_matches("Frakturá zápästia", "Acute laryngitis")


def test_patient_name_is_gender_matched_and_title_free():
    module = _patient_module()
    for _ in range(20):
        male = module.fake_name("M")
        female = module.fake_name("F")
        assert male and female
        assert male != female
        for name in (male, female):
            assert len(name.split()) >= 2
            assert "Th.D" not in name and "Ing." not in name
    # Slovak surnames are gender-marked, so a male first name must not take one.
    assert not module.fake_name("M").endswith("ová")


def test_patient_context_reply_survives_key_and_id_drift():
    module = _patient_module()
    pairs = [
        module.PatientRow("A B", "x", "", "y", "", "", "z", "žiadne", patient_id="DH-0001"),
        module.PatientRow("C D", "x", "", "y", "", "", "z", "žiadne", patient_id="DH-0002"),
    ]
    raw = '{"patients": [{"id": "nonsense", "week": "spal 4 hodiny"}, {"id": "DH-0002", "tyzden": "dva behy"}]}'
    filled = module._parse_context_reply(raw, pairs)
    # Unknown id falls back to position instead of dropping the paragraph.
    assert filled["DH-0001"] == "spal 4 hodiny"
    assert filled["DH-0002"] == "dva behy"


def test_patient_context_reply_rejects_unparseable_output():
    module = _patient_module()
    pairs = [module.PatientRow("A B", "x", "", "y", "", "", "z", "žiadne", patient_id="DH-0001")]
    assert module._parse_context_reply("no json here", pairs) == {}
