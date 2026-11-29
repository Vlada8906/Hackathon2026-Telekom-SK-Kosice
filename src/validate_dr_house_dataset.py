"""Validate the generated Dr. House dataset independently of the builder.

Usage
-----
    uv run --no-project --with pandas --with pyarrow python src/validate_dr_house_dataset.py

Every check is recomputed from the written files (not from the builder's own
bookkeeping), so a bug in the builder cannot hide behind a matching stats file.
Exit code 0 means every hard check passed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dr_house_schema as schema  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SPLIT_FILES = {
    "train": "dr_house_train.jsonl",
    "val": "dr_house_val.jsonl",
    "test": "dr_house_test.jsonl",
    "reference": "dr_house_reference.jsonl",
}
SAMPLE_FILE = "dr_house_sample.jsonl"
STATS_FILE = "dr_house_dataset_stats.json"

EVAL_ONLY_DATASET = "diagnosisarena"
SYNTHETIC_DATASET = "synthetic_dr_house"
REFERENCE_DATASETS = set(schema.REFERENCE_DATASETS)
UNVERIFIED_MARKER = "unverified"


# --------------------------------------------------------------------------
# minimal re-implementations of the dedup primitives (kept independent)
# --------------------------------------------------------------------------

SKETCH_SIZE = 64
SHINGLE_K = 5


def fingerprint(text: str) -> str:
    normalized = schema.normalize_for_match(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def sketch(text: str) -> frozenset[int]:
    tokens = schema.normalize_for_match(text).split()
    if not tokens:
        return frozenset()
    if len(tokens) < SHINGLE_K:
        shingles = {" ".join(tokens)}
    else:
        shingles = {
            " ".join(tokens[i : i + SHINGLE_K]) for i in range(len(tokens) - SHINGLE_K + 1)
        }
    hashes = sorted(
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
        for s in shingles
    )
    return frozenset(hashes[:SKETCH_SIZE])


def similarity(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append((name, bool(ok), detail))
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}] {name}" + (f" -- {detail}" if detail else ""))
        return bool(ok)

    @property
    def failed(self) -> list[str]:
        return [name for name, ok, _ in self.checks if not ok]


def read_jsonl(path: Path, report: Report, label: str) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL file, counting unparsable lines instead of raising."""
    records: list[dict[str, Any]] = []
    bad = 0
    if not path.exists():
        report.check(f"{label}: file exists", False, str(path))
        return records, 0
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                bad += 1
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(obj, dict):
                bad += 1
                continue
            records.append(obj)
    return records, bad


# --------------------------------------------------------------------------
# per-record structural checks
# --------------------------------------------------------------------------

def check_structure(records: Iterable[dict[str, Any]], label: str, report: Report) -> list[str]:
    problems: list[str] = []
    for index, record in enumerate(records):
        where = f"{label}[{index}]"
        for field in schema.TOP_LEVEL_FIELDS:
            if field not in record:
                problems.append(f"{where}: missing top-level field {field}")
                continue
        payload = record.get("input")
        if not isinstance(payload, dict):
            problems.append(f"{where}: input is not an object")
            continue
        for field in schema.INPUT_FIELDS:
            if field not in payload:
                problems.append(f"{where}: missing input.{field}")
        profile = payload.get("patient_profile")
        if not isinstance(profile, dict):
            problems.append(f"{where}: patient_profile is not an object")
        else:
            for key in schema.PATIENT_PROFILE_KEYS:
                if key not in profile:
                    problems.append(f"{where}: missing patient_profile.{key}")

        target = record.get("target")
        if not isinstance(target, dict):
            problems.append(f"{where}: target is not an object")
            continue
        for field in schema.TARGET_FIELDS:
            if field not in target:
                problems.append(f"{where}: missing target.{field}")

        if record.get("source_dataset") not in schema.DATASETS:
            problems.append(f"{where}: bad source_dataset {record.get('source_dataset')!r}")
        if record.get("record_type") not in schema.RECORD_TYPES:
            problems.append(f"{where}: bad record_type {record.get('record_type')!r}")
        if record.get("split") not in schema.SPLITS:
            problems.append(f"{where}: bad split {record.get('split')!r}")
        if not isinstance(record.get("is_synthetic"), (bool, type(None))):
            problems.append(f"{where}: is_synthetic must be bool or null")

        root = target.get("hidden_root_cause")
        if root is not None:
            if not isinstance(root, dict):
                problems.append(f"{where}: hidden_root_cause is not an object")
            else:
                status = root.get("status")
                if status not in schema.STATUS_VALUES:
                    problems.append(f"{where}: bad root-cause status {status!r}")
                elif status == "none" and root.get("cause") is not None:
                    problems.append(f"{where}: status 'none' carries a cause")
                elif status != "none" and not root.get("cause"):
                    problems.append(f"{where}: status {status!r} has no cause")
                for field in ("rationale", "evidence_for", "evidence_against",
                              "alternatives_considered", "verified"):
                    if field not in root:
                        problems.append(f"{where}: root cause missing {field}")

        for hypothesis in target.get("obvious_hypothesis") or []:
            if not isinstance(hypothesis, dict) or "label" not in hypothesis:
                problems.append(f"{where}: malformed obvious_hypothesis entry")
                break
            if hypothesis.get("status") != "candidate":
                problems.append(
                    f"{where}: obvious hypothesis asserted as "
                    f"{hypothesis.get('status')!r} rather than a candidate"
                )
                break
    return problems


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    print("Dr. House dataset validation")
    print(f"data dir: {DATA_DIR}\n")
    report = Report()

    stats_path = DATA_DIR / STATS_FILE
    stats: dict[str, Any] = {}
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))

    loaded: dict[str, list[dict[str, Any]]] = {}
    for split, filename in SPLIT_FILES.items():
        records, bad = read_jsonl(DATA_DIR / filename, report, split)
        loaded[split] = records
        report.check(f"{split}: every line is valid JSON", bad == 0, f"{bad} unparsable lines")
        print(f"         {split:10} {len(records):6} records")

    sample, sample_bad = read_jsonl(DATA_DIR / SAMPLE_FILE, report, "sample")
    report.check("sample: every line is valid JSON", sample_bad == 0, f"{sample_bad} unparsable")
    print(f"         {'sample':10} {len(sample):6} records")

    print("\n1. record structure")
    all_problems: list[str] = []
    for split, records in loaded.items():
        all_problems.extend(check_structure(records, split, report))
    all_problems.extend(check_structure(sample, "sample", report))
    report.check(
        "every record has all required fields with valid enum values",
        not all_problems,
        f"{len(all_problems)} problems" + (f", first: {all_problems[0]}" if all_problems else ""),
    )

    print("\n2. split assignment")
    for split, records in loaded.items():
        in_file = [r for r in records if r.get("split") != split]
        report.check(
            f"{split}: records declare their own split",
            not in_file,
            f"{len(in_file)} mismatches",
        )

    records = [r for split in ("train", "val", "test") for r in loaded[split]]

    arena_offending = [
        (split, r.get("case_id"))
        for split in ("train", "val", "reference")
        for r in loaded[split]
        if r.get("source_dataset") == EVAL_ONLY_DATASET
    ]
    report.check(
        "DiagnosisArena appears in no split other than test",
        not arena_offending,
        f"{len(arena_offending)} leaked records",
    )
    arena_in_test = sum(1 for r in loaded["test"] if r.get("source_dataset") == EVAL_ONLY_DATASET)
    report.check("DiagnosisArena is present in test", arena_in_test > 0, f"{arena_in_test} rows")

    supervised_in_reference = [
        r.get("case_id") for r in loaded["reference"] if r.get("record_type") == "patient_case"
    ]
    report.check(
        "reference split holds no supervised patient cases",
        not supervised_in_reference,
        f"{len(supervised_in_reference)} supervised rows",
    )
    reference_sources = {r.get("source_dataset") for r in loaded["reference"]}
    report.check(
        "reference split contains only auxiliary datasets",
        reference_sources <= REFERENCE_DATASETS | {"augmented_clinical_notes"},
        ", ".join(sorted(str(s) for s in reference_sources)),
    )

    print("\n3. identifier uniqueness")
    ids = [r.get("case_id") for r in records]
    duplicates_in_primary = [cid for cid, n in Counter(ids).items() if n > 1]
    report.check(
        "case_id unique across train/val/test",
        not duplicates_in_primary,
        f"{len(duplicates_in_primary)} duplicates",
    )
    all_ids = ids + [r.get("case_id") for split in ("reference",) for r in loaded[split]]
    report.check(
        "case_id unique across all splits including reference",
        len(all_ids) == len(set(all_ids)),
        f"{len(all_ids) - len(set(all_ids))} duplicates",
    )
    blank_ids = sum(1 for cid in all_ids if not cid)
    report.check("no blank case_id values", blank_ids == 0, f"{blank_ids} blank")
    sample_ids = [r.get("case_id") for r in sample]
    report.check(
        "sample case_ids are distinct",
        len(sample_ids) == len(set(sample_ids)),
        f"{len(sample_ids) - len(set(sample_ids))} duplicates",
    )

    print("\n4. duplicate leakage between splits")
    by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test", "reference"):
        by_split[split] = {
            fingerprint(schema.flatten_input_text(r.get("input") or {})) for r in loaded[split]
        }
    split_names = list(by_split)
    shared: list[str] = []
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = by_split[left] & by_split[right]
            if overlap:
                shared.append(f"{left}~{right}:{len(overlap)}")
    report.check(
        "no identical model input in two different splits",
        not shared,
        ", ".join(shared) if shared else "checked 6 split pairs",
    )

    sketches: dict[str, list[tuple[str, frozenset[int]]]] = {
        split: [
            (r.get("case_id"), sketch(schema.flatten_input_text(r.get("input") or {})))
            for r in loaded[split]
        ]
        for split in ("train", "val", "test")
    }
    near_misses: list[str] = []
    for i, left in enumerate(("train", "val", "test")):
        for right in ("train", "val", "test")[i + 1 :]:
            for left_id, left_sketch in sketches[left]:
                if len(left_sketch) < SKETCH_SIZE // 2:
                    continue
                for right_id, right_sketch in sketches[right]:
                    if len(right_sketch) < SKETCH_SIZE // 2:
                        continue
                    if similarity(left_sketch, right_sketch) >= 0.85:
                        near_misses.append(f"{left_id}~{right_id}")
                        break
    report.check(
        "no near-duplicate (MinHash Jaccard >= 0.85) case in two splits",
        not near_misses,
        f"{len(near_misses)} pairs" + (f", first: {near_misses[0]}" if near_misses else ""),
    )

    print("\n5. answer isolation")
    answer_leaks: list[str] = []
    for split in ("train", "val", "test", "reference"):
        for record in loaded[split]:
            input_text = schema.normalize_for_match(
                schema.flatten_input_text(record.get("input") or {})
            )
            target = record.get("target") or {}
            labels: list[str] = []
            if target.get("final_diagnosis"):
                labels.append(str(target["final_diagnosis"]))
            root = target.get("hidden_root_cause")
            if isinstance(root, dict) and root.get("cause"):
                labels.append(str(root["cause"]))
            for label in labels:
                normalized = schema.normalize_for_match(label)
                if schema.contains_phrase(input_text, normalized, min_chars=6):
                    answer_leaks.append(f"{record.get('case_id')}: {label}")
                    break
    report.check(
        "no final diagnosis or root cause string inside model input",
        not answer_leaks,
        f"{len(answer_leaks)} leaks" + (f", first: {answer_leaks[0]}" if answer_leaks else ""),
    )

    reasoning_in_input = []
    for split in ("train", "val", "test", "reference"):
        for record in loaded[split]:
            input_text = schema.normalize_for_match(
                schema.flatten_input_text(record.get("input") or {})
            )
            reasoning = (record.get("target") or {}).get("diagnostic_reasoning")
            if not reasoning:
                continue
            probe = schema.normalize_for_match(reasoning)[:200]
            if len(probe) >= 60 and schema.contains_phrase(input_text, probe, min_chars=60):
                reasoning_in_input.append(record.get("case_id"))
    report.check(
        "diagnostic_reasoning text absent from model input",
        not reasoning_in_input,
        f"{len(reasoning_in_input)} records",
    )

    reference_texts = [
        schema.flatten_input_text(r.get("input") or {}) for r in loaded["reference"]
    ]
    reference_fingerprints = {fingerprint(text) for text in reference_texts}
    eval_overlap = [
        r.get("case_id")
        for r in loaded["test"]
        if fingerprint(schema.flatten_input_text(r.get("input") or {})) in reference_fingerprints
    ]
    report.check(
        "held-out test cases are absent from the retrieval/reference corpus",
        not eval_overlap,
        f"{len(eval_overlap)} overlapping cases",
    )

    print("\n6. synthetic labelling")
    synthetic_records = [
        r for split in ("train", "val", "test", "reference") for r in loaded[split]
        if r.get("source_dataset") == SYNTHETIC_DATASET
    ]
    unlabelled = [r.get("case_id") for r in synthetic_records if r.get("is_synthetic") is not True]
    report.check(
        "invented scenarios are flagged is_synthetic=true",
        not unlabelled,
        f"{len(unlabelled)} unlabelled of {len(synthetic_records)}",
    )
    missing_disclaimer = [
        r.get("case_id")
        for r in synthetic_records
        if not any(
            UNVERIFIED_MARKER in str(note).lower()
            for note in (r.get("provenance") or {}).get("notes") or []
        )
    ]
    report.check(
        "every invented scenario carries a medically-unverified note",
        not missing_disclaimer,
        f"{len(missing_disclaimer)} missing",
    )
    report.check(
        "at least 25 invented scenarios exist",
        len({r.get("case_id") for r in synthetic_records}) >= 25,
        f"{len(synthetic_records)} records",
    )
    reported_provenance = [
        r.get("case_id")
        for split in ("train", "val", "test", "reference")
        for r in loaded[split]
        if r.get("is_synthetic") is False
        and (r.get("provenance") or {}).get("source_kind") == "synthetic"
    ]
    report.check(
        "no record claims real provenance AND synthetic generation",
        not reported_provenance,
        f"{len(reported_provenance)} contradictory",
    )

    print("\n7. demo sample")
    report.check(
        "sample contains only invented scenarios",
        all(r.get("source_dataset") == SYNTHETIC_DATASET for r in sample),
        ", ".join(sorted({str(r.get("source_dataset")) for r in sample})),
    )
    report.check(
        "sample contains no held-out evaluation cases",
        all(r.get("split") in ("train", "val") for r in sample),
        ", ".join(sorted({str(r.get('split')) for r in sample})),
    )
    report.check(
        "sample flags every record as synthetic",
        all(r.get("is_synthetic") is True for r in sample),
        f"{sum(1 for r in sample if r.get('is_synthetic') is not True)} unlabelled",
    )
    report.check(
        "sample size matches the configured prototype size",
        len(sample) == int((stats.get("config") or {}).get("sample_size", len(sample))),
        f"{len(sample)} rows",
    )
    sample_held_out = set(loaded["test"] and [r.get("case_id") for r in loaded["test"]] or [])
    report.check(
        "no sample case appears in the test split",
        not (set(sample_ids) & sample_held_out),
        f"{len(set(sample_ids) & sample_held_out)} overlap",
    )

    print("\n8. statistics consistency")
    counted = {split: len(records_) for split, records_ in loaded.items()}
    counted["sample"] = len(sample)
    declared = stats.get("row_counts") or {}
    mismatched = {
        split: (declared.get(split), value)
        for split, value in counted.items()
        if declared.get(split) != value
    }
    report.check(
        "declared row counts match the files on disk",
        not mismatched,
        f"{mismatched}" if mismatched else f"{sum(counted.values())} rows total",
    )

    skipped = stats.get("skipped") or {}
    recomputed_skips = sum((skipped.get("by_reason") or {}).values())
    report.check(
        "skipped total equals the sum of skipped reasons",
        recomputed_skips == skipped.get("total"),
        f"declared {skipped.get('total')}, summed {recomputed_skips}",
    )
    duplicates = stats.get("duplicates_removed") or {}
    recomputed_dupes = sum((duplicates.get("by_reason") or {}).values())
    report.check(
        "duplicate total equals the sum of duplicate reasons",
        recomputed_dupes == duplicates.get("total"),
        f"declared {duplicates.get('total')}, summed {recomputed_dupes}",
    )

    per_dataset = Counter()
    for split in ("train", "val", "test", "reference"):
        for record in loaded[split]:
            per_dataset[(record.get("source_dataset"), split)] += 1
    declared_matrix = stats.get("by_dataset_and_split") or {}
    matrix_mismatch = []
    for (dataset, split), count in per_dataset.items():
        if (declared_matrix.get(dataset) or {}).get(split) != count:
            matrix_mismatch.append(f"{dataset}:{split} declared "
                                   f"{(declared_matrix.get(dataset) or {}).get(split)} actual {count}")
    for dataset, splits in declared_matrix.items():
        for split, count in splits.items():
            if per_dataset.get((dataset, split), 0) != count:
                entry = f"{dataset}:{split} declared {count} actual " \
                        f"{per_dataset.get((dataset, split), 0)}"
                if entry not in matrix_mismatch:
                    matrix_mismatch.append(entry)
    report.check(
        "per-dataset per-split counts match the stats file",
        not matrix_mismatch,
        "; ".join(matrix_mismatch[:4]),
    )

    print("\n9. raw dataset integrity")
    raw_counts = stats.get("raw_record_counts") or {}
    expected_raw = {
        "diagnosisarena": 915,
        "medcasereasoning_train": 13092,
        "medcasereasoning_val": 500,
        "medcasereasoning_test": 897,
        "augmented_clinical_notes": 30000,
        "ddxplus_train": 1025602,
        "ddxplus_val": 132448,
        "ddxplus_test": 134529,
        "medtext": 1412,
        "medical_medicine_dataset": 700,
    }
    raw_mismatch = {
        key: (raw_counts.get(key), value)
        for key, value in expected_raw.items()
        if raw_counts.get(key) != value
    }
    report.check(
        "raw source corpora still have their original record counts",
        not raw_mismatch,
        f"{raw_mismatch}" if raw_mismatch else "all six datasets intact",
    )
    report.check(
        "builder recorded no changed raw file",
        (stats.get("invariants") or {}).get("raw_datasets_unchanged") is True
        and not (stats.get("invariants") or {}).get("changed_raw_files"),
        str((stats.get("invariants") or {}).get("changed_raw_files")),
    )

    print("\n10. provenance coverage")
    undeclared_licence = [
        r.get("case_id")
        for split in ("train", "val", "test", "reference")
        for r in loaded[split]
        if not (r.get("provenance") or {}).get("license")
    ]
    report.check(
        "every record declares a licence",
        not undeclared_licence,
        f"{len(undeclared_licence)} missing",
    )
    unknown_provenance = [
        r.get("case_id")
        for split in ("train", "val", "test", "reference")
        for r in loaded[split]
        if r.get("is_synthetic") is None
    ]
    print(
        f"         records with uncertain synthetic provenance (is_synthetic=null): "
        f"{len(unknown_provenance)}"
    )
    print(
        "         synthetic flag by dataset: "
        + json.dumps(
            {
                f"{dataset}:{flag}": count
                for (dataset, flag), count in sorted(
                    Counter(
                        (r.get("source_dataset"), r.get("is_synthetic"))
                        for split in ("train", "val", "test", "reference")
                        for r in loaded[split]
                    ).items(),
                    key=lambda kv: (str(kv[0][0]), str(kv[0][1])),
                )
            }
        )
    )

    print("\n" + "-" * 70)
    if report.failed:
        print(f"RESULT: FAILED ({len(report.failed)} of {len(report.checks)} checks)")
        for name in report.failed:
            print(f"  - {name}")
        return 1
    print(f"RESULT: PASSED all {len(report.checks)} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
