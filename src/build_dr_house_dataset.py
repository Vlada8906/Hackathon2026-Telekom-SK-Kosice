"""Build the Dr. House dataset from the six raw corpora.

Usage
-----
    uv run --no-project --with pandas --with pyarrow python src/build_dr_house_dataset.py

The script is deliberately lightweight and reproducible:
  * fixed random seed (42) for all sampling;
  * streaming reads with a bounded reservoir per (dataset, split);
  * configurable prototype limits (default ~2.7k primary records);
  * no downloads, no new dependencies, no ``eval()``.

It never modifies the raw datasets: file sizes and mtimes are snapshotted before
and after the run and compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dr_house_loaders as loaders  # noqa: E402
import dr_house_schema as schema  # noqa: E402
import dr_house_synthetic as synthetic  # noqa: E402

SEED = 42

ABBREV = {
    "medcasereasoning": "mcr",
    "diagnosisarena": "arena",
    "augmented_clinical_notes": "acn",
    "ddxplus": "ddx",
    "medtext": "medtext",
    "medical_medicine_dataset": "medref",
    "synthetic_dr_house": "synth",
}

# When the same source record appears in more than one split, the split with the
# highest priority keeps it.  Evaluation integrity beats training volume.
SPLIT_PRIORITY = {"test": 3, "val": 2, "train": 1, "reference": 0}

# Deterministic order used when the same published source id appears twice.
DATASET_PRIORITY = {
    "medcasereasoning": 1,  # richest reasoning ground truth
    "diagnosisarena": 2,
    "augmented_clinical_notes": 3,
    "ddxplus": 4,
    "synthetic_dr_house": 5,
}

OUTPUT_FILES = {
    "train": "dr_house_train.jsonl",
    "val": "dr_house_val.jsonl",
    "test": "dr_house_test.jsonl",
    "reference": "dr_house_reference.jsonl",
    "sample": "dr_house_sample.jsonl",
    "stats": "dr_house_dataset_stats.json",
}


# --------------------------------------------------------------------------
# fingerprints
# --------------------------------------------------------------------------

SKETCH_SIZE = 64
SHINGLE_K = 5


def content_fingerprint(text: str) -> str:
    """Exact-content hash of the normalised model input."""
    normalized = schema.normalize_for_match(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def shingle_sketch(text: str, size: int = SKETCH_SIZE, k: int = SHINGLE_K) -> frozenset[int]:
    """Bottom-k MinHash sketch over word shingles (approximate Jaccard)."""
    tokens = schema.normalize_for_match(text).split()
    if not tokens:
        return frozenset()
    if len(tokens) < k:
        shingles = {" ".join(tokens)}
    else:
        shingles = {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
    hashes = sorted(
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
        for s in shingles
    )
    return frozenset(hashes[:size])


def sketch_similarity(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


# --------------------------------------------------------------------------
# central answer-leakage gate
# --------------------------------------------------------------------------

MIN_LEAK_LABEL_CHARS = 6


def answer_labels(record: dict[str, Any]) -> list[str]:
    """Reference answers that must never be visible in the model input."""
    target = record.get("target") or {}
    labels: list[str] = []
    if target.get("final_diagnosis"):
        labels.append(str(target["final_diagnosis"]))
    root = target.get("hidden_root_cause")
    if isinstance(root, dict) and root.get("cause"):
        labels.append(str(root["cause"]))
    return labels


def input_leaks_answer(record: dict[str, Any]) -> Optional[str]:
    """Return the leaked label, or ``None`` when the input is clean.

    This is a safety net, not the primary defence: each loader already removes
    answer-bearing fields.  A record caught here is dropped rather than edited,
    because deleting a clinical fact would falsify the case.
    """
    payload = record.get("input") or {}
    text = schema.normalize_for_match(schema.flatten_input_text(payload))
    for label in answer_labels(record):
        normalized = schema.normalize_for_match(label)
        if len(normalized) >= MIN_LEAK_LABEL_CHARS and schema.contains_phrase(
            text, normalized, min_chars=MIN_LEAK_LABEL_CHARS
        ):
            return label
    return None


# --------------------------------------------------------------------------
# streaming + sampling
# --------------------------------------------------------------------------

class SplitReservoir:
    """Deterministic bounded reservoir for one (dataset, split) pair."""

    __slots__ = ("limit", "rng", "kept", "seen")

    def __init__(self, limit: Optional[int], rng: random.Random) -> None:
        self.limit = limit
        self.rng = rng
        self.kept: list[dict[str, Any]] = []
        self.seen = 0

    def add(self, item: dict[str, Any]) -> None:
        if self.limit is not None and self.limit <= 0:
            return
        self.seen += 1
        if self.limit is None:
            self.kept.append(item)
            return
        if len(self.kept) < self.limit:
            self.kept.append(item)
            return
        index = self.rng.randrange(self.seen)
        if index < self.limit:
            self.kept[index] = item

    def items(self) -> list[dict[str, Any]]:
        if self.limit is not None and self.limit <= 0:
            return []
        return self.kept


@dataclass
class Candidate:
    record: dict[str, Any]
    source_key: Optional[tuple[str, str]]
    fingerprint: str
    sketch: frozenset[int]
    dataset: str
    split: str
    order: int


# --------------------------------------------------------------------------
# accounting
# --------------------------------------------------------------------------

@dataclass
class Ledger:
    loaded: Counter = field(default_factory=Counter)
    scanned: Counter = field(default_factory=Counter)
    kept: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)  # (dataset, split, kind)
    duplicates: Counter = field(default_factory=Counter)  # (dataset, split, reason)
    skip_samples: dict[tuple[str, str, str], list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def note_skip(self, dataset: str, split: str, kind: str, reason: str) -> None:
        self.skipped[(dataset, split, kind)] += 1
        bucket = self.skip_samples[(dataset, split, kind)]
        if len(bucket) < 3 and reason not in bucket:
            bucket.append(reason)


def count_raw_records(data_root: Path) -> dict[str, int]:
    """Cheap, exact record counts of the raw corpora (proves nothing was truncated)."""
    counts: dict[str, int] = {}

    arena = data_root / "diagnosisarena" / "data" / "test-00000-of-00001.parquet"
    if arena.exists():
        counts["diagnosisarena"] = loaders.pq.ParquetFile(arena).metadata.num_rows

    mcr_dir = data_root / "medcasereasoning" / "data"
    for split in ("train", "val", "test"):
        path = mcr_dir / f"{split}-00000-of-00001.parquet"
        if path.exists():
            counts[f"medcasereasoning_{split}"] = loaders.pq.ParquetFile(path).metadata.num_rows

    acn = data_root / "augmented-clinical-notes" / "augmented_notes_30K.jsonl"
    if acn.exists():
        with open(acn, "rb") as handle:
            counts["augmented_clinical_notes"] = sum(1 for line in handle if line.strip())

    for split in ("train", "val", "test"):
        path = data_root / "ddxplus" / loaders.DDX_RAW_FILES[split]
        if path.exists():
            with open(path, "rb") as handle:
                counts[f"ddxplus_{split}"] = max(sum(1 for _ in handle) - 1, 0)

    medtext = data_root / "MedText" / "medtext_2.csv"
    if medtext.exists():
        with open(medtext, "rb") as handle:
            counts["medtext"] = max(sum(1 for _ in handle) - 1, 0)

    medicine = data_root / "medical_medicine_dataset" / "medical_medicine_dataset.jsonl"
    if medicine.exists():
        with open(medicine, "rb") as handle:
            counts["medical_medicine_dataset"] = sum(1 for line in handle if line.strip())

    return counts


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------

def collect(
    ledger: Ledger,
    limits: dict[tuple[str, str], Optional[int]],
    rng: random.Random,
    batch_size: int,
    data_root: Path,
    scan_multiplier: int,
) -> list[Candidate]:
    """Stream every loader, reservoir-sampling each split independently.

    The loaders are told to stop after ``limit * scan_multiplier`` rows so we
    never read a 1M-row CSV end to end, yet the sample is drawn from a window
    wider than the target (which removes head-of-file ordering bias).
    """
    loaders.DATA_ROOT = data_root

    def projection(loader_dataset: str) -> dict[str, Optional[int]]:
        out: dict[str, Optional[int]] = {}
        for (dataset, split), value in limits.items():
            if dataset != loader_dataset:
                continue
            out[split] = None if value is None else max(value * scan_multiplier, value)
        return out

    dataset_streams = {
        "medcasereasoning": lambda: loaders.load_medcasereasoning(
            projection("medcasereasoning"), batch_size
        ),
        "diagnosisarena": lambda: loaders.load_diagnosisarena(
            projection("diagnosisarena"), batch_size
        ),
        "augmented_clinical_notes": lambda: loaders.load_augmented_clinical_notes(
            projection("augmented_clinical_notes"), batch_size
        ),
        "ddxplus": lambda: loaders.load_ddxplus(projection("ddxplus"), batch_size),
        "medtext": lambda: loaders.load_medtext(projection("medtext"), batch_size),
        "medical_medicine_dataset": lambda: loaders.load_medical_medicine_dataset(
            projection("medical_medicine_dataset"), batch_size
        ),
    }

    candidates: list[Candidate] = []
    order = 0
    reservoirs: dict[tuple[str, str], SplitReservoir] = {}

    for dataset, factory in dataset_streams.items():
        scanned: Counter = Counter()
        for item in factory():
            split = item.get("split") or "train"
            if item.get("record") is None:
                ledger.note_skip(
                    dataset,
                    split,
                    item.get("skip_kind") or "invalid",
                    item.get("skip") or "unspecified",
                )
                continue
            key = (dataset, split)
            reservoir = reservoirs.get(key)
            if reservoir is None:
                reservoir = SplitReservoir(limits.get(key), rng)
                reservoirs[key] = reservoir
            reservoir.add(item)
            scanned[split] += 1
        for split, count in scanned.items():
            ledger.scanned[(dataset, split)] += count

    for (dataset, split), reservoir in reservoirs.items():
        for item in reservoir.items():
            record = item["record"]
            leaked = input_leaks_answer(record)
            if leaked is not None:
                ledger.note_skip(
                    dataset,
                    record["split"],
                    "leakage",
                    f"reference answer appears in model input: {leaked}",
                )
                continue
            text = schema.flatten_input_text(record["input"])
            candidates.append(
                Candidate(
                    record=record,
                    source_key=item.get("source_key"),
                    fingerprint=content_fingerprint(text),
                    sketch=shingle_sketch(text),
                    dataset=record["source_dataset"],
                    split=record["split"],
                    order=order,
                )
            )
            order += 1
            ledger.loaded[(dataset, record["split"])] += 1

    return candidates


def deduplicate(candidates: list[Candidate], ledger: Ledger) -> list[Candidate]:
    """Remove exact duplicates and near duplicates that *cross* splits.

    Within a split, near-identical cases are legitimate diversity (DDXPlus
    generates many patients for the same pathology) and are kept.  What must
    never happen is the same or near-identical case appearing in two splits, so
    near-duplicate removal is deliberately cross-split only.
    """
    ordered = sorted(
        candidates,
        key=lambda c: (
            -SPLIT_PRIORITY[c.split],
            DATASET_PRIORITY.get(c.dataset, 99),
            c.order,
        ),
    )

    kept: list[Candidate] = []
    by_fingerprint: dict[str, Candidate] = {}
    by_source_key: dict[tuple[str, str], Candidate] = {}
    # Bucket near-duplicate comparisons by rough sketch size to avoid O(n^2).
    sketch_buckets: dict[int, list[Candidate]] = defaultdict(list)

    for candidate in ordered:
        exact = by_fingerprint.get(candidate.fingerprint)
        if exact is not None:
            ledger.duplicates[(candidate.dataset, candidate.split, "exact_duplicate")] += 1
            continue

        if candidate.source_key is not None:
            existing = by_source_key.get(candidate.source_key)
            if existing is not None:
                ledger.duplicates[(candidate.dataset, candidate.split, "shared_source_id")] += 1
                continue

        bucket = len(candidate.sketch) // 8
        near_dup = None
        if len(candidate.sketch) >= SKETCH_SIZE // 2:
            for key in (bucket - 1, bucket, bucket + 1):
                for other in sketch_buckets.get(key, ()):
                    if other.split == candidate.split:
                        continue
                    if sketch_similarity(candidate.sketch, other.sketch) >= 0.85:
                        near_dup = other
                        break
                if near_dup is not None:
                    break
        if near_dup is not None:
            ledger.duplicates[
                (candidate.dataset, candidate.split, "near_duplicate_across_splits")
            ] += 1
            continue

        by_fingerprint[candidate.fingerprint] = candidate
        if candidate.source_key is not None:
            by_source_key[candidate.source_key] = candidate
        sketch_buckets[bucket].append(candidate)
        kept.append(candidate)
        ledger.kept[(candidate.dataset, candidate.split)] += 1

    kept.sort(key=lambda c: c.order)
    return kept


def assign_case_ids(candidates: list[Candidate]) -> None:
    for candidate in candidates:
        record = candidate.record
        abbrev = ABBREV.get(record["source_dataset"], "src")
        seed_text = (
            f"{record['source_dataset']}|{record['source_id']}|{candidate.fingerprint}"
        )
        digest = hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:12]
        record["case_id"] = f"{abbrev}-{record['split']}-{digest}"


# --------------------------------------------------------------------------
# raw dataset immutability snapshot
# --------------------------------------------------------------------------

def snapshot_raw(data_root: Path) -> dict[str, list[int]]:
    snapshot: dict[str, list[int]] = {}
    for path in sorted(data_root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("dr_house_"):
            continue
        stat = path.stat()
        snapshot[str(path.relative_to(data_root))] = [stat.st_size, stat.st_mtime_ns]
    return snapshot


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=False))
            handle.write("\n")
            count += 1
    return count


def build_limits(args: argparse.Namespace) -> dict[tuple[str, str], Optional[int]]:
    return {
        ("medcasereasoning", "train"): args.mcr_train,
        ("medcasereasoning", "val"): args.mcr_val,
        ("medcasereasoning", "test"): args.mcr_test,
        ("ddxplus", "train"): args.ddx_train,
        ("ddxplus", "val"): args.ddx_val,
        ("ddxplus", "test"): args.ddx_test,
        ("augmented_clinical_notes", "train"): args.acn_train,
        ("augmented_clinical_notes", "val"): args.acn_val,
        ("augmented_clinical_notes", "test"): args.acn_test,
        ("diagnosisarena", "test"): args.arena_test,
        ("medtext", "reference"): args.reference_medtext,
        ("medical_medicine_dataset", "reference"): args.reference_medicine,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Dr. House dataset from the raw corpora (no training).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=400)

    parser.add_argument("--mcr-train", type=int, default=800)
    parser.add_argument("--mcr-val", type=int, default=150)
    parser.add_argument("--mcr-test", type=int, default=150)

    parser.add_argument("--ddx-train", type=int, default=600)
    parser.add_argument("--ddx-val", type=int, default=100)
    parser.add_argument("--ddx-test", type=int, default=100)

    parser.add_argument("--acn-train", type=int, default=400)
    parser.add_argument("--acn-val", type=int, default=100)
    parser.add_argument("--acn-test", type=int, default=100)

    parser.add_argument("--arena-test", type=int, default=150)
    parser.add_argument("--reference-medtext", type=int, default=200)
    parser.add_argument("--reference-medicine", type=int, default=400)
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument(
        "--scan-multiplier",
        type=int,
        default=4,
        help="read up to limit*this rows per split before reservoir sampling",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    started = time.time()

    data_root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    if not data_root.is_dir():
        print(f"ERROR: data root not found: {data_root}", file=sys.stderr)
        return 2

    before = snapshot_raw(data_root)

    rng = random.Random(args.seed)
    ledger = Ledger()
    limits = build_limits(args)

    print(f"[1/5] loading raw datasets from {data_root} (streaming, seed={args.seed})")
    candidates = collect(ledger, limits, rng, args.batch_size, data_root, args.scan_multiplier)
    print(f"      candidates loaded: {len(candidates)}")

    print("[2/5] deduplicating and enforcing split hygiene")
    primary = deduplicate(candidates, ledger)

    # Synthetic scenarios are added after dedup so they can never be dropped by
    # an accidental collision with a real record, and never share a split key.
    synth_records, synth_skipped = synthetic.build_synthetic_records()
    synth_candidates: list[Candidate] = []
    for offset, record in enumerate(synth_records):
        text = schema.flatten_input_text(record["input"])
        synth_candidates.append(
            Candidate(
                record=record,
                source_key=("synthetic", record["source_id"] or str(offset)),
                fingerprint=content_fingerprint(text),
                sketch=shingle_sketch(text),
                dataset=record["source_dataset"],
                split=record["split"],
                order=len(candidates) + offset,
            )
        )
    for skip in synth_skipped:
        ledger.note_skip("synthetic_dr_house", "train", "invalid", skip["reason"])

    print("[3/5] assigning case ids")
    assign_case_ids(primary)
    assign_case_ids(synth_candidates)

    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in primary:
        splits[candidate.record["split"]].append(candidate.record)
    for candidate in synth_candidates:
        splits[candidate.record["split"]].append(candidate.record)

    for split in splits:
        splits[split].sort(key=lambda r: r["case_id"])

    reference_records = splits.pop("reference", [])

    # Demo sample: invented scenarios from the training split only.
    sample: list[dict[str, Any]] = [
        record
        for record in sorted(splits.get("train", []), key=lambda r: r["case_id"])
        if record["source_dataset"] == "synthetic_dr_house"
    ][: args.sample_size]

    print("[4/5] writing outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for split in ("train", "val", "test"):
        path = out_dir / OUTPUT_FILES[split]
        written[split] = write_jsonl(path, splits.get(split, []))
    written["reference"] = write_jsonl(out_dir / OUTPUT_FILES["reference"], reference_records)
    written["sample"] = write_jsonl(out_dir / OUTPUT_FILES["sample"], sample)

    after = snapshot_raw(data_root)
    raw_unchanged = before == after
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    raw_counts = count_raw_records(data_root)

    by_dataset_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for split in ("train", "val", "test"):
        for record in splits.get(split, []):
            by_dataset_split[record["source_dataset"]][split] += 1
    for record in reference_records:
        by_dataset_split[record["source_dataset"]]["reference"] += 1

    stats = {
        "schema_version": schema.SCHEMA_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "runtime_seconds": round(time.time() - started, 2),
        "config": {
            "data_root": str(data_root),
            "out_dir": str(out_dir),
            "batch_size": args.batch_size,
            "limits": {f"{d}:{s}": v for (d, s), v in limits.items()},
            "sample_size": args.sample_size,
        },
        "outputs": {name: str(out_dir / filename) for name, filename in OUTPUT_FILES.items()},
        "row_counts": {
            "train": written.get("train", 0),
            "val": written.get("val", 0),
            "test": written.get("test", 0),
            "reference": written.get("reference", 0),
            "sample": written.get("sample", 0),
        },
        "by_dataset_and_split": {k: dict(sorted(v.items())) for k, v in sorted(by_dataset_split.items())},
        "loaded_by_dataset_and_split": {
            f"{d}:{s}": c for (d, s), c in sorted(ledger.loaded.items())
        },
        "raw_record_counts": raw_counts,
        "rows_scanned_by_dataset_and_split": {
            f"{d}:{s}": c for (d, s), c in sorted(ledger.scanned.items())
        },
        "skipped": {
            "total": sum(ledger.skipped.values()),
            "by_reason": {
                f"{d}:{s}:{kind}": count
                for (d, s, kind), count in sorted(ledger.skipped.items())
            },
            "examples": {
                f"{d}:{s}:{kind}": reasons
                for (d, s, kind), reasons in sorted(ledger.skip_samples.items())
            },
        },
        "duplicates_removed": {
            "total": sum(ledger.duplicates.values()),
            "by_reason": {
                f"{d}:{s}:{reason}": count
                for (d, s, reason), count in sorted(ledger.duplicates.items())
            },
        },
        "invariants": {
            "raw_datasets_unchanged": raw_unchanged,
            "changed_raw_files": changed,
            "evaluation_corpus_is_diagnosisarena_only_in_test": all(
                record["source_dataset"] != "diagnosisarena" or record["split"] == "test"
                for split in ("train", "val")
                for record in splits.get(split, [])
            ),
            "reference_split_has_no_supervised_labels": all(
                record["record_type"] != "patient_case" for record in reference_records
            ),
            "sample_is_synthetic_only": all(
                record["is_synthetic"] is True
                and record["source_dataset"] == "synthetic_dr_house"
                for record in sample
            ),
        },
        "provenance_notes": {
            "medcasereasoning": "real published PMC case reports, MIT",
            "diagnosisarena": "real de-identified published cases, MIT, EVALUATION ONLY",
            "augmented_clinical_notes": "PMC notes real; dialogue GPT-3.5; summary GPT-4; MIT",
            "ddxplus": "fully synthetic, CC-BY-4.0, gated research licence",
            "medtext": "synthetic GPT-4 Q&A, CC-BY-4.0, auxiliary reference",
            "medical_medicine_dataset": "compiled drug reference, MIT, auxiliary reference",
            "synthetic_dr_house": "hand-written, medically UNVERIFIED, project-internal",
        },
    }

    stats_path = out_dir / OUTPUT_FILES["stats"]
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[5/5] summary")
    for split in ("train", "val", "test", "reference", "sample"):
        print(f"      {split:10} {written.get(split, 0):6} rows")
    print(f"      skipped    {stats['skipped']['total']:6}")
    print(f"      duplicates {stats['duplicates_removed']['total']:6}")
    print(f"      raw datasets unchanged: {raw_unchanged}")
    if changed:
        print(f"      WARNING: changed raw files: {changed}", file=sys.stderr)
    print(f"      stats -> {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
