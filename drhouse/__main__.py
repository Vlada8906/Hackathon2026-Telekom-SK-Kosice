"""Command line interface for the Dr. House prototype.

    python -m drhouse build   --stage all
    python -m drhouse analyze --vignette "..." --med Olanzapine
    python -m drhouse demo    --limit 2
    python -m drhouse eval    --limit 60
    python -m drhouse doctor
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from drhouse import config
from drhouse.build import stage1_pairs, stage2_medication
from drhouse.engine import prompts, reasoner


def _print(obj) -> None:
    if isinstance(obj, str):
        print(obj)
    else:
        print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_build(args: argparse.Namespace) -> int:
    out = config.ensure_out_dir()
    counts: dict[str, int] = {}
    stages = {"1", "2", "3"} if args.stage == "all" else {args.stage}

    if "1" in stages:
        counts.update(
            stage1_pairs.build_all(
                out,
                ddxplus_limit=args.ddx_limit,
                medcase_limit=args.medcase_limit,
                med_limit=args.notes_limit,
            )
        )
    if "2" in stages:
        counts.update(
            stage2_medication.build_all(
                out, med_limit=args.notes_limit, medtext_limit=args.medtext_limit
            )
        )

    _print({"out_dir": str(out), "files": counts, "total": sum(counts.values())})
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    ctx = reasoner.build_context(
        args.vignette,
        medications=args.med or [],
        prior_conditions=args.condition or [],
        source="cli",
    )
    language = prompts.LANGUAGE_ENGLISH if args.english else prompts.LANGUAGE_SLOVAK
    result = reasoner.analyze(ctx, language=language, use_retrieval=not args.no_retrieval)
    _print(result.to_dict())
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from drhouse.eval import stage3

    ids = [int(x) for x in args.case.split(",")] if args.case else None
    _print(stage3.demo(case_ids=ids, limit=args.limit))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from drhouse.eval import stage3

    results = stage3.evaluate(limit=args.limit)
    summary = stage3.summarize(results)
    if args.save:
        stage3.save(results, Path(args.save))
    _print({"summary": summary, "saved": args.save or None})
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    from drhouse.build import dataset

    def progress(family: str, total: int) -> None:
        print(f"  {family:<22} {total:>7}", file=sys.stderr)

    stats = dataset.build_dataset(
        config.DATA_DIR,
        ddx_limit=args.ddx_limit,
        medcase_limit=args.medcase_limit,
        notes_limit=args.notes_limit,
        med_limit=args.notes_limit,
        medtext_limit=args.medtext_limit,
        val_ratio=args.val_ratio,
        sample_size=args.sample,
        seed=args.seed,
        include_manual=not args.no_manual,
        progress=progress,
    )
    _print(
        {
            "out_dir": str(config.DATA_DIR),
            **stats.to_dict(),
        }
    )
    if args.examples:
        _print_examples(config.DATA_DIR / dataset.SAMPLE_FILE, args.examples)
    return 0


def _print_examples(path: Path, count: int) -> None:
    """Show a couple of samples so the shape can be eyeballed."""
    from drhouse.build.common import read_jsonl

    for row in read_jsonl(path, limit=count):
        meta = row.get("meta") or {}
        print("\n" + "=" * 78)
        print(f"{meta.get('family')}  |  stage {meta.get('stage')}  |  {meta.get('topic', '')}")
        print("=" * 78)
        for message in row["messages"]:
            role = message["role"]
            if role == "system":
                continue
            body = message["content"]
            print(f"\n[{role.upper()}]\n{body[:900]}")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check that data, artifacts and configuration are usable."""
    from drhouse.loaders import arena, ddxplus, medcase, medtext, meds
    from drhouse.loaders.clinical_notes import iter_notes

    checks: list[dict] = []

    def check(name: str, fn) -> None:
        try:
            checks.append({"check": name, "ok": True, "detail": str(fn())})
        except Exception as exc:  # noqa: BLE001 - diagnostics must never crash
            checks.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})

    check("data dir", lambda: f"{config.DATA_DIR} exists={config.DATA_DIR.exists()}")
    check("ddxplus", lambda: next(ddxplus.iter_cases(limit=1)).pathology)
    check("clinical notes", lambda: next(iter_notes(limit=1)).idx)
    check("medcase", lambda: next(medcase.iter_case_reasonings("train", limit=1)).final_diagnosis)
    check("medtext", lambda: next(medtext.iter_medtext(limit=1)).has_management)
    check("arena", lambda: next(arena.iter_arena(limit=1)).right_option)
    check("medicines kb", lambda: len(meds.load_medicines()))
    check("mined reactions", lambda: len(meds.build_reaction_index()))

    provider = config.provider()
    if provider != "offline":
        check("perun key", lambda: "configured" if config.perun_key() else "missing")
        check("perun endpoint", lambda: f"{config.perun_base_url()} model={config.perun_model()}")
        check("perun models", lambda: _perun_models_check())
        check("groq key", lambda: "configured" if config.api_key() else "missing")
        check("groq endpoint", lambda: f"{config.base_url()} model={config.model()}")

    _print(
        {
            "engine": "offline" if config.offline() else "llm",
            "primary_provider": provider,
            "perun": {
                "base_url": config.perun_base_url(),
                "model": config.perun_model(),
                "key": "configured" if config.perun_key() else "missing",
            },
            "groq_fallback": {
                "base_url": config.base_url(),
                "model": config.model(),
                "key": "configured" if config.api_key() else "missing",
            },
            "timeout_s": config.PROVIDER_TIMEOUT,
            "checks": checks,
            "all_ok": all(c["ok"] for c in checks),
        }
    )
    return 0 if all(c["ok"] for c in checks) else 1


def _perun_models_check() -> str:
    """Ask Perun's /models endpoint and confirm the configured model exists."""
    import json as _json
    import urllib.request

    key = config.perun_key()
    if not key:
        raise RuntimeError("PERUN_API_KEY is not set")

    request = urllib.request.Request(
        config.perun_base_url() + "/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=config.PROVIDER_TIMEOUT) as response:
        payload = _json.loads(response.read().decode("utf-8"))

    available = sorted(str(m.get("id", "")) for m in payload.get("data", []))
    wanted = config.perun_model()
    if wanted not in available:
        raise RuntimeError(f"{wanted} not offered; available: {', '.join(available)}")
    return f"{wanted} available ({len(available)} models)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="drhouse", description="Dr. House — diagnostic challenger")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build training artefacts for the three stages")
    p_build.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    p_build.add_argument("--ddx-limit", type=int, default=20000)
    p_build.add_argument("--medcase-limit", type=int, default=6000)
    p_build.add_argument("--notes-limit", type=int, default=30000)
    p_build.add_argument("--medtext-limit", type=int, default=1412)
    p_build.set_defaults(func=cmd_build)

    p_analyze = sub.add_parser("analyze", help="run the funnel on a free-text vignette")
    p_analyze.add_argument("--vignette", required=True)
    p_analyze.add_argument("--med", action="append", help="current medication (repeatable)")
    p_analyze.add_argument("--condition", action="append", help="treated condition (repeatable)")
    p_analyze.add_argument("--english", action="store_true", help="answer in English")
    p_analyze.add_argument("--no-retrieval", action="store_true", help="skip precedent retrieval")
    p_analyze.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="Before/After cards for judges")
    p_demo.add_argument("--limit", type=int, default=2)
    p_demo.add_argument("--case", help="comma-separated DiagnosisArena case ids")
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("eval", help="score BASE vs HOUSE on DiagnosisArena")
    p_eval.add_argument("--limit", type=int, default=60)
    p_eval.add_argument("--save", help="write the full result set to this JSON path")
    p_eval.set_defaults(func=cmd_eval)

    p_doctor = sub.add_parser("doctor", help="verify data and configuration")
    p_doctor.set_defaults(func=cmd_doctor)

    p_dataset = sub.add_parser(
        "dataset", help="build the unified train/val/sample corpus (Stage 1 + Stage 2)"
    )
    p_dataset.add_argument("--ddx-limit", type=int, default=20000)
    p_dataset.add_argument("--medcase-limit", type=int, default=6000)
    p_dataset.add_argument("--notes-limit", type=int, default=4000)
    p_dataset.add_argument("--medtext-limit", type=int, default=1412)
    p_dataset.add_argument("--val-ratio", type=float, default=0.1)
    p_dataset.add_argument("--sample", type=int, default=25)
    p_dataset.add_argument("--seed", type=int, default=13)
    p_dataset.add_argument(
        "--no-manual", action="store_true", help="skip the hand-written cases"
    )
    p_dataset.add_argument(
        "--examples", type=int, default=2, help="print N samples after building"
    )
    p_dataset.set_defaults(func=cmd_dataset)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
