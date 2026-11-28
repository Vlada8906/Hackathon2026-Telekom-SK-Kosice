#!/usr/bin/env python3
"""Dr.House - trening a evaluacia modelu skrytej priciny.

    python3 src/train_dr_house.py              # baseline nad datami ako su ("leaky")
    python3 src/train_dr_house.py --deleak     # po odstraneni unikovych kanalov
    python3 src/train_dr_house.py --tier all   # + tier1 (slovakbert LoRA, vyzaduje torch)

DOVOD, PRECO SA SKORE NEDEJE BRAT DOSLOVNE: dataset ma 14 zivotnych sablon a
14 tried, pricom kazda trieda = jedna sablona. Kazdy nahodny split preto obsahuje
vsetkych 14 tried a model ich iba rozpozna -> val accuracy je strukturalne 1.0
bez ohladu na to, ci ide o skutocne usudzovanie. Skript preto k accuracy pridava
diagnostiku (odolnost voci zmene formulacie, podiel vstreknutych priznakov,
krytie odleakovaneho pohladu), ktora tento rozdiel ukaze.

Vystupy: runs/<ts>_<view>_<tier>/{config,metrics,diagnostics}.json,
predictions_val.jsonl, confusion_matrix.csv, report.md
"""
import argparse, csv, json, random, sys, time, unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lifestyle_synthesis as L  # noqa: E402

Row = dict[str, Any]
Labeled = list[str]
DATA, TARGET, SPLIT_MARK = ROOT / "data", "skutocna_pricina", " Pravidelne u\u017e\u00edva:"
STOP = set("ktore ktory ktora pocas kazdy kazde cely celym velmi alebo takto preto bez tak aby".split())
# Synonymicke zameny - testuju, ci sa model uci vyznam alebo presnu formulaciu.
SYN = {"plesen": "plesnive steny", "kavu": "kofein", "kava": "kofein", "kofeinom": "stimulantom",
       "energeticke": "stimulacne", "alkohol": "etanol", "vino": "etanol", "prachu": "prachovych castic",
       "chemia": "rozpustidla", "liek": "farmaceutikum", "doplnok": "nutraceutikum",
       "spanok": "spankovy rezim", "spal": "odpocival", "koleno": "klb", "hlava": "hlavne bolesti"}


def norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()


def load(split: str) -> list[Row]:
    p = DATA / f"dr_house_{split}.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def variant_of(row: Row) -> str:
    """Skupina formulacie; '' ak text nie je znamy variant (napr. doplnena medikacia)."""
    text = row["zivot_posledny_tyzden"].split(SPLIT_MARK)[0]
    return L.variant_group(text)


def variants_disjoint(tr: list[Row], va: list[Row]) -> dict[str, Any]:
    """Overi, ci sa ziadna konkretna formulacia nEvyskytuje sucasne v train aj val."""
    tr_v = {variant_of(r) for r in tr} - {""}
    va_v = {variant_of(r) for r in va} - {""}
    shared = tr_v & va_v
    return {"train_variants": len(tr_v), "val_variants": len(va_v), "shared_variants": len(shared),
            "disjoint": not shared, "examples_shared": sorted(shared)[:5]}


TRIG_SYMPTOMS = {norm(s) for s in L.ALL_SYMPTOM_FORMS}
TEMPLATE_OF = {t["skutocna"]: t["zivot"].split(";")[0] for t in L.TRIGGERS}


def features(rows: Iterable[Row], deleak: bool) -> list[str]:
    """Vstup modelu. ai_hlavna_pricina a navrh_liekov sa NIKDY nepouzivaju ako vstup."""
    out: list[str] = []
    for r in rows:
        sym = [s for s in r["symptomy"] if not (deleak and norm(s) in TRIG_SYMPTOMS)]
        ziv = r["zivot_posledny_tyzden"].split(SPLIT_MARK)[0]
        chron = " | ".join(r["chronicke_ochorenia"])
        out.append(" | ".join(sym) + " || " + ziv + " || " + chron + " || " + r["diagnoza"])
    return out


def corrupt(text: str, rng: random.Random, p_drop: float, p_swap: float) -> str:
    words = [SYN.get(w.lower(), w) if rng.random() < p_swap else w for w in text.split()]
    return " ".join(w for w in words if rng.random() > p_drop)


def tfidf_pipeline(seed: int) -> Any:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    feats = FeatureUnion(cast(Any, [
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, strip_accents="unicode"))]))
    return Pipeline([("f", feats), ("m", LogisticRegression(max_iter=3000, C=4.0,
                                                           class_weight="balanced", random_state=seed))])


def topk(proba: Any, classes: Sequence[str], k: int = 3) -> list[list[list[Any]]]:
    order = proba.argsort(axis=1)[:, ::-1][:, :k]
    return [[[str(classes[i]), round(float(proba[n, i]), 4)] for i in row] for n, row in enumerate(order)]


def score(y_true: Labeled, y_pred: Labeled, classes: Sequence[str]) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    res = precision_recall_fscore_support(y_true, y_pred, labels=list(classes), zero_division=0)
    p, r, f, s = (list(map(float, cast(Any, res[0]))), list(map(float, cast(Any, res[1]))),
                  list(map(float, cast(Any, res[2]))), list(map(int, cast(Any, res[3]))))
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "per_class": {str(c): {"precision": round(p[i], 4), "recall": round(r[i], 4),
                                   "f1": round(f[i], 4), "support": s[i]}
                          for i, c in enumerate(classes)}}


def diagnostics(model: Any, tr: list[Row], va: list[Row], yva: Labeled,
                deleak: bool, seed: int) -> dict[str, Any]:
    """Meria, ci model pozna vyznam alebo iba zapamatal formulaciu."""
    rng = random.Random(seed)
    Xva = features(va, deleak)
    out: dict[str, Any] = {"robustness": {}}
    for name, kw in (("clean", dict(p_drop=0.0, p_swap=0.0)),
                     ("synonym_swap", dict(p_drop=0.0, p_swap=0.6)),
                     ("word_dropout_30", dict(p_drop=0.3, p_swap=0.0)),
                     ("swap_plus_dropout", dict(p_drop=0.3, p_swap=0.6))):
        out["robustness"][name] = round(float(model.score([corrupt(x, rng, **kw) for x in Xva], yva)), 4)

    x_tr = features(tr, deleak)
    tv = round(float(model.score(Xva, yva)), 4)
    tpl_tr = {variant_of(r) or "?" for r in tr}
    overlap = sum(1 for r in va if (variant_of(r) or "?") in tpl_tr)
    out["template_overlap_train_val"] = round(overlap / len(va), 4)

    # KLUCOVA ABLACIA: kolko informacie nesu klinicke polia same, bez zivot textu.
    for name, fn in (
            ("len_diagnoza", lambda r: r["diagnoza"]),
            ("symptomy_deleaked", lambda r: " | ".join(s for s in r["symptomy"] if norm(s) not in TRIG_SYMPTOMS)),
            ("klinicke_bez_zivota", lambda r: " | ".join(s for s in r["symptomy"] if norm(s) not in TRIG_SYMPTOMS)
                                               + " || " + " | ".join(r["chronicke_ochorenia"]) + " || " + r["diagnoza"])):
        m = tfidf_pipeline(seed).fit([fn(r) for r in tr], [r[TARGET] for r in tr])
        out.setdefault("clinical_only_ablation", {})[name] = round(float(m.score([fn(r) for r in va], yva)), 4)

    honest = out["clinical_only_ablation"]["klinicke_bez_zivota"]
    n_form = len({r["zivot_posledny_tyzden"].split(SPLIT_MARK)[0] for r in tr + va})
    out["verdict"] = (
        f"MEMOROVANIE FORMULACIE: valnost {tv} je nafuknuta, lebo z {n_form} formulacii zivotnej "
        f"situacie je {round(out['template_overlap_train_val'] * 100)} % pritomnych aj v tréne. "
        f"Bez zivot textu model dosiahne {honest}; to je realna generalizacia tohoto datasetu. "
        "Cislo, ktore treba citovat, je variant_disjoint.accuracy."
        if tv >= 0.99 and out["template_overlap_train_val"] >= 0.99
        else f"CISTEJSIE: val presnost {tv} pri overlap {out['template_overlap_train_val']}; "
             f"bez zivot textu {honest}.")

    keep_idx = [i for i, r in enumerate(va) if any(norm(s) not in TRIG_SYMPTOMS for s in r["symptomy"])]
    if keep_idx:
        pred = [str(model.predict([Xva[i]])[0]) for i in keep_idx]
        sub = score([yva[i] for i in keep_idx], pred, sorted(set(yva)))
        out["deleaked_symptoms_only"] = {"n": len(keep_idx),
                                         "coverage": round(len(keep_idx) / len(va), 4),
                                         "accuracy": sub["accuracy"], "macro_f1": sub["macro_f1"]}

    share = [sum(norm(s) in TRIG_SYMPTOMS for s in r["symptomy"]) / max(len(r["symptomy"]), 1) for r in va]
    out["trigger_symptom_share_median"] = round(sorted(share)[len(share) // 2], 4)
    out["unique_symptom_sets"] = len({tuple(sorted(r["symptomy"])) for r in tr + va})
    out["unique_zivot_templates"] = len({r["zivot_posledny_tyzden"].split(SPLIT_MARK)[0] for r in tr + va})
    out["unique_ai_texts"] = len({r["ai_hlavna_pricina"] for r in tr + va})
    out["_x_tr"] = x_tr
    return out


def train_lora(Xtr: list[str], ytr: Labeled, Xva: list[str], epochs: int, seed: int) -> Any:
    """Tier 1 - LoRA nad slovenskym encoderom (MPS). Bez torch/peft sa nezapne."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise SystemExit(f"Tier 1 vyzaduje torch+transformers+peft ({e}).\n"
                         "  .venv/bin/pip install torch==2.8.0 transformers==4.46.3 peft==0.14.0 "
                         "accelerate==1.1.1 sentencepiece==0.2.2")
    ckpt = "gerulata/slovakbert"
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ckpt)
    idx = {c: i for i, c in enumerate(sorted(set(ytr)))}
    model = get_peft_model(AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=len(idx)),
                           LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.1,
                                      target_modules=["query", "value"])).to(dev)

    def enc(texts: Sequence[str], labels: Optional[Sequence[str]] = None) -> Any:
        b = tok(texts, truncation=True, padding=True, max_length=192, return_tensors="pt").to(dev)
        if labels is not None:
            b["labels"] = torch.tensor([idx[y] for y in labels], device=dev)
        return b

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    torch.manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr)).tolist()
        losses: list[float] = []
        for i in range(0, len(Xtr) - 7, 8):
            b = perm[i:i + 8]
            loss = model(**enc([Xtr[j] for j in b], [ytr[j] for j in b])).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(float(loss.item()))
        print(f"  epoch {ep + 1}/{epochs} loss={sum(losses) / max(len(losses), 1):.4f}")
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xva), 32):
            outs.append(torch.softmax(model(**enc(Xva[i:i + 32])).logits, dim=-1).cpu())
    return torch.cat(outs).numpy()


def variant_disjoint_eval(tr: list[Row], va: list[Row], deleak: bool, seed: int) -> dict[str, Any]:
    """Trenuj len na formulaciach, ktore sa vo val NEvyskytuju, a testuj na val.

    Toto je jedine cislo, ktore hovori o generalizacii na novu formulaciu:
    model nesmie mat v tréne ani jednu z val skupin variantov.
    """
    val_groups = {variant_of(r) for r in va} - {""}
    sub = [r for r in tr if (variant_of(r) or "?") not in val_groups]
    if len(sub) < 100 or len({r[TARGET] for r in sub}) < 5:
        return {"n_train": len(sub), "skipped": "malo trénovacích dát po vyradení val formulácií"}
    m = tfidf_pipeline(seed).fit(features(sub, deleak), [r[TARGET] for r in sub])
    yva = [r[TARGET] for r in va]
    pred = list(m.predict(features(va, deleak)))
    return {"n_train": len(sub), "n_val": len(va),
            "removed_groups": len(val_groups),
            "accuracy": round(sum(p == g for p, g in zip(pred, yva)) / len(yva), 4),
            "classes_in_train": len({r[TARGET] for r in sub})}


def run(tier: str, deleak: bool, epochs: int, seed: int, outdir: Path) -> dict[str, Any]:
    t0 = time.time()
    tr, va = load("train"), load("val")
    Xtr, Xva = features(tr, deleak), features(va, deleak)
    ytr: Labeled = [r[TARGET] for r in tr]
    yva: Labeled = [r[TARGET] for r in va]
    classes = sorted(set(ytr) | set(yva))
    view = "deleaked" if deleak else "leaky"
    print(f"[{view}] train={len(Xtr)} val={len(Xva)} tried={len(classes)}")

    model = tfidf_pipeline(seed).fit(Xtr, ytr)
    ypred, proba = model.predict(Xva), model.predict_proba(Xva)
    res = score(yva, ypred, classes)
    t3 = topk(proba, classes)
    res["top3_accuracy"] = round(sum(yva[i] in [c for c, _ in t3[i]] for i in range(len(yva))) / len(yva), 4)

    # --- naive-AI baselines -------------------------------------------------
    # ai_hlavna_pricina je povrchna hypoteza. Jeho text sa v tréne mapuje 1:1 na gold,
    # takze predikcia "najcastejsi gold pre ten isty AI text" je identitny oracle
    # (accuracy 1.0, beat-naive 0.0 z konstrukcie). Preto baseline pocitame z
    # POVRCHNEJ KATEGORIE (L.SURFACE_BY_TEXT: 5 kategorii na 14 pricin), ktora je
    # skutocne naivna a vieme ju prekonat.
    def _maj_map(key_fn: Callable[[Row], str]) -> dict[str, str]:
        acc: dict[str, Counter[str]] = {}
        for r in tr:
            acc.setdefault(key_fn(r), Counter())[r[TARGET]] += 1
        return {k: v.most_common(1)[0][0] for k, v in acc.items()}

    def _surface(r: Row) -> str:
        return L.SURFACE_BY_TEXT.get(r["ai_hlavna_pricina"], "nezname")

    by_identity = _maj_map(lambda r: r["ai_hlavna_pricina"])
    by_surface = _maj_map(_surface)
    y_ident = [by_identity.get(r["ai_hlavna_pricina"], classes[0]) for r in va]
    y_ai = [by_surface.get(_surface(r), classes[0]) for r in va]

    def _rate(pairs: Iterable[tuple[bool, bool]]) -> float:
        pairs = list(pairs)
        return round(sum(1 for x, y in pairs if x and y) / max(len(pairs), 1), 4)

    res["surface_distractor_rate"] = round(
        sum(1 for r in va if r[TARGET] != r["ai_hlavna_pricina"]) / len(va), 4)
    res["naive_ai_guess_kind"] = "surface_category(L.SURFACE_BY_TEXT) -> majority gold"
    res["naive_ai_accuracy"] = round(sum(a == g for a, g in zip(y_ai, yva)) / len(yva), 4)
    res["naive_ai_accuracy_identity_leak"] = round(
        sum(a == g for a, g in zip(y_ident, yva)) / len(yva), 4)
    res["majority_accuracy"] = round(max(Counter(ytr).values()) / len(ytr), 4)
    res["random_accuracy"] = round(1 / len(classes), 4)
    # naivna baseline sa myli, ale model trafil spravnu skrytu pricinu
    res["beat_naive_rate"] = _rate((p == g, a != g) for p, g, a in zip(ypred, yva, y_ai))
    # najsilnejsia formulacia: model trafil a povrchna AI hypoteza bola ina ako gold
    res["beat_surface_distractor_rate"] = _rate(
        (p == g, r["ai_hlavna_pricina"] != g) for p, g, r in zip(ypred, yva, va))
    res["beat_naive_identity_rate"] = _rate(
        (p == g, a != g) for p, g, a in zip(ypred, yva, y_ident))
    # pokrytie: podiel val vzoriek, kde vobec existuje priestor baseline prekonat
    res["beatable_share"] = round(sum(1 for a, g in zip(y_ai, yva) if a != g) / len(yva), 4)
    res.update({"view": view, "tier": tier, "n_train": len(Xtr), "n_val": len(Xva),
                "classes": classes, "seed": seed, "seconds": round(time.time() - t0, 1)})

    diag = diagnostics(model, tr, va, yva, deleak, seed)
    diag.pop("_x_tr", None)
    diag["variant_disjoint"] = variant_disjoint_eval(tr, va, deleak, seed)
    diag["splits_disjoint"] = variants_disjoint(tr, va)
    if tier in ("all", "tier1"):
        p1 = train_lora(Xtr, ytr, Xva, epochs, seed)
        res["tier1"] = score(yva, [classes[i] for i in p1.argmax(axis=1)], classes)

    outdir.mkdir(parents=True, exist_ok=True)
    res["confusion_matrix"] = {"labels": classes,
                               "matrix": [[sum(1 for a, b in zip(yva, ypred) if a == g and b == p)
                                           for p in classes] for g in classes]}
    for name, obj in (("metrics", res), ("diagnostics", diag)):
        (outdir / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "config.json").write_text(json.dumps(
        {"tier": tier, "view": view, "deleak": deleak, "seed": seed, "epochs": epochs,
         "model": "tfidf(word1-2 + char_wb2-5) + LogisticRegression(C=4)",
         "n_train": len(Xtr), "n_val": len(Xva)}, ensure_ascii=False, indent=2), encoding="utf-8")

    with (outdir / "predictions_val.jsonl").open("w", encoding="utf-8") as fh:
        for i, r in enumerate(va):
            row_out: dict[str, Any] = {
                "id_pacienta": r["id_pacienta"], "gold_skutocna_pricina": yva[i],
                "gold_diagnoza": r["diagnoza"], "ai_hlavna_pricina": r["ai_hlavna_pricina"],
                "ai_surface_category": _surface(r),
                "surface_is_distractor": bool(r["ai_hlavna_pricina"] != yva[i]),
                "naive_ai_guess": y_ai[i], "naive_ai_correct": bool(y_ai[i] == yva[i]),
                "naive_ai_guess_identity_leak": y_ident[i],
                "pred": ypred[i],
                "correct": bool(ypred[i] == yva[i]),
                "beat_naive": bool(ypred[i] == yva[i] and y_ai[i] != yva[i]),
                "beat_surface_distractor": bool(ypred[i] == yva[i] and r["ai_hlavna_pricina"] != yva[i]),
                "top3": t3[i], "zivot": r["zivot_posledny_tyzden"][:220],
                "symptomy": r["symptomy"]}
            fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")
    with (outdir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["gold\\pred"] + classes)
        for g, row in zip(classes, res["confusion_matrix"]["matrix"]):
            w.writerow([g] + row)

    lines = [f"# Dr.House eval - {view} / {tier}", "",
             f"- macro-F1 **{res['macro_f1']}** | accuracy **{res['accuracy']}** | top-3 **{res['top3_accuracy']}**",
             f"- baseline: random {res['random_accuracy']} | majority {res['majority_accuracy']}", "",
             f"> **Verdikt:** {diag['verdict']}", "",
             "## Prekonanie naivnej AI (povrchna hypoteza)", "",
             "`ai_hlavna_pricina` je povrchna/distraktorna hypoteza - v "
             f"**{res['surface_distractor_rate']:.1%}** val pripadov sa nerovna skrytej pricine.",
             "Naivna baseline = najcastejsi gold v ramci rovnakej povrchnej kategorie "
             "(`L.SURFACE_BY_TEXT`, 5 kategorii na 14 pricin).", "",
             "| Metrika | Hodnota | Vyklad |", "|---|---|---|",
             f"| `surface_distractor_rate` | **{res['surface_distractor_rate']}** | "
             "podiel val, kde AI hypoteza != skutocna pricina |",
             f"| `naive_ai_accuracy` | {res['naive_ai_accuracy']} | presnost povrchnej baseline |",
             f"| `beatable_share` | {res['beatable_share']} | podiel val, kde baseline nema pravdu "
             "(priestor na prekonanie) |",
             f"| `beat_naive_rate` | **{res['beat_naive_rate']}** | model trafil A baseline sa mylil |",
             f"| `beat_surface_distractor_rate` | **{res['beat_surface_distractor_rate']}** | "
             "model trafil A AI hypoteza bola ina ako gold |",
             f"| `beat_naive_identity_rate` | {res['beat_naive_identity_rate']} | "
             f"proti identitnemu oracle (accuracy {res['naive_ai_accuracy_identity_leak']}) - "
             "structuralne 0 |",
             "", "## Odolnost voci zmene formulacie", ""]
    lines += [f"- {k}: **{v}**" for k, v in diag["robustness"].items()]
    lines += ["", "## Kolko nesu klinicke polia (bez zivot textu)", ""]
    lines += [f"- {k}: **{v}**" for k, v in diag["clinical_only_ablation"].items()]
    lines += ["", "## Uniky v datach", "",
              f"- prienik sablon train/val: {diag['template_overlap_train_val']}",
              f"- podiel vstreknutych priznakov (median): {diag['trigger_symptom_share_median']}",
              f"- unikatnych sad priznakov: {diag['unique_symptom_sets']} | "
              f"unikatnych zivot-sablon: {diag['unique_zivot_templates']} | "
              f"unikatnych AI textov: {diag['unique_ai_texts']}"]
    if "deleaked_symptoms_only" in diag:
        d = diag["deleaked_symptoms_only"]
        lines += [f"- po odstraneni vstreknutych priznakov: accuracy **{d['accuracy']}** "
                  f"na {d['n']} vzorkach ({d['coverage']} krytie)"]
    lines += ["", "## Priklady (skryta pricina | povrchna AI hypoteza | naivna baseline | model)", ""]
    # prioritne ukaz priklady, kde model prekonal naivnu baseline
    beaten = [i for i, p in enumerate(ypred) if p == yva[i] and y_ai[i] != yva[i]]
    picks = beaten[:6]
    picks += [i for i, p in enumerate(ypred) if p == yva[i] and i not in picks][:4]
    picks += [i for i, p in enumerate(ypred) if p != yva[i]][:3]
    for i in picks:
        tag = ("PREKONAL NAIVNU" if (ypred[i] == yva[i] and y_ai[i] != yva[i])
               else "OK" if ypred[i] == yva[i] else "CHYBA")
        lines += [f"### {va[i]['id_pacienta']} - {tag}",
                  f"- **skryta (gold)**: {yva[i]}",
                  f"- **AI hypoteza**: {va[i]['ai_hlavna_pricina']} "
                  f"(kategoria `{_surface(va[i])}`)",
                  f"- **naivna baseline**: {y_ai[i]}",
                  f"- **model**: {ypred[i]}",
                  f"- zivot: {va[i]['zivot_posledny_tyzden'][:170]}", ""]
    (outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({k: res[k] for k in ("view", "accuracy", "macro_f1", "beat_naive_rate",
                                          "beat_surface_distractor_rate", "surface_distractor_rate",
                                          "naive_ai_accuracy", "beatable_share")}, ensure_ascii=False))
    print(f"  verdikt: {diag['verdict'][:90]}")
    try:
        shown = outdir.resolve().relative_to(ROOT)
    except ValueError:
        shown = outdir
    print(f"  ulozene -> {shown}  ({res['seconds']}s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="tier0", choices=["tier0", "tier1", "all"])
    ap.add_argument("--deleak", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    view, ts = ("deleaked" if a.deleak else "leaky"), datetime.now().strftime("%Y%m%d_%H%M%S")
    run(a.tier, a.deleak, a.epochs, a.seed,
        Path(a.out) if a.out else ROOT / "runs" / f"{ts}_{view}_{a.tier}")


if __name__ == "__main__":
    main()
