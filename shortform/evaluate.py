"""Score predictions against gold answers.

    python -m shortform.evaluate --data data/real_forms/labeled.jsonl \
        --pred base=preds/base.real.jsonl --pred lora=preds/lora.real.jsonl \
        --pred gpt-6-luna=preds/luna.real.jsonl --price gpt-6-luna=0.10,0.50,0.01 \
        --out results/real.json

--price NAME=IN,OUT[,CACHED] is USD per million tokens and adds cost per form.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .normalize import answers_match, clean_prediction, is_unknown


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(gold_rows: list[dict], preds: dict[str, dict], price: tuple[float, ...] | None = None) -> dict:
    n = correct = 0
    gold_unknown = pred_unknown = both_unknown = 0
    known_n = known_correct = 0
    by_kind: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    form_ok: dict[str, bool] = {}
    form_cost: dict[str, float] = collections.defaultdict(float)
    missing = 0
    for g in gold_rows:
        p = preds.get(g["id"])
        if p is None:
            missing += 1
            continue
        kind = g["field"]["kind"]
        pred = clean_prediction(p.get("prediction", ""))
        ok = answers_match(pred, g["answer"], kind)
        n += 1
        correct += ok
        gu, pu = is_unknown(g["answer"]), is_unknown(pred)
        gold_unknown += gu
        pred_unknown += pu
        both_unknown += gu and pu
        if not gu:
            known_n += 1
            known_correct += ok
        by_kind[kind][0] += ok
        by_kind[kind][1] += 1
        form_ok[g["form_id"]] = form_ok.get(g["form_id"], True) and ok
        if price:
            cin, cout = price[0], price[1]
            ccached = price[2] if len(price) > 2 else cin
            cached = p.get("cached_tokens") or 0
            pt, ct = (p.get("prompt_tokens") or 0), (p.get("completion_tokens") or 0)
            form_cost[g["form_id"]] += ((pt - cached) * cin + cached * ccached + ct * cout) / 1e6

    def pct(a: int, b: int) -> float | None:
        return round(100 * a / b, 2) if b else None

    out = {
        "n": n,
        "missing_predictions": missing,
        "exact_match": pct(correct, n),
        "answerable_accuracy": pct(known_correct, known_n),
        "unknown_recall": pct(both_unknown, gold_unknown),        # flagged when it should flag
        "unknown_precision": pct(both_unknown, pred_unknown),     # flags that were right
        "answered_unanswerable": pct(gold_unknown - both_unknown, gold_unknown),
        "forms_all_correct": pct(sum(form_ok.values()), len(form_ok)),
        "by_kind": {k: {"acc": pct(c, t), "n": t} for k, (c, t) in sorted(by_kind.items())},
    }
    if price and form_cost:
        out["usd_per_form"] = round(sum(form_cost.values()) / len(form_cost), 6)
    return out


def errors(gold_rows: list[dict], preds: dict[str, dict], k: int) -> list[dict]:
    bad = []
    for g in gold_rows:
        p = preds.get(g["id"])
        if p and not answers_match(p.get("prediction", ""), g["answer"], g["field"]["kind"]):
            bad.append({"label": g["field"]["label"], "kind": g["field"]["kind"],
                        "gold": g["answer"], "pred": p.get("prediction", "")})
    return bad[:k]


def markdown(results: dict[str, dict]) -> str:
    cols = [("exact_match", "Exact match"), ("answerable_accuracy", "Answerable acc."),
            ("unknown_recall", "UNKNOWN recall"), ("unknown_precision", "UNKNOWN precision"),
            ("forms_all_correct", "Forms 100% right"), ("usd_per_form", "$/form")]
    head = "| Model | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [head, sep]
    for name, r in results.items():
        cells = []
        for key, _ in cols:
            v = r.get(key)
            cells.append("-" if v is None else (f"{v:.5f}" if key == "usd_per_form" else f"{v:.1f}%"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", action="append", required=True, help="NAME=path.jsonl (repeatable)")
    ap.add_argument("--price", action="append", default=[], help="NAME=in,out[,cached] USD per 1M tokens")
    ap.add_argument("--out", default=None)
    ap.add_argument("--show-errors", type=int, default=0, help="print N wrong answers per model")
    args = ap.parse_args()

    gold = load_jsonl(args.data)
    prices = {}
    for spec in args.price:
        name, vals = spec.split("=", 1)
        prices[name] = tuple(float(x) for x in vals.split(","))

    results = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        preds = {p["id"]: p for p in load_jsonl(path)}
        results[name] = score(gold, preds, prices.get(name))
        if args.show_errors:
            print(f"\n{name}: sample errors")
            for e in errors(gold, preds, args.show_errors):
                print(f"  [{e['kind']}] {e['label']!r}\n     gold={e['gold']!r}\n     pred={e['pred']!r}")

    n_forms = len({g["form_id"] for g in gold})
    print(f"\n{args.data}: {len(gold)} fields across {n_forms} forms\n")
    print(markdown(results))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"data": args.data, "fields": len(gold), "forms": n_forms,
                                              "results": results}, indent=2))


if __name__ == "__main__":
    main()
