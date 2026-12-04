"""Generate the synthetic train/val/test sets.

Examples are grouped into forms: one profile plus 12-24 fields, like a real
application. Train, val and test use disjoint profiles (different seeds), and
every 4th wording of each question is only used outside the training split.

    python -m shortform.build_dataset --out data/synthetic
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from .fields import SPECS, make_field
from .normalize import UNKNOWN
from .profiles import make_profile, render_profile
from .prompt import build_messages

SPLIT_SEEDS = {"train": 1, "val": 2, "test": 3}


def make_form(rng: random.Random, form_id: str, split: str) -> list[dict]:
    profile = make_profile(rng)
    profile_text = render_profile(profile)
    n_fields = rng.randint(12, 24)
    weights = [s.weight for s in SPECS]
    chosen: list = []
    while len(chosen) < n_fields:
        spec = rng.choices(SPECS, weights=weights)[0]
        if spec not in chosen:
            chosen.append(spec)
    rows = []
    for i, spec in enumerate(chosen):
        f, gold = make_field(spec, rng, profile, split)
        rows.append({
            "id": f"{form_id}-{i:02d}",
            "form_id": form_id,
            "split": split,
            "field": f.to_dict(),
            "messages": build_messages(profile_text, f.label, f.kind, f.options, f.fmt),
            "answer": gold,
        })
    return rows


def build_split(split: str, n_examples: int, seed: int) -> list[dict]:
    rng = random.Random(seed * 1_000_003 + SPLIT_SEEDS[split])
    rows: list[dict] = []
    seen: set[str] = set()
    form_idx = 0
    while len(rows) < n_examples:
        for row in make_form(rng, f"{split}-{form_idx:05d}", split):
            key = row["messages"][1]["content"]
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
        form_idx += 1
    # trim at a form boundary so no form is cut in half
    last_form = rows[n_examples - 1]["form_id"]
    while len(rows) > n_examples and rows[n_examples]["form_id"] == last_form:
        n_examples += 1
    return rows[:n_examples]


def summarize(rows: list[dict]) -> dict:
    kinds = collections.Counter(r["field"]["kind"] for r in rows)
    unknown = sum(r["answer"] == UNKNOWN for r in rows)
    return {
        "examples": len(rows),
        "forms": len({r["form_id"] for r in rows}),
        "unknown_rate": round(unknown / max(1, len(rows)), 3),
        "kinds": dict(kinds.most_common()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--train", type=int, default=12_000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--test", type=int, default=1_500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, n in [("train", args.train), ("val", args.val), ("test", args.test)]:
        rows = build_split(split, n, args.seed)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = summarize(rows)
        print(f"{split}: {stats[split]}")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
