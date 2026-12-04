"""Hand-label real forms to build the held-out eval set.

Each scraped form is paired with a synthetic profile. For every field the tool
shows a suggested answer (from the same rules that label the synthetic data)
and you confirm or correct it. Progress is saved after every form, so you can
stop and pick up later.

    python -m shortform.label_real --raw data/real_forms/raw.jsonl --out data/real_forms/labeled.jsonl --forms 100

Keys:  Enter = accept suggestion   u = UNKNOWN   s = skip field (left out of eval)
       1 or 1,3 = pick option(s)    any other text = typed answer
       p = show profile again       q = save and quit
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path

from .fields import suggest_answer
from .normalize import UNKNOWN
from .profiles import make_profile, prune, render_profile
from .prompt import build_messages


def profile_for(form_id: str) -> dict:
    return make_profile(random.Random(zlib.crc32(form_id.encode())))


def load_done(progress: Path) -> set[str]:
    if progress.exists():
        return set(json.loads(progress.read_text()))
    return set()


def parse_choice(raw: str, options: list[str], multi: bool) -> str | None:
    parts = [p.strip() for p in raw.split(",")]
    if not all(p.isdigit() for p in parts):
        return None
    idx = [int(p) - 1 for p in parts]
    if any(i < 0 or i >= len(options) for i in idx) or (not multi and len(idx) != 1):
        return None
    chosen = sorted(set(idx))
    return "; ".join(options[i] for i in chosen)


def label_form(form: dict, out_fh, n_done: int, n_total: int) -> bool:
    """Label one form. Rows are written only once the whole form is done.
    Returns False if the user quit."""
    profile = profile_for(form["form_id"])
    profile_text = render_profile(profile)
    pretty = json.dumps(prune(profile), indent=2, ensure_ascii=False)
    print("\n" + "=" * 80)
    print(f"Form {n_done + 1}/{n_total}: {form['company']} - {form['title']}")
    print(pretty)
    rows = []
    for i, f in enumerate(form["fields"]):
        kind, options = f["kind"], f.get("options")
        suggestion, key = suggest_answer(f["label"], kind, options, profile)
        while True:
            print("-" * 80)
            print(f"[{i + 1}/{len(form['fields'])}] {f['label']}  ({kind})")
            for j, o in enumerate(options or []):
                print(f"   {j + 1}. {o}")
            print(f"   suggested: {suggestion if suggestion is not None else '(none)'}")
            raw = input("> ").strip()
            if raw == "q":
                return False
            if raw == "p":
                print(pretty)
                continue
            if raw == "s":
                answer = None
                break
            if raw == "":
                if suggestion is None:
                    print("   no suggestion, type an answer")
                    continue
                answer = suggestion
                break
            if raw.lower() == "u":
                answer = UNKNOWN
                break
            if options and raw.replace(",", "").replace(" ", "").isdigit():
                answer = parse_choice(raw, options, kind == "multiselect")
                if answer is None:
                    print("   bad option number")
                    continue
                break
            answer = raw
            break
        if answer is None:
            continue
        row = {
            "id": f"{form['form_id']}-{i:02d}",
            "form_id": form["form_id"],
            "split": "real",
            "company": form["company"],
            "field": {"key": key or "other", "label": f["label"], "kind": kind,
                      "options": options, "format": None},
            "messages": build_messages(profile_text, f["label"], kind, options, None),
            "answer": answer,
            "suggested": suggestion,
        }
        rows.append(row)
    for row in rows:
        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    out_fh.flush()
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/real_forms/raw.jsonl")
    ap.add_argument("--out", default="data/real_forms/labeled.jsonl")
    ap.add_argument("--forms", type=int, default=100, help="stop after this many labeled forms")
    args = ap.parse_args()

    out = Path(args.out)
    progress = out.with_suffix(".progress.json")
    done = load_done(progress)
    forms = [json.loads(l) for l in open(args.raw, encoding="utf-8")]
    todo = [f for f in forms if f["form_id"] not in done]
    with open(out, "a", encoding="utf-8") as fh:
        for form in todo:
            if len(done) >= args.forms:
                break
            if not label_form(form, fh, len(done), args.forms):
                print("saved, quitting (this form will restart next time)")
                break
            done.add(form["form_id"])
            progress.write_text(json.dumps(sorted(done)))
    print(f"{len(done)} forms labeled -> {out}")


if __name__ == "__main__":
    main()
