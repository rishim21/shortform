"""Download real application forms from public Greenhouse job boards.

Greenhouse exposes every company's job board through a public, documented API
(https://developers.greenhouse.io/job-board.html). Asking for a job with
`?questions=true` returns its application form. Only the form structure is
saved: labels, input types and options. No applications are submitted.

    python -m shortform.scrape_greenhouse --out data/real_forms/raw.jsonl --forms 150
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import requests

API = "https://boards-api.greenhouse.io/v1/boards/{board}/jobs"

# Public boards of companies that hire software engineers on Greenhouse.
# Boards that don't exist or have moved are skipped.
DEFAULT_BOARDS = [
    "stripe", "airbnb", "figma", "discord", "databricks", "robinhood", "dropbox", "pinterest",
    "lyft", "cloudflare", "reddit", "instacart", "coinbase", "asana", "gusto", "brex", "plaid",
    "scaleai", "anthropic", "datadog", "twilio", "affirm", "chime", "duolingo", "flexport",
    "gitlab", "mongodb", "samsara", "squarespace", "vercel", "notion", "airtable", "benchling",
    "carta", "faire", "grammarly", "hudsonrivertrading", "janestreet", "mercury", "nuro",
    "okta", "peloton", "ramp", "retool", "rubrik", "sofi", "toast", "verkada", "watershed", "zoox",
]
ENGINEERING = re.compile(r"engineer|developer|software|machine learning|\bml\b|data scien|swe\b|intern", re.I)

TYPE_MAP = {
    "input_text": "text",
    "textarea": "textarea",
    "multi_value_single_select": "select",
    "multi_value_multi_select": "multiselect",
}
SKIP_NAMES = {"resume", "resume_text", "cover_letter", "cover_letter_text"}


def _options(values: list | None) -> list[str] | None:
    if not values:
        return None
    labels = [str(v.get("label", "")).strip() for v in values if isinstance(v, dict)]
    labels = [l for l in labels if l]
    return labels or None


def parse_question(q: dict, source: str) -> list[dict]:
    """A Greenhouse question can hold several inputs; keep the ones a person types or picks."""
    out = []
    label = (q.get("label") or q.get("description") or "").strip()
    if not label:
        return out
    if "fields" in q:  # questions, location_questions, compliance
        for f in q.get("fields") or []:
            kind = TYPE_MAP.get(f.get("type"))
            if kind is None or f.get("name") in SKIP_NAMES:
                continue  # file uploads, hidden inputs
            out.append({"label": label, "kind": kind, "options": _options(f.get("values")),
                        "required": bool(q.get("required")), "source": source, "name": f.get("name")})
    elif "type" in q:  # demographic_questions
        kind = TYPE_MAP.get(q["type"])
        if kind:
            out.append({"label": label, "kind": kind, "options": _options(q.get("answer_options")),
                        "required": bool(q.get("required")), "source": source, "name": str(q.get("id"))})
    return out


def parse_job(job: dict, board: str) -> dict:
    fields: list[dict] = []
    for source in ("questions", "location_questions"):
        for q in job.get(source) or []:
            fields.extend(parse_question(q, source))
    for block in job.get("compliance") or []:
        # compliance blocks wrap their own question list
        for q in block.get("questions") or [block]:
            fields.extend(parse_question(q, "compliance"))
    demo = job.get("demographic_questions") or {}
    for q in demo.get("questions") or []:
        fields.extend(parse_question(q, "demographic"))
    # the same label can appear twice (e.g. location as text + select); keep the first
    seen, unique = set(), []
    for f in fields:
        k = (f["label"].lower(), f["kind"])
        if k not in seen:
            seen.add(k)
            unique.append(f)
    return {
        "form_id": f"{board}-{job.get('id')}",
        "company": board,
        "title": job.get("title"),
        "url": job.get("absolute_url"),
        "fields": unique,
    }


def fetch_json(session: requests.Session, url: str, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/real_forms/raw.jsonl")
    ap.add_argument("--boards", nargs="*", default=DEFAULT_BOARDS)
    ap.add_argument("--forms", type=int, default=150, help="total forms to save")
    ap.add_argument("--per-board", type=int, default=4, help="max forms per company")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    session = requests.Session()
    session.headers["User-Agent"] = "shortform-research/0.1 (form structure for an ML eval set)"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    saved = 0
    with open(out, "w", encoding="utf-8") as fh:
        for board in args.boards:
            if saved >= args.forms:
                break
            listing = fetch_json(session, API.format(board=board))
            time.sleep(args.delay)
            if not listing or not listing.get("jobs"):
                print(f"skip {board}: no public board", file=sys.stderr)
                continue
            jobs = [j for j in listing["jobs"] if ENGINEERING.search(j.get("title", ""))]
            rng.shuffle(jobs)
            kept = 0
            for job in jobs:
                if kept >= args.per_board or saved >= args.forms:
                    break
                detail = fetch_json(session, f"{API.format(board=board)}/{job['id']}?questions=true")
                time.sleep(args.delay)
                if not detail:
                    continue
                form = parse_job(detail, board)
                if len(form["fields"]) < 5:
                    continue
                fh.write(json.dumps(form, ensure_ascii=False) + "\n")
                kept += 1
                saved += 1
            print(f"{board}: {kept} forms (total {saved})", file=sys.stderr)
    print(f"saved {saved} forms to {out}")


if __name__ == "__main__":
    main()
