"""Prompt format shared by training, evaluation and serving.

The profile comes before the field so every field on the same form shares a
long common prefix, which vLLM's prefix cache reuses across requests.
"""

from __future__ import annotations

from .fields import KIND_NAMES

SYSTEM_PROMPT = (
    "You fill out job application fields using only the candidate profile.\n"
    "Reply with the answer only, no explanation.\n"
    "If the profile does not contain what the field asks for, or the field asks for an opinion, "
    "essay or decision the candidate has to make, reply UNKNOWN.\n"
    "For single select fields, reply with exactly one option, copied as written.\n"
    "For multi select fields, reply with every matching option, copied as written and separated by \"; \".\n"
    "If a format is given, follow it."
)


def render_field(label: str, kind: str, options: list[str] | None = None, fmt: str | None = None) -> str:
    lines = [f"Field: {label}", f"Type: {KIND_NAMES.get(kind, kind)}"]
    if options:
        lines.append("Options:")
        lines.extend(f"- {o}" for o in options)
    if fmt:
        lines.append(f"Format: {fmt}")
    return "\n".join(lines)


def build_messages(profile_text: str, label: str, kind: str,
                   options: list[str] | None = None, fmt: str | None = None) -> list[dict]:
    user = f"Candidate profile:\n{profile_text}\n\n{render_field(label, kind, options, fmt)}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
