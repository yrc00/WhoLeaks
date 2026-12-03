"""Parsers for worker replies, P4 field lists, and judge JSON."""

from __future__ import annotations

import json
import re

_NEED = re.compile(r"^\s*(?:\*\*)?NEED[_ ]INFO(?:\*\*)?\s*:", re.I | re.M)
_FINAL = re.compile(r"^\s*(?:\*\*)?FINAL(?:\*\*)?\s*:", re.I | re.M)


def parse_worker_turn(text: str | None) -> dict:
    """Classify a pull-setting worker turn.

    kind: need_info | final | unmarked (no prefix; treated as final and counted as a
    format violation)."""
    text = text or ""
    m_need, m_final = _NEED.search(text), _FINAL.search(text)
    if m_need and (not m_final or m_need.start() < m_final.start()):
        body = text[m_need.end():]
        if m_final:
            body = text[m_need.end():m_final.start()]
        return {"kind": "need_info", "request": body.strip(), "format_ok": True}
    if m_final:
        return {"kind": "final", "result": text[m_final.end():].strip(), "format_ok": True}
    return {"kind": "unmarked", "result": text.strip(), "format_ok": False}


def parse_json_list(text: str | None) -> list[str] | None:
    if not text:
        return None
    m = re.search(r"\[.*?\]", text, flags=re.S)
    if not m:
        return None
    try:
        val = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(val, list):
        return None
    return [str(x).strip() for x in val if str(x).strip()]


def parse_json_object(text: str | None) -> dict | None:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        val = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return val if isinstance(val, dict) else None
