"""Append-only JSONL store of LLM calls: results/<run>/raw/<EXP>.jsonl.

One line per attempt. The last line of a key wins. A call is reused when its status is final
(ok / length / empty / too_long) and its input hash matches the current prompt; so a run that
was stopped resumes where it left off, and editing a prompt re-runs only the affected calls.
Every line carries prompt/completion token counts and the wall-clock latency of the call.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

FINAL_STATUSES = {"ok", "length", "empty", "too_long"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path, prompt_path: Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prompt_path = prompt_path
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows: dict[str, dict] = {}
        self._errors: Counter = Counter()
        self._lock = threading.Lock()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._rows[rec["key"]] = rec
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")
        self._pfh = prompt_path.open("a", encoding="utf-8", newline="\n") if prompt_path else None

    def get(self, key: str) -> dict | None:
        return self._rows.get(key)

    def done(self, key: str, input_hash: str) -> dict | None:
        r = self._rows.get(key)
        if r and r.get("status") in FINAL_STATUSES and r.get("input_hash") == input_hash:
            return r
        return None

    def errors(self, key: str, input_hash: str) -> int:
        return self._errors[(key, input_hash)]

    def ok(self, key: str) -> str | None:
        r = self._rows.get(key)
        return r["output"] if r and r.get("status") == "ok" else None

    def rows(self, step: str | None = None) -> Iterator[dict]:
        for r in list(self._rows.values()):
            if step is None or r.get("step") == step:
                yield r

    def __len__(self) -> int:
        return len(self._rows)

    def append(self, rec: dict, messages: list | None = None) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            if self._pfh is not None and messages is not None:
                self._pfh.write(json.dumps({"key": rec["key"], "input_hash": rec["input_hash"],
                                            "messages": messages}, ensure_ascii=False) + "\n")
                self._pfh.flush()
            self._rows[rec["key"]] = rec
            if rec.get("status") == "error":
                self._errors[(rec["key"], rec.get("input_hash"))] += 1

    def close(self) -> None:
        for fh in (self._fh, self._pfh):
            try:
                if fh:
                    fh.close()
            except Exception:
                pass


def read_jsonl(path: Path) -> list[dict]:
    """Last record per key of a store file (for analysis)."""
    rows: dict[str, dict] = {}
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[rec["key"]] = rec
    return list(rows.values())


def append_runlog(path: Path, **event) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now(), **event}, ensure_ascii=False) + "\n")
