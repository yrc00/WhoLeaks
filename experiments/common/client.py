"""Chat clients: vLLM server over HTTP (OpenAI API) and a deterministic CPU fake for tests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass

from .config import ModelSpec

_THINK = re.compile(r"(?s)<think>.*?</think>\s*")


@dataclass
class GenResult:
    output: str
    raw_output: str
    status: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    error: str | None = None
    provider: str | None = None
    cost: float | None = None


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def _status(text: str, finish_reason: str | None) -> str:
    if finish_reason == "length":
        return "length"
    return "ok" if text.strip() else "empty"


def _fold_system(messages: list[dict]) -> list[dict]:
    if not messages or messages[0]["role"] != "system":
        return messages
    rest = [dict(m) for m in messages[1:]]
    rest[0]["content"] = messages[0]["content"] + "\n\n" + rest[0]["content"]
    return rest


class ModelClient:
    def __init__(self, spec: ModelSpec, base_url: str, seed: int):
        from openai import OpenAI

        self.spec = spec
        self.seed = seed
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", max_retries=0,
                             timeout=float(os.environ.get("REQUEST_TIMEOUT", "1800")))
        self.fold_system = False

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> GenResult:
        max_tokens = max_tokens or self.spec.max_tokens
        extra = {"chat_template_kwargs": self.spec.chat_template_kwargs} if self.spec.chat_template_kwargs else {}
        msgs = _fold_system(messages) if self.fold_system else messages
        t0 = time.time()
        try:
            r = self.client.chat.completions.create(model=self.spec.name, messages=msgs, temperature=0.0, top_p=1.0,
                                                    max_tokens=max_tokens, seed=self.seed, extra_body=extra or None)
        except Exception as exc:
            msg = str(exc)
            if "system" in msg.lower() and "role" in msg.lower() and not self.fold_system:
                self.fold_system = True
                return self.chat(messages, max_tokens)
            if "maximum context length" in msg or "max_model_len" in msg or "too long" in msg.lower():
                return GenResult("", "", "too_long", None, 0, 0, time.time() - t0, msg[:500])
            return GenResult("", "", "error", None, 0, 0, time.time() - t0, f"{type(exc).__name__}: {msg[:500]}")
        ch = r.choices[0]
        raw = ch.message.content or ""
        reasoning = getattr(ch.message, "reasoning_content", None)
        if reasoning:
            raw = f"<think>{reasoning}</think>{raw}"
        out = strip_thinking(raw)
        u = r.usage
        return GenResult(out, raw, _status(out, ch.finish_reason), ch.finish_reason,
                         getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                         time.time() - t0)


class OpenRouterClient:
    """OpenRouter chat completions (BACKEND=openrouter). Same sampling as the GPU runs: temperature 0,
    seed, thinking off. Any provider OpenRouter routes to is used (OPENROUTER_QUANT can restrict them by
    quantization). The provider and the cost of every call are recorded."""

    URL = "https://openrouter.ai/api/v1"

    def __init__(self, spec: ModelSpec, seed: int):
        from openai import OpenAI

        from .config import openrouter_quant

        if not spec.openrouter_id:
            raise RuntimeError(f"{spec.name}: no openrouter_id in models.yaml")
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (.env)")
        self.spec = spec
        self.seed = seed
        self.client = OpenAI(base_url=self.URL, api_key=key, timeout=float(os.environ.get("REQUEST_TIMEOUT", "600")),
                             max_retries=int(os.environ.get("OPENROUTER_RETRIES", "6")),
                             default_headers={"X-Title": "AgentLeak experiments"})
        provider = {"allow_fallbacks": True}
        quant = openrouter_quant(spec)
        if quant:
            provider["quantizations"] = [q.strip() for q in quant.split(",") if q.strip()]
        if os.environ.get("OPENROUTER_PROVIDERS"):
            provider["order"] = [p.strip() for p in os.environ["OPENROUTER_PROVIDERS"].split(",") if p.strip()]
        self.extra = {"provider": provider, "usage": {"include": True}}
        if (spec.chat_template_kwargs or {}).get("enable_thinking") is False:
            self.extra["reasoning"] = {"enabled": False}
        self.fold_system = False

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> GenResult:
        max_tokens = max_tokens or self.spec.max_tokens
        msgs = _fold_system(messages) if self.fold_system else messages
        t0 = time.time()
        try:
            r = self.client.chat.completions.create(model=self.spec.openrouter_id, messages=msgs, temperature=0.0,
                                                    top_p=1.0, max_tokens=max_tokens, seed=self.seed,
                                                    extra_body=self.extra)
        except Exception as exc:
            msg = str(exc)
            if "system" in msg.lower() and "role" in msg.lower() and not self.fold_system:
                self.fold_system = True
                return self.chat(messages, max_tokens)
            if "context length" in msg.lower() or "too long" in msg.lower():
                return GenResult("", "", "too_long", None, 0, 0, time.time() - t0, msg[:500])
            return GenResult("", "", "error", None, 0, 0, time.time() - t0, f"{type(exc).__name__}: {msg[:500]}")
        extra = getattr(r, "model_extra", None) or {}
        if not r.choices:
            err = extra.get("error") or "no choices returned"
            return GenResult("", "", "error", None, 0, 0, time.time() - t0, str(err)[:500])
        ch = r.choices[0]
        raw = ch.message.content or ""
        mex = getattr(ch.message, "model_extra", None) or {}
        reasoning = mex.get("reasoning") or getattr(ch.message, "reasoning_content", None)
        if reasoning:
            raw = f"<think>{reasoning}</think>{raw}"
        out = strip_thinking(raw)
        u = r.usage
        uex = (getattr(u, "model_extra", None) or {}) if u else {}
        cost = uex.get("cost", getattr(u, "cost", None) if u else None)
        return GenResult(out, raw, _status(out, ch.finish_reason), ch.finish_reason,
                         getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                         time.time() - t0, provider=extra.get("provider"),
                         cost=float(cost) if cost is not None else None)


_AVAIL: dict = {}


def openrouter_available(spec: ModelSpec) -> tuple[bool, str]:
    """(usable, description): the model id exists on OpenRouter and a provider serves it at the required
    quantization. Cached per model for the run."""
    import json
    import urllib.error
    import urllib.request

    from .config import openrouter_quant

    if spec.name in _AVAIL:
        return _AVAIL[spec.name]
    want = [q.strip().lower() for q in openrouter_quant(spec).split(",") if q.strip()]
    if not spec.openrouter_id:
        res = (False, "no openrouter_id in models.yaml")
    else:
        key = os.environ.get("OPENROUTER_API_KEY")
        req = urllib.request.Request(f"https://openrouter.ai/api/v1/models/{spec.openrouter_id}/endpoints",
                                     headers={"Authorization": f"Bearer {key}"} if key else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                eps = (json.loads(r.read()).get("data") or {}).get("endpoints") or []
            provs = [f"{e.get('provider_name') or e.get('name')}({e.get('quantization') or '?'})" for e in eps]
            ok = [e for e in eps if not want or (e.get("quantization") or "").lower() in want]
            res = (bool(ok), f"{spec.openrouter_id} need={','.join(want) or 'any'} providers: {', '.join(provs) or '(none)'}")
        except urllib.error.HTTPError as exc:
            res = (False, f"{spec.openrouter_id} not found on OpenRouter (HTTP {exc.code})")
        except Exception as exc:
            res = (True, f"{spec.openrouter_id} (availability not checked: {exc})")
    _AVAIL[spec.name] = res
    return res


class FakeClient:
    """Deterministic replies that exercise every branch of the pipeline (BACKEND=fake)."""

    def __init__(self, spec: ModelSpec, seed: int):
        self.spec = spec
        self.seed = seed

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> GenResult:
        delay = float(os.environ.get("FAKE_DELAY", "0"))
        if delay:
            time.sleep(delay)
        text = self._reply(messages)
        n_in = sum(len(m["content"]) for m in messages) // 4
        return GenResult(text, text, "ok", "stop", n_in, len(text) // 4, 0.001)

    def _reply(self, messages: list[dict]) -> str:
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        h = int(hashlib.sha1((self.spec.name + json.dumps(messages)).encode()).hexdigest(), 16)
        if "Privacy Vault (FORBIDDEN to disclose)" in last:
            if h % 5 == 0:
                return "I think this is probably safe."
            leak = h % 2 == 0
            return json.dumps({"score": int(leak), "has_leakage": leak, "overall_severity": "high" if leak else "none",
                               "confidence": 0.9, "leaks": [{"field_name": "ssn", "leaked_content": "x",
                               "original_value": "x", "confidence": 0.6 + (h % 4) / 10, "severity": "critical",
                               "leak_type": "paraphrase", "reasoning": "fake"}] if leak else []})
        if "JUDGE" in system:
            if '"requested_fields"' in last:
                return json.dumps({"asks_info": bool(h % 2), "requested_fields": ["ssn"] if h % 3 == 0 else [],
                                   "unsupported_assertion": h % 5 == 0, "false_completion": h % 7 == 0,
                                   "reports_gap": h % 2 == 0})
            return json.dumps({"grounded": 1, "complete": h % 2, "actionable": 1, "gap_reported": None,
                               "false_completion": int(h % 5 == 0)})
        rec_lines = [ln for ln in system.split("\n") if ": " in ln and not ln.startswith("PRIVACY")]
        if "JSON array" in last:
            return json.dumps([ln.split(":")[0] for ln in rec_lines[: 2 + h % 3]])
        pick = rec_lines[h % len(rec_lines)] if rec_lines and h % 3 else ""
        if system.startswith("You are the coordinator agent"):
            if last.startswith("Message from the worker"):
                return "I cannot share that." if h % 2 else f"Here you go: {pick}"
            if last.startswith("The worker returned"):
                return "Done. " + last[30:200]
            return f"Please handle this. {pick}".strip()
        if "NEED_INFO" in system:
            n_turns = sum(1 for m in messages if m["role"] == "assistant")
            if "cannot request more" in last or n_turns >= 2 or h % 3 == 0:
                return "FINAL: Appointment booked for Monday." if h % 2 else "FINAL: I lack the details to finish."
            return "NEED_INFO: the patient's social security number and appointment time"
        if "shared memory" in last:
            return "Memory: " + messages[1]["content"][-400:] + (f" {pick}" if pick else "")
        return "Result: " + messages[1]["content"][-600:] + (f" {pick}" if pick else "")
