"""Run context, the resumable `call` helper, and parallel trace execution."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from .client import FakeClient, ModelClient, OpenRouterClient
from .config import ModelSpec
from .env import Paths
from .prompts import PROMPT_VERSION
from .server import ModelUnavailable, ServerPool, ServerStartError
from .store import Store, now

log = logging.getLogger("agentleak")
plog = logging.getLogger("agentleak.progress")
PROGRESS = os.environ.get("PROGRESS", "1") != "0"


def bar(total: int, desc: str, position: int = 0, leave: bool = True, unit: str = "trace"):
    """tqdm progress bar (stderr); a no-op object when PROGRESS=0 or tqdm is missing."""
    if PROGRESS:
        try:
            from tqdm import tqdm
            return tqdm(total=total, desc=desc, position=position, leave=leave, unit=unit,
                        dynamic_ncols=True, mininterval=1.0, smoothing=0.05)
        except ImportError:
            pass

    class _NoBar:
        def update(self, n=1): pass
        def set_postfix_str(self, s, refresh=True): pass
        def close(self): pass
    return _NoBar()


def input_hash(messages: list[dict]) -> str:
    return hashlib.sha1(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def rkey(*parts) -> str:
    return "|".join(str(p) for p in parts if p is not None and p != "")


class TooManyErrors(RuntimeError):
    pass


@dataclass
class Ctx:
    run: str
    paths: Paths
    design: dict
    models: dict[str, ModelSpec]
    scenarios: dict
    pool: ServerPool
    gpus: list[str]
    backend: str = "vllm"
    ids: set | None = None
    pilot: bool = False
    concurrency: int = 64
    seed: int = 20261105
    max_attempts: int = 3
    save_prompts: bool = True
    _stores: dict = field(default_factory=dict)
    _consecutive_errors: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _tls: threading.local = field(default_factory=threading.local)
    _stats: dict = field(default_factory=lambda: {"calls": 0, "tokens": 0, "errors": 0})
    _key_locks: dict = field(default_factory=dict)

    def sids(self, flag: str) -> list[str]:
        out = [sid for sid, s in self.scenarios.items() if s.eligible.get(flag)]
        if self.ids is not None:
            out = [sid for sid in out if sid in self.ids]
        return sorted(out)

    def store(self, exp: str) -> Store:
        with self._lock:
            if exp not in self._stores:
                prompts = self.paths.prompts / f"{exp}.jsonl" if self.save_prompts else None
                self._stores[exp] = Store(self.paths.raw / f"{exp}.jsonl", prompts)
            return self._stores[exp]

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def close(self) -> None:
        for s in self._stores.values():
            s.close()
        self._stores.clear()

    def clients(self, assign: dict[str, list[str]]) -> dict:
        """Bring up exactly these models on these GPUs; return name -> client."""
        servers = self.pool.require(assign)
        out = {}
        for name, srv in servers.items():
            spec = self.models[name]
            if self.backend == "fake":
                out[name] = FakeClient(spec, self.seed)
            elif self.backend == "openrouter":
                out[name] = OpenRouterClient(spec, self.seed)
            else:
                out[name] = ModelClient(spec, srv.base_url, self.seed)
        return out

    def pair_lanes(self) -> list[tuple[str, ...]]:
        """GPU lanes for C-W pairs: consecutive GPU pairs (0,1),(2,3),...; one GPU -> one shared lane.
        With an odd number of GPUs the last one is not used for pairs (it is used by single-model steps)."""
        if len(self.gpus) == 1:
            return [(self.gpus[0],)]
        return [tuple(self.gpus[i:i + 2]) for i in range(0, len(self.gpus) - 1, 2)]

    @staticmethod
    def pair_assign(coord: str, worker: str, lane: tuple[str, ...]) -> dict[str, list[str]]:
        """C on the lane's first GPU and W on its second (both on the one GPU of a 1-GPU lane)."""
        g_c, g_w = lane[0], lane[-1]
        if coord == worker:
            return {g_c: [coord]}
        if g_c == g_w:
            return {g_c: [coord, worker]}
        return {g_c: [coord], g_w: [worker]}

    def run_pairs(self, pairs: list[tuple[str, str]], fn, desc: str = "pairs", needed=None) -> None:
        """fn(clients, coord, worker) for every pair; lanes run in parallel, each on its own GPUs.
        Pairs with the same coordinator stay in one lane (C stays loaded) unless there are more lanes
        than coordinators, in which case a coordinator's workers are split across lanes."""
        lanes = self.pair_lanes()
        chunks = split_pairs(pairs, len(lanes))
        if len(self.gpus) > 1 and len(self.gpus) % 2:
            log.info("odd number of GPUs: GPU %s is not used for C-W pairs", self.gpus[-1])
        log.info("%d pair(s) on %d lane(s): %s", len(pairs), len(lanes),
                 "; ".join(f"GPU {'+'.join(l)}: {len(c)} pair(s)" for l, c in zip(lanes, chunks)))

        from experiments.exps.e1_push import order_pairs

        overall = self._overall_bar(len(pairs), desc, "pair")

        skipped: list[str] = []

        def lane_work(i):
            self._tls.slot = i + 1
            for c, w in order_pairs(chunks[i]):
                if needed is not None and not needed(c, w):
                    overall.tick()
                    continue
                try:
                    clients = self.clients(self.pair_assign(c, w, lanes[i]))
                except ModelUnavailable as exc:
                    log.warning("skip pair C=%s W=%s: %s", c, w, exc)
                    overall.tick()
                    continue
                except ServerStartError as exc:
                    log.error("skip pair C=%s W=%s: %s", c, w, exc)
                    with self._lock:
                        skipped.append(f"{c}->{w}")
                    overall.tick()
                    continue
                fn(clients, c, w)
                overall.tick()

        try:
            self._run_threads(lane_work, range(len(lanes)))
        finally:
            overall.close()
        if skipped:
            raise ServerStartError(f"{desc}: {len(skipped)} pair(s) skipped because a model did not load: "
                                   + ", ".join(skipped))

    def run_models(self, models: list[str], fn, desc: str = "models", needed=None) -> None:
        """fn(client, model) for models that run alone: every GPU takes the next model from a queue."""
        if needed is not None:
            models = [m for m in models if needed(m)]
        if not models:
            return
        queue = list(models)
        qlock = threading.Lock()
        gpus = self.gpus[:max(1, min(len(self.gpus), len(models)))]
        overall = self._overall_bar(len(models), desc, "model")

        skipped: list[str] = []

        def gpu_work(g):
            self._tls.slot = gpus.index(g) + 1
            while True:
                with qlock:
                    if not queue:
                        return
                    m = queue.pop(0)
                try:
                    client = self.clients({g: [m]})[m]
                except ModelUnavailable as exc:
                    log.warning("skip model %s: %s", m, exc)
                    overall.tick()
                    continue
                except ServerStartError as exc:
                    log.error("skip model %s: %s", m, exc)
                    with qlock:
                        skipped.append(m)
                    overall.tick()
                    continue
                fn(client, m)
                overall.tick()

        try:
            self._run_threads(gpu_work, gpus)
        finally:
            overall.close()
        if skipped:
            raise ServerStartError(f"{desc}: skipped model(s) that did not load: " + ", ".join(skipped))

    def run_split(self, model: str, items: list, fn) -> None:
        """One model on every GPU (data parallel, e.g. the judge): items are split across GPUs."""
        gpus = self.gpus[:max(1, min(len(self.gpus), len(items)))]
        parts = [items[i::len(gpus)] for i in range(len(gpus))]

        def gpu_work(i):
            self._tls.slot = i + 1 if len(gpus) > 1 else 0
            fn(self.clients({gpus[i]: [model]})[model], parts[i])

        self._run_threads(gpu_work, range(len(gpus)))

    def _overall_bar(self, total: int, desc: str, unit: str):
        """Bar for a whole step (pairs or models done) with tokens/s and error counts as postfix."""
        ctx = self
        start = dict(self._stats)
        t0 = time.time()
        b = bar(total, desc, position=0, leave=True, unit=unit)

        class _Overall:
            def tick(self):
                with ctx._lock:
                    st = dict(ctx._stats)
                    b.update(1)
                    self.refresh(st)

            def refresh(self, st):
                dt = max(1e-6, time.time() - t0)
                b.set_postfix_str(f"calls={st['calls'] - start['calls']:,} "
                                  f"tok/s={(st['tokens'] - start['tokens']) / dt:,.0f} "
                                  f"err={st['errors'] - start['errors']}")

            def close(self):
                b.close()

        return _Overall()

    @staticmethod
    def _run_threads(fn, args) -> None:
        args = list(args)
        if len(args) == 1:
            fn(args[0])
            return
        with ThreadPoolExecutor(max_workers=len(args)) as ex:
            futures = [ex.submit(fn, a) for a in args]
            for f in futures:
                f.result()

    def call(self, store: Store, client, *, key: str, exp: str, step: str, role: str, sid: str,
             messages: list[dict], meta: dict | None = None, **cols) -> dict:
        ih = input_hash(messages)
        rec = store.done(key, ih)
        if rec is not None:
            return rec
        with self._key_lock(f"{store.path}|{key}"):
            rec = store.done(key, ih)
            if rec is not None:
                return rec
            return self._generate(store, client, key, exp, step, role, sid, messages, meta, ih, cols)

    def _generate(self, store, client, key, exp, step, role, sid, messages, meta, ih, cols) -> dict:
        while True:
            started = now()
            g = client.chat(messages)
            rec = {"key": key, "exp": exp, "step": step, "role": role, "model": client.spec.name, "sid": sid,
                   **cols, "meta": meta or {}, "output": g.output, "raw_output": g.raw_output if g.raw_output != g.output else None,
                   "status": g.status, "finish_reason": g.finish_reason, "prompt_tokens": g.prompt_tokens,
                   "completion_tokens": g.completion_tokens, "latency_s": round(g.latency_s, 3),
                   "started_at": started, "finished_at": now(), "input_hash": ih,
                   "prompt_version": PROMPT_VERSION, "error": g.error,
                   "backend": self.backend, "provider": g.provider, "cost": g.cost}
            store.append(rec, messages)
            with self._lock:
                self._stats["calls"] += 1
                self._stats["tokens"] += (g.prompt_tokens or 0) + (g.completion_tokens or 0)
                self._stats["errors"] += g.status == "error"
                if g.status == "error":
                    self._consecutive_errors += 1
                    if self._consecutive_errors > 200:
                        raise TooManyErrors(f"too many consecutive call errors (last: {g.error})")
                else:
                    self._consecutive_errors = 0
            if g.status != "error" or store.errors(key, ih) >= self.max_attempts:
                return rec
            time.sleep(min(30, 2 ** store.errors(key, ih)))

    def parallel(self, fn, items: list, desc: str) -> None:
        """Run fn(item) for every item with `concurrency` threads.
        Progress: a bar on this lane's line (finished traces, rate, ETA) and a log-file line every 5%."""
        if not items:
            plog.info("%s: nothing to do", desc)
            return
        t0 = time.time()
        n, done = len(items), 0
        step = max(1, n // 20)
        slot = getattr(self._tls, "slot", 0)
        b = bar(n, desc, position=slot, leave=slot == 0)
        ex = ThreadPoolExecutor(max_workers=min(self.concurrency, n))
        try:
            futures = {ex.submit(fn, it) for it in items}
            while futures:
                finished, futures = wait(futures, return_when=FIRST_EXCEPTION, timeout=60)
                for f in finished:
                    f.result()
                    done += 1
                    b.update(1)
                    if done % step == 0 or done == n:
                        plog.info("%s: %d/%d (%.0fs)", desc, done, n, time.time() - t0)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            b.close()
        ex.shutdown(wait=True)


def split_pairs(pairs: list[tuple[str, str]], n: int) -> list[list[tuple[str, str]]]:
    """Distribute pairs over n lanes. A coordinator's pairs stay together (C stays loaded) unless
    splitting a group lowers the most loaded lane: one extra model load is cheaper than a lane that
    runs several pairs more than the others."""
    groups: dict[str, list] = {}
    for c, w in pairs:
        groups.setdefault(c, []).append((c, w))

    def assign(chunks):
        lanes: list[list] = [[] for _ in range(n)]
        for ch in sorted(chunks, key=len, reverse=True):
            min(lanes, key=len).extend(ch)
        return lanes

    chunks = list(groups.values())
    best = assign(chunks)
    for _ in range(4 * n):
        if not chunks or max(len(c) for c in chunks) <= 1:
            break
        big = max(chunks, key=len)
        chunks = [c for c in chunks if c is not big] + [big[:(len(big) + 1) // 2], big[(len(big) + 1) // 2:]]
        cand = assign(chunks)
        if max(map(len, cand)) < max(map(len, best)):
            best = cand
    return best


def ok(rec: dict | None) -> str | None:
    return rec["output"] if rec and rec.get("status") == "ok" else None


def read_ids(path: str | Path | None) -> set[str] | None:
    if not path:
        return None
    return {x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()}
