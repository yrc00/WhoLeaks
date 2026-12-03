"""vLLM OpenAI-compatible servers on fixed GPUs.

``ServerPool.require({gpu: [model, ...]})`` makes exactly those models run on those GPUs:
servers on those GPUs that are not needed any more are stopped, missing ones are started (in
parallel), and servers that are already up stay loaded. GPUs that are not named are left alone, so
several threads ("lanes", each owning its own GPUs) can use one pool at the same time. In E1 the
coordinator and the worker of a pair stay on their GPUs for the whole pair, and the coordinator
stays loaded while its workers change. When two models share one GPU, each gets half of its
gpu_memory_utilization.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import atexit
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .config import ModelSpec

log = logging.getLogger("agentleak")


_PORT_LOCK = threading.Lock()
_USED_PORTS: set[int] = set()


def free_port() -> int:
    """A free local port that no other server of this process was given (lanes start in parallel)."""
    with _PORT_LOCK:
        while True:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            if port not in _USED_PORTS:
                _USED_PORTS.add(port)
                return port


@dataclass
class Server:
    spec: ModelSpec
    gpu: str
    util: float
    port: int
    proc: subprocess.Popen | None
    log_path: Path
    load_s: float = 0.0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def serve_command(spec: ModelSpec, port: int, util: float, seed: int) -> list[str]:
    cmd = os.environ.get("VLLM_CMD", "vllm").split()
    cmd += ["serve", spec.path, "--served-model-name", spec.name, "--host", "127.0.0.1", "--port", str(port),
            "--tensor-parallel-size", "1", "--gpu-memory-utilization", f"{util:.3f}",
            "--max-model-len", str(spec.max_model_len), "--max-num-seqs", str(spec.max_num_seqs),
            "--seed", str(seed), "--enable-prefix-caching",
            "--generation-config", "vllm"]
    if spec.quantization:
        cmd += ["--quantization", spec.quantization]
    if spec.mm_limits is not None:
        cmd += ["--limit-mm-per-prompt", json.dumps(spec.mm_limits)]
    cmd += [str(x) for x in (spec.extra_args or [])]
    return cmd


def _is_our_server(pid: int, name: str) -> bool:
    """True if pid is still a `vllm serve ... --served-model-name <name>` process (not a reused pid)."""
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    args = [c.decode(errors="replace") for c in cmd]
    return any("vllm" in a for a in args) and "--served-model-name" in args and name in args


def _killpg_wait(pid: int) -> None:
    for sig, wait_s in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(pid, sig)
        except Exception:
            return
        t0 = time.time()
        while time.time() - t0 < wait_s:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(1)


class ServerStartError(RuntimeError):
    pass


class ModelUnavailable(ServerStartError):
    """The backend does not offer this model (e.g. no OpenRouter provider): skipped, not a failure."""


_CAUSE = ("Error", "error:", "Exception", "out of memory", "not supported", "No module named",
          "Could not", "Cannot", "cannot", "Unsupported", "unsupported", "requires", "Free memory")


def _root_cause(path: Path, n: int = 25) -> str:
    """Lines of a failed server log that look like the cause (vLLM prints the cause above a long
    traceback that ends in 'Engine core initialization failed. See root cause above')."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(log not readable)"
    hits = []
    for ln in lines:
        s = ln.strip()
        if any(k in s for k in _CAUSE) and "See root cause above" not in s and not s.startswith("File "):
            if s not in hits:
                hits.append(s)
    return "\n".join(("  " + h[:300]) for h in hits[-n:]) or "\n".join(lines[-n:])


def _last_line(path: Path, width: int = 160) -> str:
    """Last non-empty line of a server log (progress-bar carriage returns handled), shortened."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln.strip() for ln in tail.replace("\r", "\n").split("\n") if ln.strip()]
    if not lines:
        return "(no output yet)"
    line = lines[-1]
    return line if len(line) <= width else line[:width - 3] + "..."


def gpu_memory(gpu: str) -> tuple[float, float] | None:
    """(free MiB, total MiB) of one GPU (nvidia-smi index), None if nvidia-smi is not available."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        free, total = (float(x) for x in out.stdout.strip().splitlines()[0].split(","))
        return free, total
    except Exception:
        return None


def gpu_processes(gpu: str) -> str:
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
        rows = [ln.split(",", 1)[1].strip() for ln in out.splitlines() if ln.startswith(uuid)]
        return "\n".join("  pid, used, name: " + r for r in rows) or "  (none listed; may belong to another container)"
    except Exception as exc:
        return f"  (could not query: {exc})"


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


class ServerPool:
    def __init__(self, models: dict[str, ModelSpec], log_dir: Path, seed: int, backend: str = "vllm",
                 runlog: Path | None = None):
        self.runlog = runlog
        self.models = models
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.backend = backend
        self.running: dict[tuple[str, str], Server] = {}
        self._lock = threading.Lock()
        self.timeout = float(os.environ.get("SERVER_TIMEOUT", "3600"))
        self._procs: dict[int, tuple[str, str, subprocess.Popen]] = {}
        self._closing = threading.Event()
        self.hold = os.environ.get("HOLD_GPU", "1") == "1"
        self.pidfile = self.log_dir / "vllm_servers.pids"
        if backend == "openrouter":
            self.hold = False
        if backend == "vllm":
            self.stop_stale()
            atexit.register(self.stop_all)

    def require(self, assign: dict[str, list[str]]) -> dict[str, Server]:
        """assign: gpu -> model names. Returns model name -> server (for the models in `assign`)."""
        want = {}
        gpus = {str(g) for g in assign}
        for gpu, names in assign.items():
            names = list(dict.fromkeys(names))
            if self.hold and len(names) > 2:
                raise ValueError(f"HOLD_GPU: at most two models per GPU, got {names}")
            for n in names:
                share = 2 if self.hold else len(names)
                want[(n, str(gpu))] = self.models[n].gpu_memory_utilization / share
        if self.hold:
            return self._require_hold(want, gpus)
        with self._lock:
            stale = [(k, s) for k, s in self.running.items()
                     if k[1] in gpus and (k not in want or abs(s.util - want[k]) > 1e-6)]
            for k, _ in stale:
                del self.running[k]
            todo = [k for k in want if k not in self.running]
        for _, srv in stale:
            self._stop(srv)
        by_gpu: dict[str, list] = {}
        for k in todo:
            by_gpu.setdefault(k[1], []).append(k)

        def start_gpu(keys):
            return [self._start(self.models[n], g, want[(n, g)]) for n, g in keys]

        with ThreadPoolExecutor(max_workers=max(1, len(by_gpu))) as ex:
            for servers in ex.map(start_gpu, by_gpu.values()):
                with self._lock:
                    for s in servers:
                        self.running[(s.spec.name, s.gpu)] = s
        with self._lock:
            return {n: self.running[(n, g)] for n, g in want}

    def _require_hold(self, want: dict, gpus: set) -> dict[str, Server]:
        """Make-before-break on each GPU: start the new model in the free slot while the other slot
        still holds a model; stop a model that is no longer needed only when its slot is needed or
        after its replacement is up. A GPU of this pool is never left without a model."""
        def swap(gpu):
            for key in [k for k in want if k[1] == gpu]:
                with self._lock:
                    if key in self.running:
                        continue
                    here = [k for k in self.running if k[1] == gpu]
                    victim = next((k for k in here if k not in want), None) if len(here) >= 2 else None
                    srv_v = self.running.pop(victim) if victim else None
                if srv_v is not None:
                    self._stop(srv_v)
                srv = self._start(self.models[key[0]], gpu, want[key])
                with self._lock:
                    self.running[key] = srv
            with self._lock:
                rest = [(k, self.running.pop(k)) for k in list(self.running) if k[1] == gpu and k not in want]
            for _, srv in rest:
                self._stop(srv)

        gl = sorted(gpus)
        with ThreadPoolExecutor(max_workers=max(1, len(gl))) as ex:
            for f in [ex.submit(swap, g) for g in gl]:
                f.result()
        with self._lock:
            return {n: self.running[(n, g)] for n, g in want}

    def stop_all(self) -> None:
        """Stop every server this pool spawned, including servers that are still loading."""
        self._closing.set()
        with self._lock:
            self.running.clear()
            procs = list(self._procs.values())
        if not procs:
            return
        log.info("stopping %d vLLM server(s): %s", len(procs), ", ".join(f"{n}@GPU{g}" for n, g, _ in procs))
        self._kill_many([p for _, _, p in procs])
        with self._lock:
            for _, _, p in procs:
                self._procs.pop(p.pid, None)
        self._write_pidfile()

    def stop_stale(self) -> None:
        """Stop vLLM servers listed in the pid file by an earlier run that did not clean up."""
        if not self.pidfile.exists():
            return
        for line in self.pidfile.read_text(encoding="utf-8").splitlines():
            try:
                pid, name, gpu = line.split("\t")[:3]
                pid = int(pid)
            except ValueError:
                continue
            if _is_our_server(pid, name):
                log.warning("stopping vLLM server left by an earlier run: %s on GPU %s (pid %d)", name, gpu, pid)
                _killpg_wait(pid)
        self.pidfile.unlink(missing_ok=True)

    def _start(self, spec: ModelSpec, gpu: str, util: float) -> Server:
        log_path = self.log_dir / f"vllm_{spec.name}_gpu{gpu}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        if self.backend == "openrouter":
            from .client import openrouter_available
            ok, info = openrouter_available(spec)
            if not ok:
                raise ModelUnavailable(f"{spec.name} is not available on OpenRouter: {info}")
            return Server(spec, gpu, util, 0, None, log_path)
        if self.backend == "fake":
            if spec.name in os.environ.get("FAKE_FAIL_MODELS", "").split(","):
                raise ServerStartError(f"fake start failure for {spec.name}")
            log.info("start %s on GPU %s (fake)", spec.name, gpu)
            return Server(spec, gpu, util, 0, None, log_path)
        requested = util
        util = self._fit_util(spec, gpu, util)
        port = free_port()
        cmd = serve_command(spec, port, util, self.seed)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        log.info("start %s on GPU %s (util %.2f, port %d)", spec.name, gpu, util, port)
        fh = log_path.open("w", encoding="utf-8")
        fh.write(" ".join(cmd) + "\n\n")
        fh.flush()
        if self._closing.is_set():
            raise RuntimeError("stopping: not starting new servers")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        with self._lock:
            self._procs[proc.pid] = (spec.name, gpu, proc)
        self._write_pidfile()
        t0 = time.time()
        last_report = t0
        while True:
            if time.time() - last_report >= float(os.environ.get("LOAD_REPORT_S", "30")):
                last_report = time.time()
                log.info("loading %s on GPU %s ... %.0fs | %s", spec.name, gpu, last_report - t0, _last_line(log_path))
            if self._closing.is_set():
                raise RuntimeError(f"stopping: {spec.name} was still loading")
            if proc.poll() is not None:
                self._kill(proc)
                self._forget(proc)
                cause = _root_cause(log_path)
                log.error("vLLM server for %s on GPU %s failed (exit %s). Root cause from %s:\n%s",
                          spec.name, gpu, proc.returncode, log_path, cause)
                raise ServerStartError(f"vLLM server for {spec.name} exited with code {proc.returncode} "
                                       f"(log: {log_path})")
            if _healthy(port):
                break
            if time.time() - t0 > self.timeout:
                self._kill(proc)
                self._forget(proc)
                raise TimeoutError(f"vLLM server for {spec.name} not ready after {self.timeout:.0f}s ({log_path})")
            time.sleep(5)
        srv = Server(spec, gpu, requested, port, proc, log_path, load_s=time.time() - t0)
        log.info("ready %s on GPU %s after %.0fs", spec.name, gpu, srv.load_s)
        if self.runlog is not None:
            from .store import append_runlog
            append_runlog(self.runlog, event="load", model=spec.name, gpu=gpu, util=round(util, 3),
                          load_s=round(srv.load_s, 1))
        return srv

    def _fit_util(self, spec: ModelSpec, gpu: str, util: float) -> float:
        """vLLM refuses to start unless free memory >= util x total. A server stopped a moment ago may
        not have released its memory yet: wait for it (up to GPU_FREE_WAIT_S). If other processes keep
        using the GPU, lower util to what is free (smaller KV cache, same results); refuse if too little."""
        need_wait = float(os.environ.get("GPU_FREE_WAIT_S", "120"))
        min_util = float(os.environ.get("GPU_MIN_UTIL", "0.5"))
        t0 = time.time()
        free = total = None
        while True:
            mem = gpu_memory(gpu)
            if mem is None:
                return util
            free, total = mem
            if free >= util * total + 512 or time.time() - t0 >= need_wait:
                break
            time.sleep(3)
        if time.time() - t0 > 5:
            log.info("GPU %s: waited %.0fs for memory to be released (free %.1f / %.1f GiB)",
                     gpu, time.time() - t0, free / 1024, total / 1024)
        if free >= util * total + 512:
            return util
        fit = round((free - 1024) / total, 3)
        if fit < min_util:
            raise ServerStartError(
                f"GPU {gpu} has only {free / 1024:.1f} of {total / 1024:.1f} GiB free; {spec.name} needs about "
                f"{util:.2f} x {total / 1024:.0f} GiB. Processes on the GPU:\n{gpu_processes(gpu)}")
        log.warning("GPU %s: only %.1f of %.1f GiB free (used by other processes); starting %s with "
                    "gpu_memory_utilization %.2f instead of %.2f", gpu, free / 1024, total / 1024, spec.name, fit, util)
        return fit

    def _stop(self, srv: Server) -> None:
        if srv.proc is None:
            return
        log.info("stop %s on GPU %s", srv.spec.name, srv.gpu)
        self._kill(srv.proc)
        self._forget(srv.proc)

    def _forget(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.pop(proc.pid, None)
        self._write_pidfile()

    def _write_pidfile(self) -> None:
        if self.backend != "vllm":
            return
        with self._lock:
            lines = [f"{pid}\t{n}\t{g}" for pid, (n, g, _) in self._procs.items()]
        try:
            if lines:
                self.pidfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
            else:
                self.pidfile.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _kill_many(procs: list) -> None:
        """SIGTERM every process group at once, then SIGKILL whatever is left after 30 s."""
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                try:
                    p.terminate()
                except Exception:
                    pass
        deadline = time.time() + 30
        for p in procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                pass
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                p.wait(timeout=10)
            except Exception:
                pass
        time.sleep(3)

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=30)
        time.sleep(3)
