"""Start/stop llama-server (or tests/mock_server.py), wait for health, detect OOM, record VRAM."""

from __future__ import annotations

import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import psutil

from kvq import REPO_ROOT
from kvq.harness.gpu import Gpu, wait_for_settle

MOCK = "mock"
PID_FILE_NAME = ".server.pid"

OOM_PATTERNS = re.compile(
    r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate|"
    r"failed to load model|error loading model|failed to create context|"
    r"ggml_backend_cuda_buffer_type_alloc_buffer",
    re.IGNORECASE,
)
# llama-server b13171: "srv    load_model: initializing, n_slots = 4, n_ctx_slot = 768, kv_unified = 'false'"
# (older builds: "slot   load_model: id  0 | task -1 | new slot n_ctx_slot = 704")
N_CTX_SLOT = re.compile(r"n_ctx_slot\s*=\s*(\d+)")
VERSION_RE = re.compile(r"version:\s*(\S+)\s*\(build\s*(\d+),\s*commit\s*([0-9a-z]+)\)", re.IGNORECASE)
VERSION_RE_OLD = re.compile(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", re.IGNORECASE)


def binary_cmd(binary: str | Path) -> list[str]:
    """'mock' -> the Python mock server; anything else is a llama-server executable path."""
    if str(binary) == MOCK:
        return [sys.executable, str(REPO_ROOT / "tests" / "mock_server.py")]
    p = Path(binary)
    if not p.exists():
        raise FileNotFoundError(f"llama-server binary not found: {p}")
    return [str(p)]


def engine_version(binary: str | Path) -> str:
    """'b13171 (88405c1af)'. Raises if the version line is not recognised."""
    out = subprocess.run(binary_cmd(binary) + ["--version"], capture_output=True, text=True, timeout=60)
    text = (out.stdout or "") + (out.stderr or "")
    m = VERSION_RE.search(text)
    if m:
        return f"b{m.group(2)} ({m.group(3)})"
    m = VERSION_RE_OLD.search(text)
    if m:
        return f"b{m.group(1)} ({m.group(2)})"
    raise RuntimeError(f"could not parse llama-server --version output:\n{text}")


def parse_n_ctx_slot(log_text: str) -> int:
    m = N_CTX_SLOT.search(log_text)
    if not m:
        raise RuntimeError("per-slot n_ctx line not found in server log")
    return int(m.group(1))


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_tree(pid: int, timeout: float = 10) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=timeout)


def kill_stale(pid_file: Path) -> None:
    """Kill a server left behind by a previous, force-killed run (Windows does not reap children)."""
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text().strip())
        p = psutil.Process(pid)
        name = p.name().lower()
        cmd = " ".join(p.cmdline()).lower()
        if "llama-server" in name or "mock_server" in cmd:
            print(f"killing stale server pid {pid}")
            kill_tree(pid)
    except (ValueError, psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    pid_file.unlink(missing_ok=True)


@dataclass
class LaunchResult:
    status: str  # ok | oom | error
    url: str = ""
    idle_vram_mb: float | None = None
    loaded_vram_mb: float | None = None
    n_ctx_slot: int | None = None
    message: str = ""
    log_path: Path | None = None


@dataclass
class LlamaServer:
    binary: str | Path
    model_path: Path
    ctx_total: int
    slots: int
    log_path: Path
    gpu: Gpu | None = None
    health_timeout: float = 120
    extra_args: list[str] = field(default_factory=list)
    pid_file: Path | None = None
    cache_type_k: str | None = None  # None = llama.cpp default (f16); kvq/ sets these
    cache_type_v: str | None = None
    flash_attn: str | None = None  # on | off | auto; None = llama.cpp default (auto)
    proc: subprocess.Popen | None = None

    def command(self, port: int) -> list[str]:
        cmd = binary_cmd(self.binary) + [
            "-m", str(self.model_path),
            "-ngl", "99",
            "-c", str(self.ctx_total),
            "--parallel", str(self.slots),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if str(self.binary) != MOCK:
            # b13171 defaults: --fit on would silently shrink unset params to fit VRAM, hiding OOMs;
            # --cache-ram 8192 would reserve host RAM for a prompt cache we deliberately defeat.
            cmd += ["-fit", "off", "--cache-ram", "0"]
        if self.cache_type_k:
            cmd += ["--cache-type-k", self.cache_type_k]
        if self.cache_type_v:
            cmd += ["--cache-type-v", self.cache_type_v]
        if self.flash_attn:
            cmd += ["-fa", self.flash_attn]
        return cmd + list(self.extra_args)

    def start(self) -> LaunchResult:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        idle = self.gpu.used_mb() if self.gpu else None
        port = find_free_port()
        url = f"http://127.0.0.1:{port}"
        cmd = self.command(port)
        logf = open(self.log_path, "w", encoding="utf-8", errors="replace")
        logf.write("# cmd: " + " ".join(cmd) + "\n")
        logf.flush()
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
        logf.close()
        if self.pid_file:
            self.pid_file.parent.mkdir(parents=True, exist_ok=True)
            self.pid_file.write_text(str(self.proc.pid))

        deadline = time.monotonic() + self.health_timeout
        healthy = False
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                r = httpx.get(f"{url}/health", timeout=2)
                if r.status_code == 200:
                    healthy = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)

        log_text = self.read_log()
        if not healthy:
            exited = self.proc.poll() is not None
            self.stop()
            if OOM_PATTERNS.search(log_text):
                line = next((ln for ln in log_text.splitlines() if OOM_PATTERNS.search(ln)), "")
                return LaunchResult("oom", url, idle, None, None, line.strip()[:300], self.log_path)
            why = f"server exited with code {self.proc.returncode}" if exited else \
                f"health check timed out after {self.health_timeout:.0f}s"
            return LaunchResult("error", url, idle, None, None, why, self.log_path)

        loaded = wait_for_settle(self.gpu) if self.gpu else None
        n_ctx_slot = parse_n_ctx_slot(log_text)
        return LaunchResult("ok", url, idle, loaded, n_ctx_slot, "", self.log_path)

    def read_log(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return ""

    def stop(self) -> None:
        if self.proc is not None:
            kill_tree(self.proc.pid)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self.pid_file:
            self.pid_file.unlink(missing_ok=True)

    def __enter__(self) -> "LlamaServer":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
