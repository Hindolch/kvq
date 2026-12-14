"""GPU memory readings: pynvml first, nvidia-smi as fallback, None when no NVIDIA GPU."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time


def _device_index() -> int:
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


class Gpu:
    """Reads name and used/total memory (MiB) of one device."""

    def __init__(self, index: int | None = None):
        self.index = _device_index() if index is None else index
        self._handle = None
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self._nvml = pynvml
        except Exception:
            self._handle = None
        self._smi = shutil.which("nvidia-smi")

    @property
    def available(self) -> bool:
        return self._handle is not None or self._smi is not None

    def _query_smi(self, field: str) -> str | None:
        if not self._smi:
            return None
        try:
            out = subprocess.run(
                [self._smi, f"--query-gpu={field}", "--format=csv,noheader,nounits", "-i", str(self.index)],
                capture_output=True, text=True, timeout=10,
            )
            return out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else None
        except Exception:
            return None

    def name(self) -> str:
        if self._handle is not None:
            n = self._nvml.nvmlDeviceGetName(self._handle)
            return n.decode() if isinstance(n, bytes) else n
        return self._query_smi("name") or "unknown"

    def used_mb(self) -> float | None:
        if self._handle is not None:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20
        v = self._query_smi("memory.used")
        return float(v) if v else None

    def total_mb(self) -> float | None:
        if self._handle is not None:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).total / 2**20
        v = self._query_smi("memory.total")
        return float(v) if v else None

    def env_info(self) -> dict:
        return {
            "gpu_name": self.name(),
            "memory_total_mb": self.total_mb(),
            "driver_version": self._query_smi("driver_version"),
        }


class PeakSampler:
    """Background thread that samples used GPU memory every `interval` s and keeps the peak."""

    def __init__(self, gpu: Gpu, interval: float = 0.2):
        self.gpu = gpu
        self.interval = interval
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self.gpu.used_mb()
            if v is not None and (self.peak_mb is None or v > self.peak_mb):
                self.peak_mb = v
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


def wait_for_settle(gpu: Gpu, seconds: float = 1.0) -> float | None:
    """Give the driver a moment after load/unload, then read used memory."""
    time.sleep(seconds)
    return gpu.used_mb()
