import threading
import time
from dataclasses import dataclass, field
import os
import sys
from typing import Any, Dict, List, Optional

import psutil

try:
    import pynvml  # type: ignore
    _PYNVML_AVAILABLE = True
except Exception:
    _PYNVML_AVAILABLE = False


@dataclass
class Sample:
    t: float
    cpu_percent: float
    mem_rss_mb: float
    gpu_util_percent: Optional[float] = None
    gpu_mem_used_mb: Optional[float] = None
    gpu_power_w: Optional[float] = None
    rapl_power_w: Optional[float] = None


@dataclass
class BenchmarkMetrics:
    name: str
    start_time: float
    end_time: Optional[float] = None
    samples: List[Sample] = field(default_factory=list)

    def to_summary(self) -> Dict[str, Any]:
        duration_s = (self.end_time - self.start_time) if self.end_time else 0.0
        cpu_values = [s.cpu_percent for s in self.samples]
        gpu_values = [s.gpu_util_percent for s in self.samples if s.gpu_util_percent is not None]
        mem_values = [s.mem_rss_mb for s in self.samples]
        return {
            "name": self.name,
            "duration_s": duration_s,
            "num_samples": len(self.samples),
            "cpu_percent_avg": sum(cpu_values) / len(cpu_values) if cpu_values else None,
            "cpu_percent_max": max(cpu_values) if cpu_values else None,
            "gpu_util_percent_avg": sum(gpu_values) / len(gpu_values) if gpu_values else None,
            "gpu_util_percent_max": max(gpu_values) if gpu_values else None,
            "mem_rss_mb_max": max(mem_values) if mem_values else None,
        }


class MetricsSampler:
    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._current: Optional[BenchmarkMetrics] = None
        self._process = psutil.Process()
        self._nvml_handles: Optional[List[Any]] = None
        # RAPL state (Linux only)
        self._rapl_energy_path: Optional[str] = None
        self._rapl_last_energy_uj: Optional[int] = None
        self._rapl_last_t: Optional[float] = None

    def _init_nvml(self) -> None:
        if not _PYNVML_AVAILABLE:
            return
        try:
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            self._nvml_handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(device_count)]
        except Exception:
            self._nvml_handles = None

    def _init_rapl(self) -> None:
        if sys.platform != "linux":
            return
        # Try package-0
        base = "/sys/class/powercap/intel-rapl:0/energy_uj"
        if os.path.exists(base):
            self._rapl_energy_path = base
        else:
            self._rapl_energy_path = None
        self._rapl_last_energy_uj = None
        self._rapl_last_t = None

    def _close_nvml(self) -> None:
        if _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def _gpu_metrics(self) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if not self._nvml_handles:
            return None, None, None
        try:
            # Aggregate utilization across GPUs
            utils = []
            mem_used = []
            powers_w = []
            for h in self._nvml_handles:
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                try:
                    p_mw = pynvml.nvmlDeviceGetPowerUsage(h)
                    powers_w.append(float(p_mw) / 1000.0)
                except Exception:
                    pass
                utils.append(float(util.gpu))
                mem_used.append(float(mem.used) / (1024 * 1024))
            avg_power = (sum(powers_w) / len(powers_w)) if powers_w else None
            return sum(utils) / len(utils), sum(mem_used), avg_power
        except Exception:
            return None, None, None

    def _rapl_power(self, now: float) -> Optional[float]:
        path = self._rapl_energy_path
        if not path:
            return None
        try:
            with open(path, "r") as f:
                energy_uj = int(f.read().strip())
        except Exception:
            return None
        last_e = self._rapl_last_energy_uj
        last_t = self._rapl_last_t
        self._rapl_last_energy_uj = energy_uj
        self._rapl_last_t = now
        if last_e is None or last_t is None:
            return None
        delta_j = max(0.0, (energy_uj - last_e) / 1_000_000.0)
        dt = max(1e-6, now - last_t)
        return delta_j / dt

    def _run(self) -> None:
        self._init_nvml()
        self._init_rapl()
        # Prime psutil CPU measurement
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            if self._current is None:
                time.sleep(self.interval_s)
                continue
            now = time.time()
            cpu = psutil.cpu_percent(interval=None)
            mem_mb = float(self._process.memory_info().rss) / (1024 * 1024)
            gpu_util, gpu_mem, gpu_power = self._gpu_metrics()
            rapl_power = self._rapl_power(now)
            self._current.samples.append(Sample(t=now, cpu_percent=cpu, mem_rss_mb=mem_mb, gpu_util_percent=gpu_util, gpu_mem_used_mb=gpu_mem, gpu_power_w=gpu_power, rapl_power_w=rapl_power))
            time.sleep(self.interval_s)
        self._close_nvml()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="MetricsSampler", daemon=True)
        self._thread.start()

    def begin_benchmark(self, name: str) -> None:
        self._current = BenchmarkMetrics(name=name, start_time=time.time())
        # Take an immediate sample so very short benchmarks still have data
        now = time.time()
        cpu = psutil.cpu_percent(interval=None)
        mem_mb = float(self._process.memory_info().rss) / (1024 * 1024)
        gpu_util, gpu_mem, gpu_power = self._gpu_metrics()
        rapl_power = self._rapl_power(now)
        self._current.samples.append(Sample(t=now, cpu_percent=cpu, mem_rss_mb=mem_mb, gpu_util_percent=gpu_util, gpu_mem_used_mb=gpu_mem, gpu_power_w=gpu_power, rapl_power_w=rapl_power))

    def end_benchmark(self) -> BenchmarkMetrics:
        if not self._current:
            raise RuntimeError("No benchmark in progress")
        # Force a final sample at end to record closing state
        now = time.time()
        cpu = psutil.cpu_percent(interval=None)
        mem_mb = float(self._process.memory_info().rss) / (1024 * 1024)
        gpu_util, gpu_mem, gpu_power = self._gpu_metrics()
        rapl_power = self._rapl_power(now)
        self._current.samples.append(Sample(t=now, cpu_percent=cpu, mem_rss_mb=mem_mb, gpu_util_percent=gpu_util, gpu_mem_used_mb=gpu_mem, gpu_power_w=gpu_power, rapl_power_w=rapl_power))
        self._current.end_time = now
        result = self._current
        self._current = None
        return result

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None


