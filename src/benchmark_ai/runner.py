import csv
import os
import time
import platform
import sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

from benchmark_ai.benchmarks import get_benchmarks
from benchmark_ai.metrics import MetricsSampler
from benchmark_ai.logger import Logger


logger = Logger().get_logger("Runner")


@dataclass
class BenchmarkResult:
    name: str
    start_time: float
    end_time: float
    duration_s: float
    cpu_percent_avg: Optional[float]
    cpu_percent_max: Optional[float]
    gpu_util_percent_avg: Optional[float]
    gpu_util_percent_max: Optional[float]
    mem_rss_mb_max: Optional[float]
    gpu_power_w_avg: Optional[float] = None
    gpu_power_w_max: Optional[float] = None
    rapl_power_w_avg: Optional[float] = None
    rapl_power_w_max: Optional[float] = None
    # System metadata
    os: str = ""
    python: str = ""
    torch: str = ""
    device_backend: str = ""
    device_name: str = ""


def _get_system_metadata() -> Dict[str, str]:
    info: Dict[str, str] = {}
    info["os"] = platform.platform()
    info["python"] = sys.version.split(" ")[0]
    try:
        import torch  # type: ignore

        info["torch"] = getattr(torch, "__version__", "unknown")
        backend = "cpu"
        device_name = platform.processor() or "CPU"
        # Distinguish CUDA vs ROCm vs MPS
        if getattr(torch.cuda, "is_available", lambda: False)():
            # On ROCm, torch.version.hip is set
            if getattr(torch.version, "hip", None):
                backend = "rocm"
            else:
                backend = "cuda"
            try:
                device_name = torch.cuda.get_device_name(0)
            except Exception:
                device_name = "GPU"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            backend = "mps"
            device_name = "Apple MPS"
        info["device_backend"] = backend
        info["device_name"] = device_name
    except Exception:
        info["torch"] = "not-installed"
        info["device_backend"] = "cpu"
        info["device_name"] = platform.processor() or "CPU"
    return info


class BenchmarkRunner:
    def __init__(self, sample_interval_s: float = 0.2) -> None:
        self.sample_interval_s = sample_interval_s

    def run_all(self, output_csv: str, samples_csv: Optional[str] = None) -> List[BenchmarkResult]:
        benchmarks = get_benchmarks()
        if not benchmarks:
            logger.info("No benchmarks registered")
            return []

        sampler = MetricsSampler(interval_s=self.sample_interval_s)
        sampler.start()
        results: List[BenchmarkResult] = []
        sysmeta = _get_system_metadata()

        for name, fn in benchmarks.items():
            logger.info(f"Running benchmark: {name}")
            sampler.begin_benchmark(name)
            start = time.time()
            fn()
            end = time.time()
            metrics = sampler.end_benchmark()
            summary = metrics.to_summary()
            # Compute power aggregates from samples when present
            gpu_powers = [s.gpu_power_w for s in metrics.samples if s.gpu_power_w is not None]
            rapl_powers = [s.rapl_power_w for s in metrics.samples if s.rapl_power_w is not None]
            result = BenchmarkResult(
                name=name,
                start_time=start,
                end_time=end,
                duration_s=end - start,
                cpu_percent_avg=summary.get("cpu_percent_avg"),
                cpu_percent_max=summary.get("cpu_percent_max"),
                gpu_util_percent_avg=summary.get("gpu_util_percent_avg"),
                gpu_util_percent_max=summary.get("gpu_util_percent_max"),
                mem_rss_mb_max=summary.get("mem_rss_mb_max"),
                gpu_power_w_avg=(sum(gpu_powers) / len(gpu_powers)) if gpu_powers else None,
                gpu_power_w_max=(max(gpu_powers) if gpu_powers else None),
                rapl_power_w_avg=(sum(rapl_powers) / len(rapl_powers)) if rapl_powers else None,
                rapl_power_w_max=(max(rapl_powers) if rapl_powers else None),
                os=sysmeta.get("os", ""),
                python=sysmeta.get("python", ""),
                torch=sysmeta.get("torch", ""),
                device_backend=sysmeta.get("device_backend", ""),
                device_name=sysmeta.get("device_name", ""),
            )
            results.append(result)
            if samples_csv:
                self._append_samples_csv(samples_csv, metrics)
            logger.info(f"Finished {name} in {result.duration_s:.6f}s")

        sampler.stop()
        self._write_csv(output_csv, results)
        logger.info(f"Wrote CSV: {os.path.abspath(output_csv)}")
        return results

    def _write_csv(self, path: str, results: List[BenchmarkResult]) -> None:
        fieldnames = list(asdict(results[0]).keys()) if results else []
        with open(path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))

    def _append_samples_csv(self, path: str, metrics) -> None:
        first = not os.path.exists(path)
        fieldnames = [
            "name",
            "t",
            "cpu_percent",
            "mem_rss_mb",
            "gpu_util_percent",
            "gpu_mem_used_mb",
            "gpu_power_w",
            "rapl_power_w",
        ]
        with open(path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if first:
                writer.writeheader()
            for s in metrics.samples:
                writer.writerow({
                    "name": metrics.name,
                    "t": s.t,
                    "cpu_percent": s.cpu_percent,
                    "mem_rss_mb": s.mem_rss_mb,
                    "gpu_util_percent": s.gpu_util_percent,
                    "gpu_mem_used_mb": s.gpu_mem_used_mb,
                    "gpu_power_w": s.gpu_power_w,
                    "rapl_power_w": s.rapl_power_w,
                })


