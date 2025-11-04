import time
from pydantic import BaseModel, ConfigDict
import torch
from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark
from benchmark_ai.metrics import MetricsSampler


logger = Logger().get_logger("MatMul")


class MatMulConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    size: int = 1024
    dtype: torch.dtype = torch.float32
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    num_threads: int = 1
    num_iters: int = 10
    warmup_iters: int = 5
    verbose: bool = True


def benchmark_matmul(config: MatMulConfig) -> None:
    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("matmul")

    mat1 = torch.randn(config.size, config.size, device=config.device, dtype=config.dtype)
    mat2 = torch.randn(config.size, config.size, device=config.device, dtype=config.dtype)

    for _ in range(config.warmup_iters):
        torch.matmul(mat1, mat2)
        if config.device.type == "cuda":
            torch.cuda.synchronize()

    start_time = time.time()
    result = None
    for _ in range(config.num_iters):
        result = torch.matmul(mat1, mat2)
        if config.device.type == "cuda":
            torch.cuda.synchronize()
    end_time = time.time()

    metrics = sampler.end_benchmark()
    sampler.stop()

    duration = end_time - start_time
    summary = metrics.to_summary()
    logger.info(f"MatMul avg time/iter: {duration / max(1, config.num_iters):.6f} seconds over {config.num_iters} iters")
    logger.info(
        f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%"
    )
    if summary["gpu_util_percent_avg"] is not None:
        logger.info(
            f"GPU util avg/max: {summary['gpu_util_percent_avg']}/{summary['gpu_util_percent_max']}%"
        )
    if summary["mem_rss_mb_max"] is not None:
        logger.info(f"Max RSS: {summary['mem_rss_mb_max']:.1f} MB")
    return result


def _run_matmul_default() -> None:
    benchmark_matmul(MatMulConfig())


try:
    register_benchmark("matmul", _run_matmul_default)
except Exception:
    pass


