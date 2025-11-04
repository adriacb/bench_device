import time
from pydantic import BaseModel, ConfigDict
import torch
from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark
from benchmark_ai.metrics import MetricsSampler

try:
    import torchvision.models as tvm
    _TORCHVISION_AVAILABLE = True
except Exception:
    _TORCHVISION_AVAILABLE = False


logger = Logger().get_logger("VisionBench")


class VisionConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    batch_size: int = 16
    image_size: int = 224
    num_iters: int = 50
    warmup_iters: int = 10


def _run_timed_iters(fn, iters: int, device: torch.device) -> float:
    start = time.time()
    for _ in range(iters):
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
    end = time.time()
    return end - start


def benchmark_resnet50_inference(cfg: VisionConfig) -> None:
    if not _TORCHVISION_AVAILABLE:
        logger.info("torchvision not available; skipping resnet50 benchmark")
        return

    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("vision_resnet50")

    model = tvm.resnet50(weights=None).to(cfg.device)
    model.eval()
    x = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=cfg.device)
    with torch.inference_mode():
        _run_timed_iters(lambda: model(x), cfg.warmup_iters, cfg.device)
        duration = _run_timed_iters(lambda: model(x), cfg.num_iters, cfg.device)

    metrics = sampler.end_benchmark()
    sampler.stop()

    summary = metrics.to_summary()
    logger.info(f"ResNet50 avg/iter: {duration / max(1, cfg.num_iters):.6f}s over {cfg.num_iters} iters")
    logger.info(f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%")


def _run_resnet_default() -> None:
    benchmark_resnet50_inference(VisionConfig())


try:
    register_benchmark("vision_resnet50", _run_resnet_default)
except Exception:
    pass


