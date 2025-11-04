import time
from pydantic import BaseModel, ConfigDict
import torch
import torch.nn as nn
from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark
from benchmark_ai.metrics import MetricsSampler


logger = Logger().get_logger("MLBench")


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int = 1024, hidden: int = 2048) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 512),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InferenceConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    batch_size: int = 32
    image_size: int = 224
    input_dim: int = 1024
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


def benchmark_cnn_inference(cfg: InferenceConfig) -> None:
    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("cnn_inference")

    model = SimpleCNN().to(cfg.device)
    x = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=cfg.device)
    _run_timed_iters(lambda: model(x), cfg.warmup_iters, cfg.device)
    duration = _run_timed_iters(lambda: model(x), cfg.num_iters, cfg.device)

    metrics = sampler.end_benchmark()
    sampler.stop()

    summary = metrics.to_summary()
    logger.info(f"CNN avg/iter: {duration / max(1, cfg.num_iters):.6f}s over {cfg.num_iters} iters")
    logger.info(f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%")


def benchmark_mlp_inference(cfg: InferenceConfig) -> None:
    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("mlp_inference")

    model = SimpleMLP(input_dim=cfg.input_dim).to(cfg.device)
    x = torch.randn(cfg.batch_size, cfg.input_dim, device=cfg.device)
    _run_timed_iters(lambda: model(x), cfg.warmup_iters, cfg.device)
    duration = _run_timed_iters(lambda: model(x), cfg.num_iters, cfg.device)

    metrics = sampler.end_benchmark()
    sampler.stop()

    summary = metrics.to_summary()
    logger.info(f"MLP avg/iter: {duration / max(1, cfg.num_iters):.6f}s over {cfg.num_iters} iters")
    logger.info(f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%")


def _run_cnn_default() -> None:
    benchmark_cnn_inference(InferenceConfig())


def _run_mlp_default() -> None:
    benchmark_mlp_inference(InferenceConfig())


for name, fn in {
    "cnn_inference": _run_cnn_default,
    "mlp_inference": _run_mlp_default,
}.items():
    try:
        register_benchmark(name, fn)
    except Exception:
        pass


