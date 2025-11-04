import time
from pydantic import BaseModel, ConfigDict
import torch
import torch.nn as nn
from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark
from benchmark_ai.metrics import MetricsSampler

logger = Logger().get_logger("ORTBench")

try:
    import onnxruntime as ort  # type: ignore
    import onnx  # noqa: F401
    _ORT_AVAILABLE = True
except Exception:
    _ORT_AVAILABLE = False


class ORTConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    input_dim: int = 1024
    hidden: int = 2048
    batch_size: int = 64
    num_iters: int = 50
    warmup_iters: int = 10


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


def _export_mlp_to_onnx(model: nn.Module, input_dim: int) -> bytes:
    model.eval()
    dummy = torch.randn(1, input_dim)
    f = torch.onnx.export_to_pretty_string  # type: ignore[attr-defined]
    # Use in-memory export via torch.onnx.export with a buffer
    import io
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        dummy,
        buf,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    return buf.getvalue()


def benchmark_ort_mlp(cfg: ORTConfig) -> None:
    if not _ORT_AVAILABLE:
        logger.info("onnxruntime not available; skipping ORT benchmark")
        return

    # Build and export
    mlp = SimpleMLP(input_dim=cfg.input_dim, hidden=cfg.hidden)
    onnx_bytes = _export_mlp_to_onnx(mlp, cfg.input_dim)

    providers = [
        ("CUDAExecutionProvider" if (cfg.device.type == "cuda") else "CPUExecutionProvider")
    ]
    sess = ort.InferenceSession(onnx_bytes, providers=[providers[0]])

    import numpy as np
    x = np.random.randn(cfg.batch_size, cfg.input_dim).astype("float32")

    def run_once():
        sess.run(["output"], {"input": x})

    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("ort_mlp")

    # warmup
    for _ in range(cfg.warmup_iters):
        run_once()
    # measured
    start = time.time()
    for _ in range(cfg.num_iters):
        run_once()
    end = time.time()

    metrics = sampler.end_benchmark()
    sampler.stop()

    duration = end - start
    summary = metrics.to_summary()
    logger.info(
        f"ORT MLP avg/iter: {duration / max(1, cfg.num_iters):.6f}s over {cfg.num_iters} iters"
    )
    logger.info(f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%")


def _run_ort_default() -> None:
    benchmark_ort_mlp(ORTConfig())

try:
    register_benchmark("ort_mlp", _run_ort_default)
except Exception:
    pass
