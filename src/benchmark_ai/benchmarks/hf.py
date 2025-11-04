import time
from typing import List
from pydantic import BaseModel, ConfigDict
import torch
from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark
from benchmark_ai.metrics import MetricsSampler


logger = Logger().get_logger("HFBench")

try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMERS = True
except Exception:
    _SENTENCE_TRANSFORMERS = False


class EmbeddingsConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    batch_size: int = 64
    seq_len: int = 32
    vocab_token: str = "token"
    num_iters: int = 50
    warmup_iters: int = 10


def _make_batch(token: str, seq_len: int, batch: int) -> List[str]:
    sentence = " ".join([token] * seq_len)
    return [sentence] * batch


def benchmark_hf_embeddings(cfg: EmbeddingsConfig) -> None:
    if not _SENTENCE_TRANSFORMERS:
        logger.info("sentence-transformers not available; skipping HF embeddings benchmark")
        return

    sampler = MetricsSampler(interval_s=0.2)
    sampler.start()
    sampler.begin_benchmark("hf_embeddings")

    model = SentenceTransformer(cfg.model_name, device=str(cfg.device))
    batch = _make_batch(cfg.vocab_token, cfg.seq_len, cfg.batch_size)

    def run_once():
        model.encode(batch, convert_to_tensor=True, device=str(cfg.device))

    # warmup
    start = time.time()
    for _ in range(cfg.warmup_iters):
        run_once()
    # measured
    start = time.time()
    for _ in range(cfg.num_iters):
        run_once()
        if cfg.device.type == "cuda":
            torch.cuda.synchronize()
    end = time.time()

    metrics = sampler.end_benchmark()
    sampler.stop()

    duration = end - start
    summary = metrics.to_summary()
    logger.info(
        f"HF embeddings avg/iter: {duration / max(1, cfg.num_iters):.6f}s over {cfg.num_iters} iters"
    )
    logger.info(f"Samples: {summary['num_samples']}, CPU avg/max: {summary['cpu_percent_avg']}/{summary['cpu_percent_max']}%")


def _run_hf_default() -> None:
    benchmark_hf_embeddings(EmbeddingsConfig())


try:
    register_benchmark("hf_embeddings", _run_hf_default)
except Exception:
    pass


