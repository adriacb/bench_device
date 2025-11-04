from benchmark_ai.logger import Logger
from benchmark_ai.benchmarks import register_benchmark

logger = Logger().get_logger("TRTBench")

try:
    import tensorrt as trt  # type: ignore
    _TRT_AVAILABLE = True
except Exception:
    _TRT_AVAILABLE = False


def benchmark_tensorrt_placeholder() -> None:
    if not _TRT_AVAILABLE:
        logger.info("TensorRT not available; skipping TensorRT benchmark")
        return
    # Placeholder: full TensorRT engine build is environment-specific; integrate later
    logger.info("TensorRT is installed; add specific model benchmarks as needed.")


try:
    register_benchmark("tensorrt_placeholder", benchmark_tensorrt_placeholder)
except Exception:
    pass


