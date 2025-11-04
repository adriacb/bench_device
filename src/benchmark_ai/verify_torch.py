import torch
import platform
import torchvision
import torchaudio
from benchmark_ai.logger import Logger

logger = Logger().get_logger("benchmark_ai")


def main() -> None:
    logger.info(f"Torch version: {torch.__version__}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"Python version: {platform.python_version()}")

    if torch.cuda.is_available():
        logger.info(f"CUDA is available")
        logger.info(f"CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"CUDA device {i}: {torch.cuda.get_device_name(i)}")

    elif torch.backends.mps.is_available():
        logger.info(f"MPS is available")
        logger.info(f"MPS device count: {torch.backends.mps.device_count()}")
        for i in range(torch.backends.mps.device_count()):
            logger.info(f"MPS device {i}: {torch.backends.mps.get_device_name(i)}")

    elif hasattr(torch.version, "hip") and torch.version.hip:
        logger.info(f"HIP is available")
        logger.info(f"ROCm version: {torch.version.hip}")
    else:
        logger.info(f"No GPU is available, using CPU.")

    logger.info(f"PyTorch is ready")

if __name__ == "__main__":
    main()