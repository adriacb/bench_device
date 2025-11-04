## Usage by platform

### Windows (CPU only)
- Sync dependencies:
```bash
uv sync --extra cpu
```
- Run all benchmarks and export summaries and per-sample timelines:
```bash
uv run benchmark-ai --output results.csv --samples-output samples.csv --interval 0.2
```
- Optional: add Hugging Face embeddings support:
```bash
uv sync --extra cpu --extra hf
```

### Windows (GPU)
- NVIDIA (CUDA 12.4):
```bash
uv sync --extra cu124
```
Note: AMD ROCm wheels are not available on Windows. Use CUDA on NVIDIA GPUs, or run ROCm on Linux.

#### AMD ROCm on Windows?
ROCm is not supported on Windows. Docker/WSL2 on a Windows host will not enable ROCm GPU passthrough. To test AMD/ROCm:
- Use a Linux host with a supported AMD GPU and ROCm drivers, or
- Dual-boot to Linux on the same machine, or
- Use a separate Linux machine/VM with direct AMD GPU access.

On Linux with AMD ROCm you can also run in a container (host must be Linux with ROCm):
```bash
# Host prerequisites: ROCm drivers installed; user in 'render' and 'video' groups
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  -v $PWD:/work -w /work \
  rocm/pytorch:rocm6.1_ubuntu20.04_py3.10_pytorch_2.4.1 \
  bash -lc "uv sync --extra rocm && uv run benchmark-ai --output results.csv --samples-output samples.csv"
```

### Linux (CPU only)
```bash
uv sync --extra cpu
uv run benchmark-ai --output results.csv --samples-output samples.csv --interval 0.2
```

### Linux (GPU)
- NVIDIA (CUDA 12.4):
```bash
uv sync --extra cu124
```
- AMD (ROCm 6.1):
```bash
uv sync --extra rocm
```

### Optional extras
- GPU metrics via NVML (NVIDIA):
```bash
uv sync --extra gpu_metrics
```
- Hugging Face embeddings:
```bash
uv sync --extra hf
```
- ONNX Runtime benchmarks:
```bash
uv sync --extra ort
```
- TensorRT placeholder (requires NVIDIA TensorRT Python package on supported systems):
```bash
uv sync --extra trt
```

## Running
```bash
uv run benchmark-ai --output results.csv --samples-output samples.csv --interval 0.2
```
This writes:
- results.csv: per-benchmark summary (duration, CPU/GPU averages, RSS max).
- samples.csv: per-sample timeline (CPU%, GPU util/mem, RSS) for plotting.

## Recommended comparisons
- Hardware
  - CPU vs NVIDIA CUDA vs AMD ROCm vs Apple MPS/NPU (where available)
  - Single-GPU vs multi-GPU (if applicable)
- Precision and numerical modes
  - FP32 vs mixed precision (AMP BF16/FP16) vs INT8 (quantized)
  - Inference provider: native PyTorch vs ONNX Runtime vs TensorRT (GPU)
- Workload shapes
  - Batch size sweep (e.g., 1, 8, 32, 128)
  - Sequence/image size sweep (e.g., seq 128→4k; image 224→1024)
  - Model size variants (e.g., ResNet18 vs ResNet50; small vs base transformers)
- Metrics to compare
  - Latency (p50/p95) and throughput (items/s)
  - CPU/GPU utilization over time, memory footprint (RSS, GPU mem)
  - Energy/power (add NVML board power, Intel RAPL, macOS powermetrics)
- Software environment
  - OS differences (Windows vs Linux)
  - Framework/tool versions (PyTorch, CUDA/ROCm, drivers)

Missing pieces you may add next
- Energy measurement: NVML power (NVIDIA), RAPL (Intel, Linux), powermetrics (macOS)
- Text workloads: tokenizer throughput; transformer/LLM decoding latency and tokens/s
- Training micro-benchmarks: forward+backward step time, optimizer step
- Exported formats: ONNX/TensorRT, and quantized INT8 baselines