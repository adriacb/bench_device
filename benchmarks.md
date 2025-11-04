## Benchmarks Overview

This project provides a suite of micro- and model-level benchmarks to compare hardware, runtimes, and configurations across operating systems.

### What we compare (high-level)
- **Hardware backends**: **CPU** vs **CUDA (NVIDIA)** vs **ROCm (AMD, Linux)** vs **MPS (Apple)**
- **Runtimes**: **Native PyTorch** vs **ONNX Runtime** vs **TensorRT** (where available)
- **Workload shapes**: **batch size**, **sequence/image size**, and **model size** variants
- **Metrics**: **latency/throughput**, **CPU/GPU utilization**, **memory footprint**, and **power/energy**
- **Software environment**: **OS**, **Python**, **Torch/CUDA/ROCm versions**, **device model**

All benchmarks support CPU-only; GPU/NPU paths are used when available and configured (see README).

---

## Included Benchmarks

### 1) Matrix Multiply (MatMul)
Module: `benchmark_ai/benchmarks/matmul.py`

- Operation: repeated `torch.matmul` on random tensors
- Purpose: compute-bound microbenchmark, sensitive to BLAS/GPU matmul performance
- Parameters: `size`, `dtype`, `device`, `warmup_iters`, `num_iters`
- Compares: **CPU vs GPU backends**, **dtype**, **hardware throughput**

### 2) CNN Inference (SimpleCNN)
Module: `benchmark_ai/benchmarks/ml.py`

- Operation: small CNN forward pass on random images
- Purpose: convolution-heavy inference
- Parameters: `batch_size`, `image_size`, `device`, `warmup_iters`, `num_iters`
- Compares: **backend differences** for conv workloads, **batch size scaling**

### 3) MLP Inference (SimpleMLP)
Module: `benchmark_ai/benchmarks/ml.py`

- Operation: multi-layer perceptron forward pass
- Purpose: GEMM-heavy inference (dense layers)
- Parameters: `input_dim`, `batch_size`, `device`, `warmup_iters`, `num_iters`
- Compares: **CPU vs GPU dense performance**, **batch size scaling**

### 4) Vision ResNet50 Inference (torchvision)
Module: `benchmark_ai/benchmarks/vision.py`

- Operation: `torchvision.models.resnet50` forward pass (weights=None, random input)
- Purpose: standard CNN baseline shape and kernel mix
- Parameters: `batch_size`, `image_size`, `device`, `warmup_iters`, `num_iters`
- Compares: **realistic model graph** on **CPU vs GPU** backends

### 5) HF Embeddings (Sentence-Transformers)
Module: `benchmark_ai/benchmarks/hf.py` (optional; requires `--extra hf`)

- Operation: encode synthetic text with `sentence-transformers/all-MiniLM-L6-v2`
- Purpose: end-to-end pipeline latency in a common embedding task
- Parameters: `batch_size`, `seq_len`, `device`, `warmup_iters`, `num_iters`
- Compares: **framework-level embedding throughput** across **backends**

### 6) ONNX Runtime MLP
Module: `benchmark_ai/benchmarks/runtime_ort.py` (optional; requires `--extra ort`)

- Operation: export simple MLP to ONNX and run with ONNX Runtime (CPU or CUDA provider)
- Purpose: runtime comparison versus native PyTorch
- Parameters: `batch_size`, `input_dim`, `warmup_iters`, `num_iters`
- Compares: **PyTorch vs ONNX Runtime** for dense workloads

### 7) TensorRT Placeholder
Module: `benchmark_ai/benchmarks/runtime_trt.py` (optional; requires `--extra trt` and system support)

- Operation: environment sanity check, placeholder for future TRT engines
- Purpose: prepare environment; add real TRT model benchmarks later
- Compares: N/A (placeholder)

---

## Metrics Captured

Per-benchmark summary (`results.csv`):
- **duration_s** (total measured time)
- **cpu_percent_avg / cpu_percent_max** (system-wide)
- **gpu_util_percent_avg / gpu_util_percent_max** (NVIDIA via NVML, if available)
- **mem_rss_mb_max** (process resident set size)
- **gpu_power_w_avg / gpu_power_w_max** (NVIDIA NVML power if available)
- **rapl_power_w_avg / rapl_power_w_max** (Linux Intel RAPL if available)
- **os, python, torch, device_backend, device_name** (system metadata)

Per-sample timelines (`samples.csv`):
- **t**, **cpu_percent**, **gpu_util_percent**, **mem_rss_mb**
- **gpu_mem_used_mb**, **gpu_power_w**, **rapl_power_w**

---

## Key Comparisons to Run

- **Backend**: CPU vs CUDA vs ROCm vs MPS on the same benchmark
- **Runtime**: **PyTorch** vs **ONNX Runtime** (and later **TensorRT**)
- **Batch/shape**: vary **batch size** and **image/sequence size**
- **Precision**: FP32 vs mixed precision (AMP BF16/FP16) [future addition]
- **Energy**: compare **avg/max power** and **performance-per-watt**

These comparisons highlight: **raw speed**, **scaling behavior**, **utilization/memory patterns**, and **energy efficiency** across systems and software stacks.

