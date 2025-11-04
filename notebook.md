## Benchmark Analysis Notebook (copy cells into a `.ipynb` if desired)

### 0) Setup
```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 100)
sns.set_theme(style="whitegrid")

RESULTS_CSV = "results.csv"         # summary per benchmark run
SAMPLES_CSV = "samples.csv"         # per-sample timeline (optional)

results = pd.read_csv(RESULTS_CSV)
try:
    samples = pd.read_csv(SAMPLES_CSV)
except FileNotFoundError:
    samples = None

results
```

### 1) Basic summaries
```python
# Sort by duration and show key columns
cols = [
    "name", "duration_s", "cpu_percent_avg", "cpu_percent_max",
    "gpu_util_percent_avg", "gpu_util_percent_max", "mem_rss_mb_max",
    "gpu_power_w_avg", "gpu_power_w_max", "rapl_power_w_avg", "rapl_power_w_max",
    "os", "python", "torch", "device_backend", "device_name"
]
display(results[cols].sort_values("duration_s"))
```

### 2) Duration by benchmark and backend
```python
plt.figure(figsize=(9, 4))
ax = sns.barplot(
    data=results,
    x="name", y="duration_s", hue="device_backend",
    estimator=np.mean, errorbar=("ci", 95)
)
ax.set_title("Duration by benchmark and backend (lower is better)")
ax.set_xlabel("Benchmark")
ax.set_ylabel("Duration (s)")
plt.tight_layout()
plt.show()
```

### 3) CPU and GPU utilization comparisons
```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

cpu_df = results.dropna(subset=["cpu_percent_avg"]) if "cpu_percent_avg" in results else results.head(0)
gpu_df = results.dropna(subset=["gpu_util_percent_avg"]) if "gpu_util_percent_avg" in results else results.head(0)

if len(cpu_df):
    sns.barplot(
        data=cpu_df,
        x="name", y="cpu_percent_avg", hue="device_backend",
        estimator=np.mean, errorbar=("ci", 95), ax=axes[0]
    )
    axes[0].set_title("CPU avg% by benchmark/backend")
    axes[0].set_xlabel("Benchmark"); axes[0].set_ylabel("CPU %")
else:
    axes[0].text(0.5, 0.5, "No CPU data", ha="center"); axes[0].axis("off")

if len(gpu_df):
    sns.barplot(
        data=gpu_df,
        x="name", y="gpu_util_percent_avg", hue="device_backend",
        estimator=np.mean, errorbar=("ci", 95), ax=axes[1]
    )
    axes[1].set_title("GPU avg% by benchmark/backend (NVML)")
    axes[1].set_xlabel("Benchmark"); axes[1].set_ylabel("GPU %")
else:
    axes[1].text(0.5, 0.5, "No GPU data", ha="center"); axes[1].axis("off")

plt.tight_layout(); plt.show()
```

### 4) Performance per watt (where power data exists)
```python
df = results.copy()
df["perf_per_watt_gpu"] = np.where(
    df["gpu_power_w_avg"].notna() & (df["gpu_power_w_avg"] > 0),
    1.0 / df["duration_s"] / df["gpu_power_w_avg"],
    np.nan,
)
df["perf_per_watt_cpu"] = np.where(
    df["rapl_power_w_avg"].notna() & (df["rapl_power_w_avg"] > 0),
    1.0 / df["duration_s"] / df["rapl_power_w_avg"],
    np.nan,
)

plt.figure(figsize=(9, 4))
ax = sns.barplot(
    data=df, x="name", y="perf_per_watt_gpu", hue="device_backend",
)
ax.set_title("Performance per watt (GPU) — 1/duration/power")
ax.set_ylabel("Perf/W (1/s/W)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(9, 4))
ax = sns.barplot(
    data=df, x="name", y="perf_per_watt_cpu", hue="device_backend",
)
ax.set_title("Performance per watt (CPU) — 1/duration/power")
ax.set_ylabel("Perf/W (1/s/W)")
plt.tight_layout(); plt.show()
```

### 5) OS/device metadata comparisons
```python
plt.figure(figsize=(9, 4))
ax = sns.barplot(
    data=results,
    x="os", y="duration_s", hue="device_backend",
    estimator=np.median
)
ax.set_title("Median duration by OS and backend")
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
plt.tight_layout(); plt.show()
```

### 5b) Robust OS x Benchmark matrix (duration)
```python
# Build an OS x Benchmark pivot with median duration
os_name = results.get("os", pd.Series(["unknown"]*len(results)))
df = results.assign(os=os_name)
pvt = df.pivot_table(index="os", columns="name", values="duration_s", aggfunc="median")

plt.figure(figsize=(min(12, 2 + 1.2*len(pvt.columns)), 0.8*len(pvt.index) + 2))
sns.heatmap(pvt, annot=True, fmt=".3f", cmap="viridis")
plt.title("Median duration (s) by OS and Benchmark")
plt.ylabel("OS"); plt.xlabel("Benchmark")
plt.tight_layout(); plt.show()
```

### 5c) OS-grouped bars per benchmark (robust)
```python
# Grouped bars: for each benchmark, compare OS (median); hue by backend
benchmarks = sorted(results["name"].unique())
fig, axes = plt.subplots(len(benchmarks), 1, figsize=(10, max(3, 2.6*len(benchmarks))), sharex=True)
if len(benchmarks) == 1:
    axes = [axes]
for ax, b in zip(axes, benchmarks):
    sub = results[results["name"] == b]
    if len(sub) == 0:
        ax.axis("off"); continue
    sns.barplot(
        data=sub,
        x="os", y="duration_s", hue="device_backend",
        estimator=np.median, errorbar=("pi", 50), ax=ax
    )
    ax.set_title(f"{b}: duration by OS (median), hue=backend")
    ax.set_xlabel(""); ax.set_ylabel("Duration (s)")
    ax.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()
```

### 6) Timeline: CPU/GPU utilization and power (select one benchmark)
```python
if samples is not None:
    pick = results["name"].iloc[0]
    seg = samples[samples["name"] == pick].copy().sort_values("t")
    t0 = seg["t"].min(); seg["rel_t"] = seg["t"] - t0

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    sns.lineplot(data=seg, x="rel_t", y="cpu_percent", ax=axes[0])
    axes[0].set_ylabel("CPU %")
    sns.lineplot(data=seg, x="rel_t", y="gpu_util_percent", ax=axes[1])
    axes[1].set_ylabel("GPU %")
    sns.lineplot(data=seg, x="rel_t", y="gpu_power_w", ax=axes[2], label="GPU W")
    if "rapl_power_w" in seg:
        sns.lineplot(data=seg, x="rel_t", y="rapl_power_w", ax=axes[2], label="CPU W (RAPL)")
    axes[2].set_ylabel("Power (W)")
    axes[2].set_xlabel("Time (s)")
    fig.suptitle(f"Timeline metrics — {pick}")
    plt.tight_layout(); plt.show()
else:
    print("samples.csv not found — run CLI with --samples-output to enable timelines")
```

### 7) Memory footprint over time
```python
if samples is not None:
    pick = results["name"].iloc[0]
    seg = samples[samples["name"] == pick].copy().sort_values("t")
    t0 = seg["t"].min(); seg["rel_t"] = seg["t"] - t0

    plt.figure(figsize=(9, 4))
    sns.lineplot(data=seg, x="rel_t", y="mem_rss_mb")
    plt.title(f"Process RSS over time — {pick}")
    plt.xlabel("Time (s)"); plt.ylabel("RSS (MB)")
    plt.tight_layout(); plt.show()
```

### 8) Runtime comparison: PyTorch vs ONNX Runtime (and TensorRT placeholder)
```python
subset = results[results["name"].isin(["mlp_inference", "ort_mlp", "tensorrt_placeholder"])].copy()
plt.figure(figsize=(9, 4))
ax = sns.barplot(data=subset, x="name", y="duration_s", hue="device_backend")
ax.set_title("Runtime comparison (lower is better)")
ax.set_xlabel("Benchmark"); ax.set_ylabel("Duration (s)")
plt.tight_layout(); plt.show()
```

### 9) Robustness helpers: align schemas across runs
```python
# If you aggregate results from multiple OS runs, columns may differ.
# This cell ensures required columns exist and are typed correctly.
req_cols = [
    "name","duration_s","cpu_percent_avg","cpu_percent_max",
    "gpu_util_percent_avg","gpu_util_percent_max","mem_rss_mb_max",
    "gpu_power_w_avg","gpu_power_w_max","rapl_power_w_avg","rapl_power_w_max",
    "os","python","torch","device_backend","device_name"
]
for c in req_cols:
    if c not in results:
        results[c] = np.nan if c not in ["name","os","python","torch","device_backend","device_name"] else "unknown"
```


