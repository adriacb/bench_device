import argparse
from benchmark_ai.runner import BenchmarkRunner


def main() -> None:
    parser = argparse.ArgumentParser(prog="benchmark-ai")
    parser.add_argument("--output", "-o", default="benchmarks.csv", help="Path to write CSV results")
    parser.add_argument("--samples-output", default=None, help="Optional path to append per-sample metrics CSV")
    parser.add_argument("--interval", type=float, default=0.2, help="Sampling interval in seconds")
    args = parser.parse_args()

    # Import benchmarks to ensure registration side-effects run
    import benchmark_ai.benchmarks.matmul  # noqa: F401
    import benchmark_ai.benchmarks.ml  # noqa: F401
    import benchmark_ai.benchmarks.vision  # noqa: F401
    import benchmark_ai.benchmarks.hf  # noqa: F401
    import benchmark_ai.benchmarks.runtime_ort  # noqa: F401
    import benchmark_ai.benchmarks.runtime_trt  # noqa: F401

    runner = BenchmarkRunner(sample_interval_s=args.interval)
    runner.run_all(output_csv=args.output, samples_csv=args.samples_output)
