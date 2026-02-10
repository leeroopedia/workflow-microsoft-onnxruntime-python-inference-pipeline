#!/usr/bin/env python3
"""
Benchmark ONNX model inference latency and throughput.

Runs repeated inference passes to measure average latency, throughput,
and optionally collects ONNX Runtime profiling data.

Usage:
    python scripts/benchmark.py --model model.onnx
    python scripts/benchmark.py --model model.onnx --iterations 100 --warmup 10
    python scripts/benchmark.py --model model.onnx --batch-size 32 --profile
    python scripts/benchmark.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.settings import PipelineConfig, ProviderConfig
from src.inference.metadata import inspect_model_metadata
from src.inference.predictor import prepare_inputs, run_inference
from src.inference.session import create_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, required=True, help="Path to the ONNX model file")
    parser.add_argument("--iterations", type=int, default=50, help="Number of inference iterations (default: 50)")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup iterations (default: 5)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--providers", nargs="+", default=None, help="Execution providers in priority order")
    parser.add_argument("--profile", action="store_true", help="Enable profiling and show summary")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = PipelineConfig(model_path=args.model)
    if args.providers:
        config.provider = ProviderConfig(providers=args.providers)
    if args.profile:
        config.session.enable_profiling = True

    session = create_session(config)
    metadata = inspect_model_metadata(session)
    feeds = prepare_inputs(metadata, batch_size=args.batch_size)

    # Warmup
    logger.info("Warming up with %d iterations...", args.warmup)
    for _ in range(args.warmup):
        run_inference(session, feeds)

    # Benchmark
    logger.info("Benchmarking with %d iterations (batch_size=%d)...", args.iterations, args.batch_size)
    latencies: list[float] = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        run_inference(session, feeds)
        latencies.append(time.perf_counter() - start)

    latencies_ms = [lat * 1000 for lat in latencies]
    arr = np.array(latencies_ms)

    print()
    print("=" * 50)
    print("Benchmark Results")
    print("=" * 50)
    print(f"  Model:          {args.model}")
    print(f"  Batch size:     {args.batch_size}")
    print(f"  Iterations:     {args.iterations}")
    print(f"  Providers:      {session.get_providers()}")
    print(f"  Mean latency:   {arr.mean():.2f} ms")
    print(f"  Median latency: {np.median(arr):.2f} ms")
    print(f"  Std deviation:  {arr.std():.2f} ms")
    print(f"  Min latency:    {arr.min():.2f} ms")
    print(f"  Max latency:    {arr.max():.2f} ms")
    print(f"  P95 latency:    {np.percentile(arr, 95):.2f} ms")
    print(f"  P99 latency:    {np.percentile(arr, 99):.2f} ms")
    print(f"  Throughput:     {1000.0 / arr.mean() * args.batch_size:.1f} samples/sec")
    print("=" * 50)

    if args.profile:
        from src.utils.profiling import end_profiling, load_profile, summarize_profile

        profile_path = end_profiling(session)
        if profile_path:
            events = load_profile(profile_path)
            print("\nProfiling Summary:")
            print(summarize_profile(events))


if __name__ == "__main__":
    main()
