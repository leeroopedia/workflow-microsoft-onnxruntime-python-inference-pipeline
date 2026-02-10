#!/usr/bin/env python3
"""
Run ONNX model inference.

End-to-end script that loads an ONNX model, inspects its metadata,
prepares input data, runs inference, and displays results.

Usage:
    python scripts/run_inference.py --model model.onnx
    python scripts/run_inference.py --model model.onnx --config config/default.yaml
    python scripts/run_inference.py --model model.onnx --providers CUDAExecutionProvider CPUExecutionProvider
    python scripts/run_inference.py --model model.onnx --input data.npy
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.settings import PipelineConfig, ProviderConfig, SessionConfig, load_config
from src.inference.metadata import inspect_model_metadata
from src.inference.predictor import prepare_inputs, process_results, run_inference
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
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the ONNX model file",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file (optional)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a .npy file containing input data (optional; generates random data if omitted)",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=None,
        help="Execution providers in priority order (e.g., CUDAExecutionProvider CPUExecutionProvider)",
    )
    parser.add_argument(
        "--task",
        choices=["raw", "classification", "regression"],
        default="raw",
        help="Post-processing task type (default: raw)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for random input generation (default: 1)",
    )
    parser.add_argument(
        "--optimization-level",
        choices=["ORT_DISABLE_ALL", "ORT_ENABLE_BASIC", "ORT_ENABLE_EXTENDED", "ORT_ENABLE_ALL"],
        default=None,
        help="Graph optimization level (overrides config file)",
    )
    parser.add_argument(
        "--enable-profiling",
        action="store_true",
        help="Enable ONNX Runtime profiling",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save output as .npy file (optional)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Starting ONNX Runtime Python Inference Pipeline")

    # --- Step 0: Build configuration ---
    if args.config:
        config = load_config(args.config)
    else:
        config = PipelineConfig()

    config.model_path = args.model

    if args.providers:
        config.provider = ProviderConfig(providers=args.providers)

    if args.optimization_level:
        config.session.graph_optimization_level = args.optimization_level

    if args.enable_profiling:
        config.session.enable_profiling = True

    # --- Step 1 & 2: Configure session options and create session ---
    logger.info("Step 1-2: Creating inference session...")
    session = create_session(config)

    # --- Step 3: Inspect model metadata ---
    logger.info("Step 3: Inspecting model metadata...")
    metadata = inspect_model_metadata(session)
    print("\n" + metadata.summary() + "\n")

    # --- Step 4: Prepare input data ---
    logger.info("Step 4: Preparing input data...")
    if args.input:
        input_path = Path(args.input)
        if input_path.suffix == ".npy":
            data = np.load(str(input_path), allow_pickle=False)
        elif input_path.suffix == ".npz":
            npz = np.load(str(input_path), allow_pickle=False)
            data = dict(npz)
        else:
            raise ValueError(f"Unsupported input format: {input_path.suffix}. Use .npy or .npz")
        feeds = prepare_inputs(metadata, data=data)
    else:
        feeds = prepare_inputs(metadata, batch_size=args.batch_size)

    for name, arr in feeds.items():
        logger.info("  Input '%s': shape=%s dtype=%s", name, arr.shape, arr.dtype)

    # --- Step 5: Execute inference ---
    logger.info("Step 5: Executing inference...")
    results = run_inference(session, feeds, output_names=config.output_names)

    # --- Step 6: Process results ---
    logger.info("Step 6: Processing results...")
    processed = process_results(results, task=args.task)

    print("\nResults:")
    for key, value in processed.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: shape={value.shape} dtype={value.dtype}")
            if value.size <= 20:
                print(f"    values={value}")
            else:
                print(f"    first 5 values={value.flat[:5]}")
        else:
            print(f"  {key}: {value}")

    # Save output if requested
    if args.output:
        output_path = Path(args.output)
        if len(results) == 1:
            np.save(str(output_path), results[0])
        else:
            np.savez(str(output_path), **{f"output_{i}": r for i, r in enumerate(results)})
        logger.info("Output saved to: %s", output_path)

    # Handle profiling
    if args.enable_profiling:
        from src.utils.profiling import end_profiling, load_profile, summarize_profile

        profile_path = end_profiling(session)
        if profile_path:
            events = load_profile(profile_path)
            print("\nProfiling Summary:")
            print(summarize_profile(events))

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
