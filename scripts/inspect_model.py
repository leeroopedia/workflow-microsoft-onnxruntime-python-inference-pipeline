#!/usr/bin/env python3
"""
Inspect an ONNX model's metadata.

Prints detailed information about a model's inputs, outputs, execution
providers, and graph structure without running inference.

Usage:
    python scripts/inspect_model.py --model model.onnx
    python scripts/inspect_model.py --model model.onnx --verbose
    python scripts/inspect_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.settings import PipelineConfig
from src.inference.metadata import inspect_model_metadata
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
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = PipelineConfig(model_path=args.model)
    session = create_session(config)
    metadata = inspect_model_metadata(session)

    print("=" * 60)
    print(f"Model: {args.model}")
    print("=" * 60)
    print(metadata.summary())
    print()

    # Provider info
    print("Active Providers:")
    for provider in session.get_providers():
        print(f"  - {provider}")
    print()

    # Available providers on this system
    print("Available Providers on this system:")
    for provider in ort.get_available_providers():
        print(f"  - {provider}")
    print()

    # ONNX Runtime version
    print(f"ONNX Runtime version: {ort.__version__}")


if __name__ == "__main__":
    main()
