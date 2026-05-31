"""Command-line interface for engine order analysis."""

import argparse
import sys


def main():
    """Entry point for the ``engine-order-analysis`` command."""
    parser = argparse.ArgumentParser(
        prog="engine-order-analysis",
        description=(
            "Extract engine order magnitudes and deviations from audio "
            "recordings via pitch-adaptive spectral analysis."
        ),
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to a WAV file or folder of WAV files.",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help=(
            "Output path for the JSON results file. "
            "Defaults to <input_basename>_engine_orders.json next to the input."
        ),
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate for loading audio (default: 16000).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=65536,
        help="Frame size in samples (default: 65536 = 4.096 s at 16 kHz).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate heatmap plots alongside the JSON output.",
    )

    args = parser.parse_args()

    from .pipeline import run_analysis
    run_analysis(
        input_path=args.input,
        output_path=args.output,
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        plot=args.plot,
    )
