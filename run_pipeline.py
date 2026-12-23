"""End-to-end orchestrator for the DRAM MIM Ultra High-k Material Discovery System.

Usage:
    python run_pipeline.py [--stage all|data|train|screen|mlff|viz] [--n-mlff 16]
"""

from __future__ import annotations

import argparse

from src.data_pipeline import run_data_pipeline
from src.mlff_validation import run_mlff_validation
from src.screening import run_screening
from src.train_models import run_training
from src.visualize import build_summary_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="DRAM MIM Ultra High-k Material Discovery Pipeline")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "data", "train", "screen", "mlff", "viz"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--n-mlff", type=int, default=16, help="Number of candidates to validate with CHGNet MLFF (plus 4 anchors).")
    args = parser.parse_args()

    if args.stage in ("all", "data"):
        run_data_pipeline()
    if args.stage in ("all", "train"):
        run_training()
    if args.stage in ("all", "screen"):
        run_screening()
    if args.stage in ("all", "mlff"):
        run_mlff_validation(n_candidates=args.n_mlff)
    if args.stage in ("all", "viz"):
        build_summary_bundle()


if __name__ == "__main__":
    main()
