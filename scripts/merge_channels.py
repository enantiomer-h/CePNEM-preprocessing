#!/usr/bin/env python


import argparse
import logging
from pathlib import Path

import numpy as np
import tifffile


def setup_logging(verbose: bool) -> logging.Logger:

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


def merge_average(arr: np.ndarray) -> np.ndarray:

    return arr.astype(np.float64).mean(axis=-1).astype(np.uint16)


def merge_sum(arr: np.ndarray) -> np.ndarray:

    summed = arr.astype(np.uint32).sum(axis=-1)
    return np.clip(summed, 0, 65535).astype(np.uint16)


def merge_max(arr: np.ndarray) -> np.ndarray:

    return arr.max(axis=-1)


def merge_weighted(arr: np.ndarray) -> np.ndarray:

    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    weighted = np.tensordot(arr.astype(np.float64), weights, axes=([-1], [0]))
    return np.clip(weighted, 0, 65535).astype(np.uint16)


def process_single_tiff(
    input_path: Path,
    output_path: Path,
    merge_func,
    logger: logging.Logger,
) -> dict:

    logger.debug(f"Reading {input_path}")
    img = tifffile.imread(input_path)

    if img.ndim != 4 or img.shape[-1] != 3:
        raise ValueError(
            f"Expected shape (Z, Y, X, 3), got {img.shape} for {input_path.name}"
        )

    logger.debug(f"Input shape: {img.shape}, dtype: {img.dtype}")

    merged = merge_func(img)

    logger.debug(f"Output shape: {merged.shape}, dtype: {merged.dtype}")

    tifffile.imwrite(output_path, merged)
    logger.info(f"Processed: {input_path.name}")

    return {
        "filename": input_path.name,
        "input_shape": img.shape,
        "output_shape": merged.shape,
        "input_min": int(img.min()),
        "input_max": int(img.max()),
        "output_min": int(merged.min()),
        "output_max": int(merged.max()),
    }


def print_summary(stats_list: list, strategy: str, logger: logging.Logger) -> None:

    if not stats_list:
        return

    logger.info("=" * 60)
    logger.info(f"Summary: Processed {len(stats_list)} files with '{strategy}' strategy")
    logger.info("=" * 60)


    all_input_mins = [s["input_min"] for s in stats_list]
    all_input_maxs = [s["input_max"] for s in stats_list]
    all_output_mins = [s["output_min"] for s in stats_list]
    all_output_maxs = [s["output_max"] for s in stats_list]

    logger.info(f"Input value range:  [{min(all_input_mins)}, {max(all_input_maxs)}]")
    logger.info(f"Output value range: [{min(all_output_mins)}, {max(all_output_maxs)}]")

    if strategy == "sum":
        clipped_count = sum(1 for s in stats_list if s["output_max"] == 65535)
        if clipped_count > 0:
            logger.info(f"Files clipped at 65535: {clipped_count}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge channels."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Outputs/PaddedImages"),
        help="Input dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/PaddedImages-MergeChannels"),
        help="Output dir.",
    )
    parser.add_argument(
        "--strategy",
        choices=["average", "sum", "max", "weighted"],
        default="average",
        help="Strategy.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()
    logger = setup_logging(args.verbose)


    strategy_funcs = {
        "average": merge_average,
        "sum": merge_sum,
        "max": merge_max,
        "weighted": merge_weighted,
    }
    merge_func = strategy_funcs[args.strategy]


    if not args.input_dir.exists():
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return 1


    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Input directory:  {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Strategy: {args.strategy}")


    tiff_files = sorted(args.input_dir.glob("*.tiff"))
    if not tiff_files:
        tiff_files = sorted(args.input_dir.glob("*.tif"))

    if not tiff_files:
        logger.error(f"No TIFF files found in {args.input_dir}")
        return 1

    logger.info(f"Found {len(tiff_files)} TIFF files")


    stats_list = []
    for input_path in tiff_files:
        output_path = args.output_dir / input_path.name
        try:
            stats = process_single_tiff(input_path, output_path, merge_func, logger)
            stats_list.append(stats)
        except Exception as e:
            logger.error(f"Failed to process {input_path.name}: {e}")


    print_summary(stats_list, args.strategy, logger)

    return 0


if __name__ == "__main__":
    exit(main())
