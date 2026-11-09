#!/usr/bin/env python3


import argparse
import logging
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import zoom as scipy_zoom


def setup_logging(verbose: bool) -> logging.Logger:

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


def process_single_tiff(
    input_path: Path,
    output_path: Path,
    zoom_factor: float,
    order: int,
    logger: logging.Logger,
) -> dict:

    logger.debug(f"Reading {input_path}")
    img = tifffile.imread(input_path)

    if img.ndim != 3:
        raise ValueError(
            f"Expected 3D image (Z, Y, X), got shape {img.shape} for {input_path.name}"
        )

    logger.debug(f"Input shape: {img.shape}, dtype: {img.dtype}")


    zoomed = scipy_zoom(img.astype(np.float64), zoom_factor, order=order)


    zoomed = np.clip(zoomed, 0, 65535).astype(np.uint16)

    logger.debug(f"Output shape: {zoomed.shape}, dtype: {zoomed.dtype}")

    tifffile.imwrite(output_path, zoomed)
    logger.info(f"Processed: {input_path.name}")

    return {
        "filename": input_path.name,
        "input_shape": img.shape,
        "output_shape": zoomed.shape,
        "input_min": int(img.min()),
        "input_max": int(img.max()),
        "output_min": int(zoomed.min()),
        "output_max": int(zoomed.max()),
    }


def print_summary(stats_list: list, zoom_factor: float, order: int, logger: logging.Logger) -> None:

    if not stats_list:
        return

    logger.info("=" * 60)
    logger.info(f"Summary: Processed {len(stats_list)} files (zoom={zoom_factor}, order={order})")
    logger.info("=" * 60)


    first = stats_list[0]
    logger.info(f"Input shape:  {first['input_shape']}")
    logger.info(f"Output shape: {first['output_shape']}")


    all_input_mins = [s["input_min"] for s in stats_list]
    all_input_maxs = [s["input_max"] for s in stats_list]
    all_output_mins = [s["output_min"] for s in stats_list]
    all_output_maxs = [s["output_max"] for s in stats_list]

    logger.info(f"Input value range:  [{min(all_input_mins)}, {max(all_input_maxs)}]")
    logger.info(f"Output value range: [{min(all_output_mins)}, {max(all_output_maxs)}]")


def main():
    parser = argparse.ArgumentParser(
        description="Zoom tiff images."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Outputs/PaddedImages-MergeChannels-Average"),
        help="Input dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/PaddedImages-MergeChannels-Average-Zoomed"),
        help="Output dir.",
    )
    parser.add_argument(
        "--zoom-factor",
        type=float,
        default=2.0,
        help="Zoom factor.",
    )
    parser.add_argument(
        "--order",
        type=int,
        default=3,
        choices=[0, 1, 2, 3, 4, 5],
        help="Order.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()
    logger = setup_logging(args.verbose)


    if not args.input_dir.exists():
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return 1


    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Input directory:  {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Zoom factor: {args.zoom_factor}")
    logger.info(f"Interpolation order: {args.order}")


    tiff_files = sorted(args.input_dir.glob("*.tiff"))
    if not tiff_files:
        tiff_files = sorted(args.input_dir.glob("*.tif"))

    if not tiff_files:
        logger.error(f"No TIFF files found in {args.input_dir}")
        return 1

    logger.info(f"Found {len(tiff_files)} TIFF files")


    stats_list = []
    for i, input_path in enumerate(tiff_files, 1):
        print(f"\rProcessing {i}/{len(tiff_files)}: {input_path.name}", end="", flush=True)

        output_path = args.output_dir / input_path.name
        try:
            stats = process_single_tiff(input_path, output_path, args.zoom_factor, args.order, logger)
            stats_list.append(stats)
        except Exception as e:
            logger.error(f"Failed to process {input_path.name}: {e}")

    print()


    print_summary(stats_list, args.zoom_factor, args.order, logger)

    return 0


if __name__ == "__main__":
    exit(main())
