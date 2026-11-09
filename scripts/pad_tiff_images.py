#!/usr/bin/env python3


import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import tifffile


def setup_logging(verbose: bool = False) -> logging.Logger:

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


def count_cropped_nonzero_voxels(arr: np.ndarray, target_shape: tuple[int, ...]) -> int:


    keep_slices = []
    for dim in range(len(target_shape)):
        current_size = arr.shape[dim]
        target_size = target_shape[dim]

        if current_size > target_size:

            diff = current_size - target_size
            start = diff // 2
            end = start + target_size
            keep_slices.append(slice(start, end))
        else:

            keep_slices.append(slice(None))


    cropped_mask = np.ones(arr.shape, dtype=bool)


    cropped_mask[tuple(keep_slices)] = False


    return int(np.count_nonzero(arr[cropped_mask]))


def pad_or_crop_center(
    arr: np.ndarray, target_shape: tuple[int, ...]
) -> tuple[np.ndarray, dict]:

    if len(arr.shape) != len(target_shape):
        raise ValueError(
            f"Array ndim ({len(arr.shape)}) must match target ndim ({len(target_shape)})"
        )

    info = {
        "original_shape": arr.shape,
        "cropped_dims": [],
        "crop_amounts": {},
        "padded_dims": [],
        "pad_amounts": {},
    }

    result = arr

    for dim in range(len(target_shape)):
        current_size = result.shape[dim]
        target_size = target_shape[dim]

        if current_size > target_size:

            diff = current_size - target_size
            start = diff // 2
            end = start + target_size


            slices = [slice(None)] * len(result.shape)
            slices[dim] = slice(start, end)
            result = result[tuple(slices)]

            info["cropped_dims"].append(dim)
            info["crop_amounts"][dim] = diff

        elif current_size < target_size:

            diff = target_size - current_size
            pad_before = diff // 2
            pad_after = diff - pad_before


            pad_width = [(0, 0)] * len(result.shape)
            pad_width[dim] = (pad_before, pad_after)
            result = np.pad(result, pad_width, mode="constant", constant_values=0)

            info["padded_dims"].append(dim)
            info["pad_amounts"][dim] = diff

    return result, info


def process_single_tiff(
    input_path: Path,
    output_path: Path,
    target_shape: tuple[int, ...],
    logger: logging.Logger,
) -> dict:

    logger.debug(f"Processing: {input_path.name}")


    img = tifffile.imread(input_path)
    original_shape = img.shape
    logger.debug(f"  Original shape: {original_shape}")


    result, info = pad_or_crop_center(img, target_shape)
    logger.debug(f"  Result shape: {result.shape}")


    output_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output_path, result)


    dim_names = ["Z", "H", "W", "C"]
    was_cropped = bool(info["cropped_dims"])

    if was_cropped:
        cropped_dim_names = [dim_names[d] for d in info["cropped_dims"]]
        crop_amounts = [str(info["crop_amounts"][d]) for d in info["cropped_dims"]]
        nonzero_cropped = count_cropped_nonzero_voxels(img, target_shape)
        logger.debug(f"  Non-zero voxels cropped: {nonzero_cropped}")
    else:
        cropped_dim_names = []
        crop_amounts = []
        nonzero_cropped = 0

    return {
        "filename": input_path.name,
        "original_shape": str(original_shape),
        "target_shape": str(target_shape),
        "cropped_dims": ",".join(cropped_dim_names),
        "crop_amounts": ",".join(crop_amounts),
        "nonzero_cropped": nonzero_cropped,
        "was_cropped": was_cropped,
    }


def write_crop_log(log_path: Path, crop_records: list[dict], logger: logging.Logger):

    if not crop_records:
        logger.info("No files processed; log file not created.")
        return

    fieldnames = ["filename", "original_shape", "target_shape", "cropped_dims", "crop_amounts", "nonzero_cropped"]


    filtered_records = [{k: v for k, v in r.items() if k in fieldnames} for r in crop_records]

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_records)

    logger.info(f"Crop log written to: {log_path}")


def parse_shape(shape_str: str) -> tuple[int, ...]:

    return tuple(int(x.strip()) for x in shape_str.split(","))


def main():

    parser = argparse.ArgumentParser(
        description="Pad tiff images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Inputs/DiffusionInputsProcessing"),
        help="Input dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/PaddedImages"),
        help="Output dir.",
    )
    parser.add_argument(
        "--target-shape",
        type=str,
        default="64,128,256,3",
        help="Target shape.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Log file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()


    logger = setup_logging(args.verbose)
    target_shape = parse_shape(args.target_shape)
    log_file = args.log_file or (args.output_dir / "cropped_files_log.csv")

    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Target shape: {target_shape}")


    if not args.input_dir.exists():
        logger.error(f"Input directory does not exist: {args.input_dir}")
        sys.exit(1)


    tiff_files = sorted(args.input_dir.glob("*.tiff"))
    if not tiff_files:
        tiff_files = sorted(args.input_dir.glob("*.tif"))

    if not tiff_files:
        logger.error(f"No TIFF files found in {args.input_dir}")
        sys.exit(1)

    logger.info(f"Found {len(tiff_files)} TIFF files")


    args.output_dir.mkdir(parents=True, exist_ok=True)


    all_records = []
    padded_only_count = 0
    cropped_count = 0

    for i, tiff_path in enumerate(tiff_files, 1):
        print(f"\rProcessing {i}/{len(tiff_files)}: {tiff_path.name}", end="", flush=True)

        output_path = args.output_dir / tiff_path.name
        file_info = process_single_tiff(tiff_path, output_path, target_shape, logger)
        all_records.append(file_info)

        if file_info["was_cropped"]:
            cropped_count += 1
        else:
            padded_only_count += 1

    print()


    write_crop_log(log_file, all_records, logger)


    logger.info("=" * 50)
    logger.info("Summary:")
    logger.info(f"  Total files processed: {len(tiff_files)}")
    logger.info(f"  Padded only (no cropping): {padded_only_count}")
    logger.info(f"  Required cropping: {cropped_count}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
