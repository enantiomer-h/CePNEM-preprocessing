#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd


def parse_shape_tuple(shape_str: str) -> tuple[int, ...]:

    cleaned = shape_str.strip("()").replace(" ", "")
    return tuple(int(x) for x in cleaned.split(","))


def load_crop_log(crop_log_path: Path) -> dict[str, dict]:

    crop_df = pd.read_csv(crop_log_path)
    crop_info = {}

    for _, row in crop_df.iterrows():

        filename = row["filename"]
        sample_id = filename.replace(".tiff", "").replace(".tif", "")

        original_shape = parse_shape_tuple(row["original_shape"])
        target_shape = parse_shape_tuple(row["target_shape"])


        z_orig, h_orig, w_orig = original_shape[:3]
        z_tgt, h_tgt, w_tgt = target_shape[:3]


        def calc_adjustment(orig: int, tgt: int) -> int:
            if orig > tgt:

                return -((orig - tgt) // 2)
            else:

                return (tgt - orig) // 2

        z_adj = calc_adjustment(z_orig, z_tgt)
        h_adj = calc_adjustment(h_orig, h_tgt)
        w_adj = calc_adjustment(w_orig, w_tgt)

        crop_info[sample_id] = {
            "original_shape": original_shape,
            "target_shape": target_shape,
            "adjustments": {
                "z_adj": z_adj,
                "h_adj": h_adj,
                "w_adj": w_adj,
            },
        }

    return crop_info


def load_instance_summary(summary_path: Path) -> dict[str, dict]:

    summary_df = pd.read_csv(summary_path)
    instance_info = {}

    for _, row in summary_df.iterrows():

        filename = row["filename"]
        sample_id = filename.replace(".tiff", "").replace(".tif", "")


        fully_outside_str = row.get("fully_outside_names", "")
        partially_cropped_str = row.get("partially_cropped_names", "")

        fully_outside = set()
        if pd.notna(fully_outside_str) and fully_outside_str:
            fully_outside = set(
                name.strip() for name in str(fully_outside_str).split(";") if name.strip()
            )

        partially_cropped = set()
        if pd.notna(partially_cropped_str) and partially_cropped_str:
            partially_cropped = set(
                name.strip() for name in str(partially_cropped_str).split(";") if name.strip()
            )

        instance_info[sample_id] = {
            "fully_outside": fully_outside,
            "partially_cropped": partially_cropped,
        }

    return instance_info


def adjust_mask_coordinates(
    coords: list[list[int]],
    adjustments: dict[str, int],
    target_shape: tuple[int, ...],
) -> list[list[int]]:

    z_max, h_max, w_max = target_shape[:3]
    z_adj = adjustments["z_adj"]
    h_adj = adjustments["h_adj"]
    w_adj = adjustments["w_adj"]

    adjusted_coords = []
    for coord in coords:
        z, y, x = coord


        z_new = z + z_adj
        y_new = y + h_adj
        x_new = x + w_adj


        if 0 <= z_new < z_max and 0 <= y_new < h_max and 0 <= x_new < w_max:
            adjusted_coords.append([z_new, y_new, x_new])

    return adjusted_coords


def process_sample_json(
    input_path: Path,
    output_path: Path,
    crop_info: Optional[dict],
    excluded_neurons: set[str],
    verbose: bool = False,
) -> dict:


    with open(input_path, "r") as f:
        mask_data = json.load(f)

    stats = {
        "input_neurons": len(mask_data),
        "excluded_neurons": 0,
        "voxels_filtered": 0,
        "output_neurons": 0,
        "needs_adjustment": crop_info is not None,
    }

    output_data = []

    for neuron in mask_data:
        name = neuron["name"]
        coords = neuron["mask_coordinates"]


        if name in excluded_neurons:
            stats["excluded_neurons"] += 1
            if verbose:
                print(f"    Excluded: {name}")
            continue


        if crop_info is not None:
            original_count = len(coords)
            adjusted_coords = adjust_mask_coordinates(
                coords,
                crop_info["adjustments"],
                crop_info["target_shape"],
            )
            filtered_count = original_count - len(adjusted_coords)
            stats["voxels_filtered"] += filtered_count


            if not adjusted_coords:
                if verbose:
                    print(f"    No voxels remaining: {name}")
                continue

            output_data.append({
                "name": name,
                "mask_coordinates": adjusted_coords,
            })
        else:

            output_data.append({
                "name": name,
                "mask_coordinates": coords,
            })

    stats["output_neurons"] = len(output_data)


    output_path.parent.mkdir(parents=True, exist_ok=True)


    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    return stats


def main():

    parser = argparse.ArgumentParser(
        description="Adjust masks for cropping.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Outputs/debug_masks/"),
        help="Input dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/debug_masks_cropped/"),
        help="Output dir.",
    )
    parser.add_argument(
        "--crop-log",
        type=Path,
        default=Path("Outputs/PaddedImages/cropped_files_log.csv"),
        help="Crop log.",
    )
    parser.add_argument(
        "--instance-summary",
        type=Path,
        default=Path("Outputs/crop_instance_analysis/crop_instance_summary.csv"),
        help="Instance summary.",
    )
    parser.add_argument(
        "--keep-partial",
        action="store_true",
        help="Keep partial.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()


    if not args.input_dir.exists():
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    if not args.crop_log.exists():
        print(f"Error: Crop log does not exist: {args.crop_log}")
        sys.exit(1)

    if not args.instance_summary.exists():
        print(f"Error: Instance summary does not exist: {args.instance_summary}")
        sys.exit(1)


    print(f"Loading crop log: {args.crop_log}")
    crop_info = load_crop_log(args.crop_log)
    print(f"  Found {len(crop_info)} samples with crop information")


    print(f"Loading instance summary: {args.instance_summary}")
    instance_info = load_instance_summary(args.instance_summary)
    print(f"  Found {len(instance_info)} samples with instance information")


    input_files = sorted(args.input_dir.glob("*_mask_coords.json"))
    print(f"\nFound {len(input_files)} mask JSON files in {args.input_dir}")


    all_stats = {}
    adjusted_count = 0
    copied_count = 0

    print("\nProcessing files...")
    for input_path in input_files:

        sample_id = input_path.stem.replace("_mask_coords", "")
        output_path = args.output_dir / input_path.name


        sample_crop_info = crop_info.get(sample_id)


        excluded_neurons = set()
        if sample_id in instance_info:
            inst = instance_info[sample_id]
            excluded_neurons = inst["fully_outside"].copy()
            if not args.keep_partial:
                excluded_neurons |= inst["partially_cropped"]


        stats = process_sample_json(
            input_path,
            output_path,
            sample_crop_info,
            excluded_neurons,
            verbose=args.verbose,
        )

        all_stats[sample_id] = stats

        if sample_crop_info is not None:
            adjusted_count += 1
            if args.verbose:
                print(
                    f"  {sample_id}: adjusted ({stats['input_neurons']} -> {stats['output_neurons']} neurons, "
                    f"{stats['excluded_neurons']} excluded, {stats['voxels_filtered']} voxels filtered)"
                )
        else:
            copied_count += 1
            if args.verbose:
                print(f"  {sample_id}: copied unchanged ({stats['input_neurons']} neurons)")


    print("\n" + "=" * 70)
    print("Summary Report")
    print("=" * 70)
    print(f"\nFiles processed: {len(all_stats)}")
    print(f"  Adjusted (in crop log): {adjusted_count}")
    print(f"  Copied unchanged: {copied_count}")


    print(f"\n{'Sample':<35} {'Input':<7} {'Excluded':<10} {'Filtered':<10} {'Output':<7}")
    print("-" * 70)

    total_input = 0
    total_excluded = 0
    total_filtered = 0
    total_output = 0

    for sample_id, stats in sorted(all_stats.items()):
        if stats["needs_adjustment"]:
            print(
                f"{sample_id:<35} {stats['input_neurons']:<7} "
                f"{stats['excluded_neurons']:<10} {stats['voxels_filtered']:<10} {stats['output_neurons']:<7}"
            )
            total_input += stats["input_neurons"]
            total_excluded += stats["excluded_neurons"]
            total_filtered += stats["voxels_filtered"]
            total_output += stats["output_neurons"]

    if adjusted_count > 0:
        print("-" * 70)
        print(
            f"{'TOTAL (adjusted only)':<35} {total_input:<7} "
            f"{total_excluded:<10} {total_filtered:<10} {total_output:<7}"
        )


    print("\n" + "-" * 70)
    print("Adjustment Details (positive=padding, negative=cropping):")
    print("-" * 70)
    print(f"{'Sample':<35} {'Z adj':<10} {'H adj':<10} {'W adj':<10}")
    print("-" * 70)
    for sample_id in sorted(crop_info.keys()):
        info = crop_info[sample_id]
        adj = info["adjustments"]
        print(
            f"{sample_id:<35} {adj['z_adj']:<10} {adj['h_adj']:<10} {adj['w_adj']:<10}"
        )


    print("\n" + "-" * 70)
    print("Excluded Neurons (from instance analysis):")
    print("-" * 70)
    for sample_id in sorted(instance_info.keys()):
        if sample_id in crop_info:
            inst = instance_info[sample_id]
            excluded = inst["fully_outside"].copy()
            if not args.keep_partial:
                excluded |= inst["partially_cropped"]
            if excluded:
                neurons_str = ", ".join(sorted(excluded))
                print(f"  {sample_id}: {neurons_str}")

    print(f"\nOutput saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
