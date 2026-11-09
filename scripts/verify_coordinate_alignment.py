#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tifffile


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

        crop_info[sample_id] = {
            "original_shape": original_shape,
            "target_shape": target_shape,
            "adjustments": {
                "z": calc_adjustment(z_orig, z_tgt),
                "h": calc_adjustment(h_orig, h_tgt),
                "w": calc_adjustment(w_orig, w_tgt),
            },
        }

    return crop_info


def verify_alignment(
    sample_id: str,
    original_tiff_dir: Path,
    padded_tiff_dir: Path,
    original_mask_dir: Path,
    adjusted_mask_dir: Path,
    crop_log_path: Path,
    num_neurons: int = 5,
    num_voxels: int = 3,
) -> dict:

    results = {
        "sample_id": sample_id,
        "errors": [],
        "warnings": [],
        "matches": 0,
        "mismatches": 0,
        "out_of_bounds": 0,
        "neurons_checked": 0,
        "voxels_checked": 0,
    }


    tiff_ext = ".tiff"
    original_tiff_path = original_tiff_dir / f"{sample_id}{tiff_ext}"
    padded_tiff_path = padded_tiff_dir / f"{sample_id}{tiff_ext}"
    original_mask_path = original_mask_dir / f"{sample_id}_mask_coords.json"
    adjusted_mask_path = adjusted_mask_dir / f"{sample_id}_mask_coords.json"


    for path, desc in [
        (original_tiff_path, "Original TIFF"),
        (padded_tiff_path, "Padded TIFF"),
        (original_mask_path, "Original masks"),
        (adjusted_mask_path, "Adjusted masks"),
        (crop_log_path, "Crop log"),
    ]:
        if not path.exists():
            results["errors"].append(f"{desc} not found: {path}")
            return results


    crop_info = load_crop_log(crop_log_path)
    if sample_id not in crop_info:
        results["warnings"].append(f"Sample {sample_id} not in crop log (no adjustment needed?)")
        sample_crop = None
    else:
        sample_crop = crop_info[sample_id]


    print(f"\nLoading images for {sample_id}...")
    orig_img = tifffile.imread(original_tiff_path)
    padded_img = tifffile.imread(padded_tiff_path)

    print(f"  Original TIFF shape: {orig_img.shape}")
    print(f"  Padded TIFF shape:   {padded_img.shape}")

    if sample_crop:
        print(f"\n  Expected transformations:")
        print(f"    Original: {sample_crop['original_shape']}")
        print(f"    Target:   {sample_crop['target_shape']}")
        adj = sample_crop["adjustments"]
        print(f"    Adjustments: Z={adj['z']:+d}, H={adj['h']:+d}, W={adj['w']:+d}")


    with open(original_mask_path) as f:
        orig_masks = json.load(f)
    with open(adjusted_mask_path) as f:
        adj_masks = json.load(f)

    print(f"\n  Original masks: {len(orig_masks)} neurons")
    print(f"  Adjusted masks: {len(adj_masks)} neurons")


    adj_by_name = {m["name"]: m for m in adj_masks}


    print(f"\n{'=' * 80}")
    print(f"Verifying coordinate alignment (first {num_neurons} neurons, {num_voxels} voxels each)")
    print(f"{'=' * 80}")

    neurons_to_check = orig_masks[:num_neurons]

    for neuron in neurons_to_check:
        name = neuron["name"]
        orig_coords = neuron["mask_coordinates"]


        if name not in adj_by_name:
            print(f"{name}: not present in adjusted masks")
            continue

        adj_coords = adj_by_name[name]["mask_coordinates"]
        results["neurons_checked"] += 1

        print(f"\n{name}:")
        print(f"  Original: {len(orig_coords)} voxels, Adjusted: {len(adj_coords)} voxels")


        voxels_to_check = min(num_voxels, len(orig_coords), len(adj_coords))

        for i in range(voxels_to_check):
            orig_coord = orig_coords[i]
            adj_coord = adj_coords[i]
            results["voxels_checked"] += 1

            oz, oy, ox = orig_coord
            az, ay, ax = adj_coord


            if sample_crop:
                adj_exp = sample_crop["adjustments"]
                expected_z = oz + adj_exp["z"]
                expected_y = oy + adj_exp["h"]
                expected_x = ox + adj_exp["w"]
            else:
                expected_z, expected_y, expected_x = oz, oy, ox


            coord_match = (az == expected_z and ay == expected_y and ax == expected_x)

            print(f"  Voxel {i}:")
            print(f"    Original coord: [{oz}, {oy}, {ox}]")
            print(f"    Adjusted coord: [{az}, {ay}, {ax}]")
            print(f"    Expected coord: [{expected_z}, {expected_y}, {expected_x}]")

            if not coord_match:
                diff_z = az - expected_z
                diff_y = ay - expected_y
                diff_x = ax - expected_x
                print(f"    COORD MISMATCH! Diff: [{diff_z:+d}, {diff_y:+d}, {diff_x:+d}]")


            orig_in_bounds = (
                0 <= oz < orig_img.shape[0] and
                0 <= oy < orig_img.shape[1] and
                0 <= ox < orig_img.shape[2]
            )


            adj_in_bounds = (
                0 <= az < padded_img.shape[0] and
                0 <= ay < padded_img.shape[1] and
                0 <= ax < padded_img.shape[2]
            )

            if not orig_in_bounds:
                results["out_of_bounds"] += 1
                continue

            if not adj_in_bounds:
                results["out_of_bounds"] += 1
                continue


            if len(orig_img.shape) == 4:
                orig_val = orig_img[oz, oy, ox, :]
                padded_val = padded_img[az, ay, ax, :]
            else:
                orig_val = orig_img[oz, oy, ox]
                padded_val = padded_img[az, ay, ax]


            if np.array_equal(orig_val, padded_val):
                print(f"    Voxel values: {orig_val} == {padded_val} ✓ MATCH")
                results["matches"] += 1
            else:
                print(f"    Voxel values: {orig_val} != {padded_val} ✗ MISMATCH")
                results["mismatches"] += 1


    print(f"\n{'=' * 80}")
    print("Summary")
    print(f"{'=' * 80}")
    print(f"  Neurons checked: {results['neurons_checked']}")
    print(f"  Voxels checked:  {results['voxels_checked']}")
    print(f"  Matches:         {results['matches']}")
    print(f"  Mismatches:      {results['mismatches']}")
    print(f"  Out of bounds:   {results['out_of_bounds']}")

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Verify coordinate alignment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sample",
        type=str,
        default="sub-2022-06-14-07-SWF702",
        help="Sample.",
    )
    parser.add_argument(
        "--original-tiff",
        type=Path,
        default=Path("Inputs/DiffusionInputsProcessing"),
        help="Original tiff.",
    )
    parser.add_argument(
        "--padded-tiff",
        type=Path,
        default=Path("Outputs/PaddedImages"),
        help="Padded tiff.",
    )
    parser.add_argument(
        "--original-masks",
        type=Path,
        default=Path("Outputs/debug_masks"),
        help="Original masks.",
    )
    parser.add_argument(
        "--adjusted-masks",
        type=Path,
        default=Path("Outputs/debug_masks_cropped"),
        help="Adjusted masks.",
    )
    parser.add_argument(
        "--crop-log",
        type=Path,
        default=Path("Outputs/PaddedImages/cropped_files_log.csv"),
        help="Crop log.",
    )
    parser.add_argument(
        "--num-neurons",
        type=int,
        default=5,
        help="Num neurons.",
    )
    parser.add_argument(
        "--num-voxels",
        type=int,
        default=3,
        help="Num voxels.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="All.",
    )

    args = parser.parse_args()

    if args.all:

        crop_info = load_crop_log(args.crop_log)
        all_results = []

        for sample_id in sorted(crop_info.keys()):
            results = verify_alignment(
                sample_id,
                args.original_tiff,
                args.padded_tiff,
                args.original_masks,
                args.adjusted_masks,
                args.crop_log,
                args.num_neurons,
                args.num_voxels,
            )
            all_results.append(results)


        print(f"\n{'=' * 80}")
        print("Overall Summary")
        print(f"{'=' * 80}")
        total_matches = sum(r["matches"] for r in all_results)
        total_mismatches = sum(r["mismatches"] for r in all_results)
        print(f"  Total samples: {len(all_results)}")
        print(f"  Total matches: {total_matches}")
        print(f"  Total mismatches: {total_mismatches}")

        if total_mismatches > 0:
            samples_with_issues = [r["sample_id"] for r in all_results if r["mismatches"] > 0]
            print(f"\n  Samples with mismatches:")
            for s in samples_with_issues:
                print(f"    - {s}")
    else:

        verify_alignment(
            args.sample,
            args.original_tiff,
            args.padded_tiff,
            args.original_masks,
            args.adjusted_masks,
            args.crop_log,
            args.num_neurons,
            args.num_voxels,
        )


if __name__ == "__main__":
    main()
