#!/usr/bin/env python3


import argparse
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

def parse_shape_tuple(shape_str: str) -> tuple[int, ...]:


    cleaned = shape_str.strip("()").replace(" ", "")
    return tuple(int(x) for x in cleaned.split(","))

def calc_adjustment(orig: int, tgt: int) -> int:

    if orig > tgt:
        return -((orig - tgt) // 2)
    else:
        return (tgt - orig) // 2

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


        z_adj = calc_adjustment(z_orig, z_tgt)
        h_adj = calc_adjustment(h_orig, h_tgt)
        w_adj = calc_adjustment(w_orig, w_tgt)

        crop_info[sample_id] = {
            "original_shape": original_shape,
            "target_shape": target_shape,
            "adjustments": {
                "z": z_adj,
                "h": h_adj,
                "w": w_adj,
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
            fully_outside = set(name.strip() for name in str(fully_outside_str).split(";") if name.strip())

        partially_cropped = set()
        if pd.notna(partially_cropped_str) and partially_cropped_str:
            partially_cropped = set(name.strip() for name in str(partially_cropped_str).split(";") if name.strip())

        instance_info[sample_id] = {
            "fully_outside": fully_outside,
            "partially_cropped": partially_cropped,
        }

    return instance_info

def adjust_coordinate(
    value: float, adjustment: int, max_val: int
) -> float:

    if pd.isna(value):
        return np.nan

    adjusted = value + adjustment


    if adjusted < 0 or adjusted >= max_val:
        return np.nan

    return adjusted

def adjust_raw_coords(
    raw_sheets: dict[str, pd.DataFrame],
    crop_info: dict[str, dict],
    instance_info: dict[str, dict],
    exclude_partial: bool = True,
    verbose: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:

    adjusted_sheets = {}
    summary_stats = {}


    x_df = raw_sheets["x_pca"].copy()
    y_df = raw_sheets["y_pca"].copy()
    z_df = raw_sheets["z_pca"].copy()


    neuron_id_col = x_df["neuron_id"]


    sample_cols = [c for c in x_df.columns if c != "neuron_id"]

    for sample_id in sample_cols:
        if sample_id in crop_info:
            info = crop_info[sample_id]
            adjustments = info["adjustments"]
            target = info["target_shape"]


            z_max = target[0]
            h_max = target[1]
            w_max = target[2]


            excluded_neurons = set()
            if sample_id in instance_info:
                inst = instance_info[sample_id]
                excluded_neurons = inst["fully_outside"].copy()
                if exclude_partial:
                    excluded_neurons |= inst["partially_cropped"]


            original_valid = x_df[sample_id].notna().sum()
            out_of_bounds = 0
            excluded_by_analysis = 0


            for idx in range(len(x_df)):
                x_val = x_df.loc[idx, sample_id]
                y_val = y_df.loc[idx, sample_id]
                z_val = z_df.loc[idx, sample_id]


                if pd.isna(x_val) or pd.isna(y_val) or pd.isna(z_val):
                    continue


                neuron_id = neuron_id_col[idx]
                if neuron_id in excluded_neurons:
                    x_df.loc[idx, sample_id] = np.nan
                    y_df.loc[idx, sample_id] = np.nan
                    z_df.loc[idx, sample_id] = np.nan
                    excluded_by_analysis += 1
                    continue


                x_new = adjust_coordinate(x_val, adjustments["w"], w_max)
                y_new = adjust_coordinate(y_val, adjustments["h"], h_max)
                z_new = adjust_coordinate(z_val, adjustments["z"], z_max)

                if pd.isna(x_new) or pd.isna(y_new) or pd.isna(z_new):
                    x_df.loc[idx, sample_id] = np.nan
                    y_df.loc[idx, sample_id] = np.nan
                    z_df.loc[idx, sample_id] = np.nan
                    out_of_bounds += 1
                else:
                    x_df.loc[idx, sample_id] = x_new
                    y_df.loc[idx, sample_id] = y_new
                    z_df.loc[idx, sample_id] = z_new

            adjusted_valid = x_df[sample_id].notna().sum()

            summary_stats[sample_id] = {
                "original_valid": original_valid,
                "excluded_by_analysis": excluded_by_analysis,
                "out_of_bounds": out_of_bounds,
                "adjusted_valid": adjusted_valid,
                "adjustments": adjustments,
                "excluded_neurons": excluded_neurons,
            }

            if verbose:
                print(f"  {sample_id}: {original_valid} -> {adjusted_valid} valid (excluded {excluded_by_analysis}, out-of-bounds {out_of_bounds})")
        else:
            if verbose:
                print(f"  {sample_id}: not in crop log (no adjustment)")

    adjusted_sheets["x_pca"] = x_df
    adjusted_sheets["y_pca"] = y_df
    adjusted_sheets["z_pca"] = z_df

    return adjusted_sheets, summary_stats

def apply_pca_per_sample(
    adjusted_sheets: dict[str, pd.DataFrame], verbose: bool = False
) -> dict[str, pd.DataFrame]:

    x_raw = adjusted_sheets["x_pca"]
    y_raw = adjusted_sheets["y_pca"]
    z_raw = adjusted_sheets["z_pca"]


    x_pca = x_raw.copy()
    y_pca = y_raw.copy()
    z_pca = z_raw.copy()


    sample_cols = [c for c in x_raw.columns if c != "neuron_id"]

    for sample_id in sample_cols:

        x_vals = x_raw[sample_id].values
        y_vals = y_raw[sample_id].values
        z_vals = z_raw[sample_id].values


        coords = np.column_stack([x_vals, y_vals, z_vals])


        valid_mask = ~np.isnan(coords).any(axis=1)
        valid_coords = coords[valid_mask]


        x_pca[sample_id] = np.nan
        y_pca[sample_id] = np.nan
        z_pca[sample_id] = np.nan

        if len(valid_coords) < 3:
            if verbose:
                print(f"  {sample_id}: skipped PCA ({len(valid_coords)} valid points)")
            continue


        pca = PCA(n_components=3)
        valid_pca = pca.fit_transform(valid_coords)


        valid_indices = np.where(valid_mask)[0]
        for i, idx in enumerate(valid_indices):
            x_pca.loc[idx, sample_id] = valid_pca[i, 0]
            y_pca.loc[idx, sample_id] = valid_pca[i, 1]
            z_pca.loc[idx, sample_id] = valid_pca[i, 2]

        if verbose:
            print(f"  {sample_id}: PCA applied to {len(valid_coords)} valid points")

    return {"x_pca": x_pca, "y_pca": y_pca, "z_pca": z_pca}

def adjust_xlsx(
    input_path: Path,
    output_path: Path,
    crop_info: dict[str, dict],
    instance_info: dict[str, dict],
    apply_pca: bool = False,
    exclude_partial: bool = True,
    verbose: bool = False,
) -> dict:


    print(f"Loading {input_path}...")
    all_sheets = pd.read_excel(input_path, sheet_name=None)
    print(f"  Sheets: {list(all_sheets.keys())}")


    print("\nAdjusting coordinates...")
    coord_sheets = {
        "x_pca": all_sheets["x_pca"],
        "y_pca": all_sheets["y_pca"],
        "z_pca": all_sheets["z_pca"],
    }

    adjusted_coords, summary_stats = adjust_raw_coords(
        coord_sheets, crop_info, instance_info, exclude_partial, verbose
    )


    if apply_pca:
        print("\nApplying PCA transformation...")
        adjusted_coords = apply_pca_per_sample(adjusted_coords, verbose)


    output_sheets = {
        "x_pca": adjusted_coords["x_pca"],
        "y_pca": adjusted_coords["y_pca"],
        "z_pca": adjusted_coords["z_pca"],
    }


    for sheet_name, df in all_sheets.items():
        if sheet_name not in output_sheets:
            output_sheets[sheet_name] = df


    print(f"\nSaving to {output_path}...")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in output_sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"  Saved {len(output_sheets)} sheets")

    return summary_stats

def print_summary(summary_stats: dict, crop_info: dict):

    print("\n" + "=" * 70)
    print("Summary Report")
    print("=" * 70)

    total_original = 0
    total_excluded = 0
    total_out_of_bounds = 0
    total_adjusted = 0

    print(f"\n{'Sample':<30} {'Valid':<7} {'Excluded':<10} {'Bounds':<8} {'Final':<7}")
    print("-" * 70)

    for sample_id, stats in sorted(summary_stats.items()):
        excluded = stats.get("excluded_by_analysis", 0)
        print(f"{sample_id:<30} {stats['original_valid']:<7} {excluded:<10} {stats['out_of_bounds']:<8} {stats['adjusted_valid']:<7}")
        total_original += stats["original_valid"]
        total_excluded += excluded
        total_out_of_bounds += stats["out_of_bounds"]
        total_adjusted += stats["adjusted_valid"]

    print("-" * 70)
    print(f"{'TOTAL':<30} {total_original:<7} {total_excluded:<10} {total_out_of_bounds:<8} {total_adjusted:<7}")


    print("\n" + "-" * 70)
    print("Excluded Neurons (from instance analysis):")
    print("-" * 70)
    for sample_id, stats in sorted(summary_stats.items()):
        excluded_neurons = stats.get("excluded_neurons", set())
        if excluded_neurons:
            neurons_str = ", ".join(sorted(excluded_neurons))
            print(f"  {sample_id}: {neurons_str}")


    print("\n" + "-" * 70)
    print("Adjustment Details (positive=padding, negative=cropping):")
    print("-" * 70)
    print(f"{'Sample':<30} {'Z adj':<10} {'H adj':<10} {'W adj':<10}")
    print("-" * 60)
    for sample_id in sorted(crop_info.keys()):
        info = crop_info[sample_id]
        adjustments = info["adjustments"]
        print(
            f"{sample_id:<30} {adjustments['z']:<+10} {adjustments['h']:<+10} {adjustments['w']:<+10}"
        )

def main():

    parser = argparse.ArgumentParser(
        description="Adjust coords for cropping.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Outputs/atanasdb_000776_raw_coords.xlsx"),
        help="Input.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output.",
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
        "--apply-pca",
        action="store_true",
        help="Apply pca.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()


    if args.output is None:
        stem = args.input.stem
        suffix = args.input.suffix
        args.output = args.input.parent / f"{stem}_cropped{suffix}"


    if not args.input.exists():
        print(f"Error: Input file does not exist: {args.input}")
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


    summary_stats = adjust_xlsx(
        args.input,
        args.output,
        crop_info,
        instance_info,
        apply_pca=args.apply_pca,
        exclude_partial=not args.keep_partial,
        verbose=args.verbose,
    )


    print_summary(summary_stats, crop_info)

    print(f"\nOutput saved to: {args.output}")

if __name__ == "__main__":
    main()
