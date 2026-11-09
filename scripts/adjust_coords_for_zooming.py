#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

def zoom_raw_coords(
    raw_sheets: dict[str, pd.DataFrame],
    zoom_factor: float,
    verbose: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:

    x_df = raw_sheets["x_pca"].copy()
    y_df = raw_sheets["y_pca"].copy()
    z_df = raw_sheets["z_pca"].copy()

    sample_cols = [c for c in x_df.columns if c != "neuron_id"]
    summary_stats = {}

    for sample_id in sample_cols:
        original_valid = x_df[sample_id].notna().sum()

        for idx in range(len(x_df)):
            x_val = x_df.loc[idx, sample_id]
            y_val = y_df.loc[idx, sample_id]
            z_val = z_df.loc[idx, sample_id]

            if pd.isna(x_val) or pd.isna(y_val) or pd.isna(z_val):
                continue

            x_df.loc[idx, sample_id] = round(x_val * zoom_factor)
            y_df.loc[idx, sample_id] = round(y_val * zoom_factor)
            z_df.loc[idx, sample_id] = round(z_val * zoom_factor)

        zoomed_valid = x_df[sample_id].notna().sum()

        summary_stats[sample_id] = {
            "original_valid": int(original_valid),
            "zoomed_valid": int(zoomed_valid),
        }

        if verbose:
            print(f"  {sample_id}: {original_valid} -> {zoomed_valid} valid neurons")

    return {"x_pca": x_df, "y_pca": y_df, "z_pca": z_df}, summary_stats

def compute_sigma_from_voxel_cloud(
    voxel_positions: np.ndarray, default_sigma: float = 1.0
) -> dict[str, float]:

    if len(voxel_positions) < 2:
        variance = default_sigma ** 2
        return {
            "sigma(1)": variance, "sigma(2)": 0.0, "sigma(3)": 0.0,
            "sigma(4)": variance, "sigma(5)": 0.0, "sigma(6)": variance,
        }

    cov_matrix = np.cov(voxel_positions, rowvar=False)
    cov_matrix = cov_matrix + np.eye(3) * 1e-6

    return {
        "sigma(1)": cov_matrix[0, 0],
        "sigma(2)": cov_matrix[0, 1],
        "sigma(3)": cov_matrix[0, 2],
        "sigma(4)": cov_matrix[1, 1],
        "sigma(5)": cov_matrix[1, 2],
        "sigma(6)": cov_matrix[2, 2],
    }

def recompute_sigma_from_masks(
    sigma_sheets: dict[str, pd.DataFrame],
    mask_dir: Path,
    verbose: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:


    updated = {k: v.copy() for k, v in sigma_sheets.items()}


    neuron_id_col = updated["sigma(1)"]["neuron_id"]
    sample_cols = [c for c in updated["sigma(1)"].columns if c != "neuron_id"]


    neuron_to_idx = {}
    for idx, name in enumerate(neuron_id_col):
        neuron_to_idx[name] = idx


    mask_files = sorted(mask_dir.glob("*_mask_coords.json"))
    if not mask_files:
        return updated, {}


    mask_data = {}
    for mask_path in mask_files:
        sample_id = mask_path.stem.replace("_mask_coords", "")
        with open(mask_path, "r") as f:
            neurons = json.load(f)

        neuron_map = {}
        for neuron in neurons:
            name = neuron["name"]
            coords = neuron["mask_coordinates"]

            xyz_coords = np.array([[c[2], c[1], c[0]] for c in coords])
            neuron_map[name] = xyz_coords

        mask_data[sample_id] = neuron_map

    sigma_stats = {}

    for sample_id in sample_cols:
        if sample_id not in mask_data:
            if verbose:
                print(f"  {sample_id}: not found in mask data")
            continue

        neuron_map = mask_data[sample_id]
        matched = 0
        unmatched_mask = []
        unmatched_xlsx = []
        single_voxel = 0

        for neuron_name, xyz_coords in neuron_map.items():
            if neuron_name not in neuron_to_idx:
                unmatched_mask.append(neuron_name)
                continue

            idx = neuron_to_idx[neuron_name]


            sigma1_val = updated["sigma(1)"].loc[idx, sample_id]
            if pd.isna(sigma1_val):
                continue

            sigma_values = compute_sigma_from_voxel_cloud(xyz_coords)

            if len(xyz_coords) < 2:
                single_voxel += 1

            for sigma_name, value in sigma_values.items():
                updated[sigma_name].loc[idx, sample_id] = value

            matched += 1

        sigma_stats[sample_id] = {
            "matched": matched,
            "unmatched_mask": len(unmatched_mask),
            "single_voxel": single_voxel,
        }

        if verbose:
            print(
                f"  {sample_id}: {matched} neurons recomputed "
                f"({single_voxel} single-voxel)"
            )
            if unmatched_mask:
                print(f"    Unmatched in mask: {', '.join(sorted(unmatched_mask))}")

    return updated, sigma_stats

def apply_pca_per_sample(
    coord_sheets: dict[str, pd.DataFrame], verbose: bool = False
) -> dict[str, pd.DataFrame]:

    x_raw = coord_sheets["x_pca"]
    y_raw = coord_sheets["y_pca"]
    z_raw = coord_sheets["z_pca"]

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

def zoom_xlsx(
    input_path: Path,
    output_path: Path,
    mask_dir: Path,
    zoom_factor: float,
    apply_pca: bool = False,
    verbose: bool = False,
) -> tuple[dict, dict]:


    print(f"Loading {input_path}...")
    all_sheets = pd.read_excel(input_path, sheet_name=None)
    print(f"  Sheets: {list(all_sheets.keys())}")


    print(f"\nZooming coordinates (factor={zoom_factor})...")
    coord_sheets = {
        "x_pca": all_sheets["x_pca"],
        "y_pca": all_sheets["y_pca"],
        "z_pca": all_sheets["z_pca"],
    }
    zoomed_coords, summary_stats = zoom_raw_coords(coord_sheets, zoom_factor, verbose)


    if apply_pca:
        print("\nApplying PCA transformation...")
        zoomed_coords = apply_pca_per_sample(zoomed_coords, verbose)


    sigma_sheet_names = [f"sigma({i})" for i in range(1, 7)]
    sigma_sheets = {name: all_sheets[name] for name in sigma_sheet_names}

    print(f"\nRecomputing sigma from zoomed masks in {mask_dir}...")
    updated_sigma, sigma_stats = recompute_sigma_from_masks(
        sigma_sheets, mask_dir, verbose
    )


    output_sheets = {}
    output_sheets["x_pca"] = zoomed_coords["x_pca"]
    output_sheets["y_pca"] = zoomed_coords["y_pca"]
    output_sheets["z_pca"] = zoomed_coords["z_pca"]

    for name in sigma_sheet_names:
        output_sheets[name] = updated_sigma[name]


    for sheet_name, df in all_sheets.items():
        if sheet_name not in output_sheets:
            output_sheets[sheet_name] = df


    print(f"\nSaving to {output_path}...")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in output_sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"  Saved {len(output_sheets)} sheets")

    return summary_stats, sigma_stats

def print_summary(summary_stats: dict, sigma_stats: dict, zoom_factor: float):

    print("\n" + "=" * 70)
    print("Summary Report")
    print("=" * 70)
    print(f"\nZoom factor: {zoom_factor}")


    print(f"\n{'Sample':<35} {'Original':<10} {'Zoomed':<10}")
    print("-" * 55)

    total_original = 0
    total_zoomed = 0

    for sample_id, stats in sorted(summary_stats.items()):
        print(
            f"{sample_id:<35} {stats['original_valid']:<10} {stats['zoomed_valid']:<10}"
        )
        total_original += stats["original_valid"]
        total_zoomed += stats["zoomed_valid"]

    print("-" * 55)
    print(f"{'TOTAL':<35} {total_original:<10} {total_zoomed:<10}")


    if sigma_stats:
        print(f"\n{'Sample':<35} {'Sigma matched':<15} {'Single-voxel':<14} {'Unmatched':<10}")
        print("-" * 74)

        total_matched = 0
        total_single = 0
        total_unmatched = 0

        for sample_id, stats in sorted(sigma_stats.items()):
            print(
                f"{sample_id:<35} {stats['matched']:<15} "
                f"{stats['single_voxel']:<14} {stats['unmatched_mask']:<10}"
            )
            total_matched += stats["matched"]
            total_single += stats["single_voxel"]
            total_unmatched += stats["unmatched_mask"]

        print("-" * 74)
        print(f"{'TOTAL':<35} {total_matched:<15} {total_single:<14} {total_unmatched:<10}")

def main():

    parser = argparse.ArgumentParser(
        description="Adjust coords for zooming.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Outputs/atanasdb_000776_raw_coords_cropped.xlsx"),
        help="Input.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output.",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=Path("Outputs/debug_masks_cropped_zoomed/"),
        help="Mask dir.",
    )
    parser.add_argument(
        "--zoom-factor",
        type=float,
        default=2.0,
        help="Zoom factor.",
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
        args.output = args.input.parent / f"{stem}_zoomed{suffix}"


    if not args.input.exists():
        print(f"Error: Input file does not exist: {args.input}")
        sys.exit(1)

    if not args.mask_dir.exists():
        print(f"Error: Mask directory does not exist: {args.mask_dir}")
        sys.exit(1)

    if args.zoom_factor <= 0:
        print(f"Error: Zoom factor must be positive, got: {args.zoom_factor}")
        sys.exit(1)


    summary_stats, sigma_stats = zoom_xlsx(
        args.input,
        args.output,
        args.mask_dir,
        args.zoom_factor,
        apply_pca=args.apply_pca,
        verbose=args.verbose,
    )


    print_summary(summary_stats, sigma_stats, args.zoom_factor)

    print(f"\nOutput saved to: {args.output}")

if __name__ == "__main__":
    main()
