#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd


def load_coordinate_sheets(
    xlsx_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:

    all_sheets = pd.read_excel(xlsx_path, sheet_name=["x_pca", "y_pca", "z_pca"])

    x_df = all_sheets["x_pca"]
    y_df = all_sheets["y_pca"]
    z_df = all_sheets["z_pca"]

    sample_cols = [c for c in x_df.columns if c != "neuron_id"]

    return x_df, y_df, z_df, sample_cols


def extract_sample_neurons(
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    z_df: pd.DataFrame,
    sample_id: str,
) -> list[dict]:

    neurons = []

    for idx in range(len(x_df)):
        x_val = x_df.loc[idx, sample_id]
        y_val = y_df.loc[idx, sample_id]
        z_val = z_df.loc[idx, sample_id]


        if pd.isna(x_val) or pd.isna(y_val) or pd.isna(z_val):
            continue

        name = x_df.loc[idx, "neuron_id"]
        neurons.append({
            "name": str(name),
            "bounds": [
                int(round(z_val)),
                int(round(y_val)),
                int(round(x_val)),
            ],
        })


    neurons.sort(key=lambda n: n["name"])

    return neurons


def validate_bounds(
    neurons: list[dict], image_dims: tuple[int, int, int]
) -> tuple[list[dict], list[dict]]:

    z_max, y_max, x_max = image_dims
    valid = []
    out_of_bounds = []

    for neuron in neurons:
        z, y, x = neuron["bounds"]
        if 0 <= z < z_max and 0 <= y < y_max and 0 <= x < x_max:
            valid.append(neuron)
        else:
            out_of_bounds.append(neuron)

    return valid, out_of_bounds


def generate_ground_truth(
    xlsx_path: Path,
    output_dir: Path,
    image_dims: Optional[tuple[int, int, int]] = None,
    verbose: bool = False,
) -> dict:


    print(f"Loading {xlsx_path}...")
    x_df, y_df, z_df, sample_cols = load_coordinate_sheets(xlsx_path)
    print(f"  Found {len(sample_cols)} samples, {len(x_df)} neuron rows")


    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {}

    for sample_id in sample_cols:

        neurons = extract_sample_neurons(x_df, y_df, z_df, sample_id)


        out_of_bounds = []
        if image_dims is not None:
            neurons, out_of_bounds = validate_bounds(neurons, image_dims)


        output_path = output_dir / f"{sample_id}_annotated.json"
        with open(output_path, "w") as f:
            json.dump(neurons, f, indent=4)

        stats[sample_id] = {
            "neuron_count": len(neurons),
            "out_of_bounds": len(out_of_bounds),
        }

        if verbose:
            oob_str = f" ({len(out_of_bounds)} out-of-bounds)" if out_of_bounds else ""
            print(f"  {sample_id}: {len(neurons)} neurons{oob_str} -> {output_path}")
            if out_of_bounds:
                for n in out_of_bounds:
                    print(f"    OOB: {n['name']} bounds={n['bounds']}")

    return stats


def print_summary(stats: dict):

    print("\n" + "=" * 55)
    print("Summary")
    print("=" * 55)

    print(f"\n{'Sample':<35} {'Neurons':<10} {'OOB':<6}")
    print("-" * 55)

    total_neurons = 0
    total_oob = 0

    for sample_id, s in sorted(stats.items()):
        print(f"{sample_id:<35} {s['neuron_count']:<10} {s['out_of_bounds']:<6}")
        total_neurons += s["neuron_count"]
        total_oob += s["out_of_bounds"]

    print("-" * 55)
    print(f"{'TOTAL':<35} {total_neurons:<10} {total_oob:<6}")
    print(f"\nFiles written: {len(stats)}")


def main():

    parser = argparse.ArgumentParser(
        description="Generate ground truth json.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/GroundTruth/"),
        help="Output dir.",
    )
    parser.add_argument(
        "--image-dims",
        type=str,
        default=None,
        help="Image dims.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose.",
    )

    args = parser.parse_args()


    if not args.input.exists():
        print(f"Error: Input file does not exist: {args.input}")
        sys.exit(1)


    image_dims = None
    if args.image_dims is not None:
        try:
            parts = [int(x.strip()) for x in args.image_dims.split(",")]
            if len(parts) != 3:
                raise ValueError("Expected exactly 3 values")
            image_dims = tuple(parts)
        except ValueError as e:
            print(f"Error: Invalid --image-dims format '{args.image_dims}': {e}")
            print("  Expected format: Z,Y,X (e.g., 128,256,512)")
            sys.exit(1)


    stats = generate_ground_truth(
        args.input,
        args.output_dir,
        image_dims=image_dims,
        verbose=args.verbose,
    )


    print_summary(stats)

    print(f"\nOutput directory: {args.output_dir}")


if __name__ == "__main__":
    main()
