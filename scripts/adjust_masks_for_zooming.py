#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path


def zoom_mask_coordinates(
    coords: list[list[int]],
    zoom_factor: float,
) -> list[list[int]]:

    zoomed_coords = []
    for coord in coords:
        z, y, x = coord
        z_new = int(round(z * zoom_factor))
        y_new = int(round(y * zoom_factor))
        x_new = int(round(x * zoom_factor))
        zoomed_coords.append([z_new, y_new, x_new])

    return zoomed_coords


def process_sample_json(
    input_path: Path,
    output_path: Path,
    zoom_factor: float,
    verbose: bool = False,
) -> dict:

    with open(input_path, "r") as f:
        mask_data = json.load(f)

    stats = {
        "input_neurons": len(mask_data),
        "output_neurons": 0,
        "z_min": float("inf"),
        "z_max": float("-inf"),
        "y_min": float("inf"),
        "y_max": float("-inf"),
        "x_min": float("inf"),
        "x_max": float("-inf"),
    }

    output_data = []

    for neuron in mask_data:
        name = neuron["name"]
        coords = neuron["mask_coordinates"]

        zoomed_coords = zoom_mask_coordinates(coords, zoom_factor)

        if verbose:
            print(f"    {name}: {len(coords)} voxels")


        for z, y, x in zoomed_coords:
            stats["z_min"] = min(stats["z_min"], z)
            stats["z_max"] = max(stats["z_max"], z)
            stats["y_min"] = min(stats["y_min"], y)
            stats["y_max"] = max(stats["y_max"], y)
            stats["x_min"] = min(stats["x_min"], x)
            stats["x_max"] = max(stats["x_max"], x)

        output_data.append({
            "name": name,
            "mask_coordinates": zoomed_coords,
        })

    stats["output_neurons"] = len(output_data)


    if stats["z_min"] == float("inf"):
        stats["z_min"] = 0
        stats["z_max"] = 0
        stats["y_min"] = 0
        stats["y_max"] = 0
        stats["x_min"] = 0
        stats["x_max"] = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    return stats


def main():

    parser = argparse.ArgumentParser(
        description="Adjust masks for zooming.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("Outputs/debug_masks_cropped/"),
        help="Input dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Outputs/debug_masks_cropped_zoomed/"),
        help="Output dir.",
    )
    parser.add_argument(
        "--zoom-factor",
        type=float,
        default=2.0,
        help="Zoom factor.",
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

    if args.zoom_factor <= 0:
        print(f"Error: Zoom factor must be positive, got: {args.zoom_factor}")
        sys.exit(1)


    input_files = sorted(args.input_dir.glob("*_mask_coords.json"))
    print(f"Found {len(input_files)} mask JSON files in {args.input_dir}")
    print(f"Zoom factor: {args.zoom_factor}")

    if not input_files:
        sys.exit(0)


    all_stats = {}

    print("\nProcessing files...")
    for input_path in input_files:
        sample_id = input_path.stem.replace("_mask_coords", "")
        output_path = args.output_dir / input_path.name

        stats = process_sample_json(
            input_path,
            output_path,
            args.zoom_factor,
            verbose=args.verbose,
        )

        all_stats[sample_id] = stats

        if args.verbose:
            print(
                f"  {sample_id}: {stats['input_neurons']} neurons, "
                f"z=[{stats['z_min']}, {stats['z_max']}], "
                f"y=[{stats['y_min']}, {stats['y_max']}], "
                f"x=[{stats['x_min']}, {stats['x_max']}]"
            )


    print("\n" + "=" * 70)
    print("Summary Report")
    print("=" * 70)
    print(f"\nFiles processed: {len(all_stats)}")
    print(f"Zoom factor: {args.zoom_factor}")

    print(f"\n{'Sample':<35} {'Neurons':<9} {'Z range':<16} {'Y range':<16} {'X range':<16}")
    print("-" * 92)

    total_neurons = 0

    for sample_id, stats in sorted(all_stats.items()):
        z_range = f"[{stats['z_min']}, {stats['z_max']}]"
        y_range = f"[{stats['y_min']}, {stats['y_max']}]"
        x_range = f"[{stats['x_min']}, {stats['x_max']}]"
        print(
            f"{sample_id:<35} {stats['output_neurons']:<9} "
            f"{z_range:<16} {y_range:<16} {x_range:<16}"
        )
        total_neurons += stats["output_neurons"]

    print("-" * 92)
    print(f"{'TOTAL':<35} {total_neurons:<9}")

    print(f"\nOutput saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
