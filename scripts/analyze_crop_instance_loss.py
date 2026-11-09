#!/usr/bin/env python


import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def parse_shape(shape_str: str) -> tuple[int, ...]:


    nums = re.findall(r'\d+', shape_str)
    return tuple(int(n) for n in nums)


def calculate_crop_bounds(
    original_shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> dict[str, tuple[int, int]]:

    dim_names = ['Z', 'H', 'W']
    bounds = {}

    for i, name in enumerate(dim_names):
        original = original_shape[i]
        target = target_shape[i]

        if original > target:

            diff = original - target
            start = diff // 2
            end = start + target
        else:

            start = 0
            end = original

        bounds[name] = (start, end)

    return bounds


def is_voxel_inside(coord: list[int], crop_bounds: dict[str, tuple[int, int]]) -> bool:

    z, y, x = coord

    z_start, z_end = crop_bounds['Z']
    h_start, h_end = crop_bounds['H']
    w_start, w_end = crop_bounds['W']

    return (
        z_start <= z < z_end and
        h_start <= y < h_end and
        w_start <= x < w_end
    )


def classify_instance(
    mask_coords: list[list[int]], crop_bounds: dict[str, tuple[int, int]]
) -> dict[str, Any]:

    total_voxels = len(mask_coords)
    voxels_inside = sum(1 for coord in mask_coords if is_voxel_inside(coord, crop_bounds))
    voxels_outside = total_voxels - voxels_inside

    if voxels_inside == total_voxels:
        classification = 'fully_inside'
    elif voxels_inside == 0:
        classification = 'fully_outside'
    else:
        classification = 'partially_cropped'

    return {
        'classification': classification,
        'total_voxels': total_voxels,
        'voxels_kept': voxels_inside,
        'voxels_lost': voxels_outside,
    }


def analyze_sample(
    filename: str,
    original_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    mask_json_path: Path,
    verbose: bool = False,
) -> dict[str, Any] | None:

    if not mask_json_path.exists():
        if verbose:
            print(f"  Mask JSON not found: {mask_json_path}")
        return None


    with open(mask_json_path, 'r') as f:
        mask_data = json.load(f)


    crop_bounds = calculate_crop_bounds(original_shape, target_shape)


    fully_inside = []
    partially_cropped = []
    fully_outside = []

    for instance in mask_data:
        name = instance['name']
        coords = instance['mask_coordinates']

        result = classify_instance(coords, crop_bounds)

        if result['classification'] == 'fully_inside':
            fully_inside.append(name)
        elif result['classification'] == 'partially_cropped':
            partially_cropped.append({
                'name': name,
                'total_voxels': result['total_voxels'],
                'voxels_kept': result['voxels_kept'],
                'voxels_lost': result['voxels_lost'],
            })
        else:
            fully_outside.append(name)


    result = {
        'filename': filename,
        'original_shape': list(original_shape),
        'target_shape': list(target_shape),
        'crop_bounds': {k: list(v) for k, v in crop_bounds.items()},
        'summary': {
            'total_instances': len(mask_data),
            'fully_inside': len(fully_inside),
            'partially_cropped': len(partially_cropped),
            'fully_outside': len(fully_outside),
        },
        'instances': {
            'fully_inside': fully_inside,
            'partially_cropped': partially_cropped,
            'fully_outside': fully_outside,
        },
    }

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Analyze crop instance loss."
    )
    parser.add_argument(
        '--crop-log',
        type=Path,
        default=Path('Outputs/PaddedImages/cropped_files_log.csv'),
        help="Crop log.",
    )
    parser.add_argument(
        '--mask-dir',
        type=Path,
        default=Path('Outputs/debug_masks'),
        help="Mask dir.",
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('Outputs/crop_instance_analysis'),
        help="Output dir.",
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Verbose.",
    )

    args = parser.parse_args()


    if not args.crop_log.exists():
        print(f"Error: Crop log not found: {args.crop_log}")
        return 1

    if not args.mask_dir.exists():
        print(f"Error: Mask directory not found: {args.mask_dir}")
        return 1


    args.output_dir.mkdir(parents=True, exist_ok=True)


    cropped_files = []
    with open(args.crop_log, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cropped_files.append(row)

    print(f"Found {len(cropped_files)} cropped files in log")


    results = []
    summary_rows = []

    for row in cropped_files:
        filename = row['filename']
        original_shape = parse_shape(row['original_shape'])
        target_shape = parse_shape(row['target_shape'])


        sample_name = filename.replace('.tiff', '')
        mask_json_path = args.mask_dir / f"{sample_name}_mask_coords.json"

        if args.verbose:
            print(f"\nProcessing: {filename}")
            print(f"  Original shape: {original_shape}")
            print(f"  Target shape: {target_shape}")

        result = analyze_sample(
            filename, original_shape, target_shape, mask_json_path, args.verbose
        )

        if result is None:
            continue

        results.append(result)


        summary = result['summary']
        print(f"  {filename}: {summary['total_instances']} instances")
        print(f"    Fully inside: {summary['fully_inside']}")
        print(f"    Partially cropped: {summary['partially_cropped']}")
        print(f"    Fully outside: {summary['fully_outside']}")


        partially_names = ';'.join([p['name'] for p in result['instances']['partially_cropped']])
        fully_outside_names = ';'.join(result['instances']['fully_outside'])

        summary_rows.append({
            'filename': filename,
            'total_instances': summary['total_instances'],
            'fully_inside': summary['fully_inside'],
            'partially_cropped': summary['partially_cropped'],
            'fully_outside': summary['fully_outside'],
            'partially_cropped_names': partially_names,
            'fully_outside_names': fully_outside_names,
        })


        json_output_path = args.output_dir / f"{sample_name}_crop_analysis.json"
        with open(json_output_path, 'w') as f:
            json.dump(result, f, indent=2)


    csv_output_path = args.output_dir / 'crop_instance_summary.csv'
    with open(csv_output_path, 'w', newline='') as f:
        fieldnames = [
            'filename', 'total_instances', 'fully_inside', 'partially_cropped',
            'fully_outside', 'partially_cropped_names', 'fully_outside_names'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    print(f"Processed {len(results)} files")
    print(f"JSON reports saved to: {args.output_dir}")
    print(f"CSV summary saved to: {csv_output_path}")


    significant_loss = [
        r for r in results
        if r['summary']['fully_outside'] > 0 or r['summary']['partially_cropped'] > 5
    ]

    if significant_loss:
        print(f"\n{'=' * 60}")
        print("Samples with fully-outside instances or >5 partially-cropped instances:")
        print(f"{'=' * 60}")
        for r in sorted(significant_loss, key=lambda x: x['summary']['fully_outside'], reverse=True):
            s = r['summary']
            print(f"  {r['filename']}:")
            print(f"    Lost: {s['fully_outside']} instances, Partially cropped: {s['partially_cropped']} instances")
            if r['instances']['fully_outside']:
                print(f"    Fully lost: {', '.join(r['instances']['fully_outside'][:5])}", end='')
                if len(r['instances']['fully_outside']) > 5:
                    print(f" (+{len(r['instances']['fully_outside']) - 5} more)")
                else:
                    print()

    return 0


if __name__ == '__main__':
    exit(main())
