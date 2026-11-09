#!/usr/bin/env python3


import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def setup_logging(verbose: bool = False):

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def load_mask_sizes(json_path: str) -> Dict[str, int]:

    with open(json_path, 'r') as f:
        mask_data = json.load(f)

    sizes = {}
    for entry in mask_data:
        name = entry['name']
        voxel_count = len(entry['mask_coordinates'])
        sizes[name] = voxel_count

    logging.info(f"Loaded {len(sizes)} neuron masks from {json_path}")
    return sizes

def load_bbox_sizes(json_path: str) -> Dict[str, int]:

    with open(json_path, 'r') as f:
        bbox_data = json.load(f)

    sizes = {}
    for entry in bbox_data:
        name = entry['name']
        bounds = entry['bounds']
        min_bounds = bounds[0]
        max_bounds = bounds[1]


        z_range = max_bounds[0] - min_bounds[0]
        y_range = max_bounds[1] - min_bounds[1]
        x_range = max_bounds[2] - min_bounds[2]
        volume = z_range * y_range * x_range

        sizes[name] = volume

    logging.info(f"Loaded {len(sizes)} bounding boxes from {json_path}")
    return sizes


def compute_statistics(values: List[int], name: str) -> Dict:

    arr = np.array(values)
    return {
        'name': name,
        'count': len(arr),
        'min': int(np.min(arr)),
        'max': int(np.max(arr)),
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'std': float(np.std(arr)),
        'q25': float(np.percentile(arr, 25)),
        'q75': float(np.percentile(arr, 75)),
    }

def print_statistics(mask_stats: Dict, bbox_stats: Dict, common_stats: Optional[Dict] = None):

    print("\n" + "=" * 70)
    print("Size Distribution Statistics")
    print("=" * 70)

    print("\nVoxel Masks (Ground Truth):")
    print(f"  Count:   {mask_stats['count']}")
    print(f"  Min:     {mask_stats['min']}")
    print(f"  Max:     {mask_stats['max']}")
    print(f"  Mean:    {mask_stats['mean']:.1f}")
    print(f"  Median:  {mask_stats['median']:.1f}")
    print(f"  Std:     {mask_stats['std']:.1f}")
    print(f"  Q25-Q75: {mask_stats['q25']:.1f} - {mask_stats['q75']:.1f}")

    print("\nBounding Boxes (from Covariance):")
    print(f"  Count:   {bbox_stats['count']}")
    print(f"  Min:     {bbox_stats['min']}")
    print(f"  Max:     {bbox_stats['max']}")
    print(f"  Mean:    {bbox_stats['mean']:.1f}")
    print(f"  Median:  {bbox_stats['median']:.1f}")
    print(f"  Std:     {bbox_stats['std']:.1f}")
    print(f"  Q25-Q75: {bbox_stats['q25']:.1f} - {bbox_stats['q75']:.1f}")

    if common_stats:
        print("\nCommon Neurons Comparison:")
        print(f"  Common neurons: {common_stats['common_count']}")
        print(f"  Mean ratio (bbox/mask): {common_stats['mean_ratio']:.2f}")
        print(f"  Median ratio (bbox/mask): {common_stats['median_ratio']:.2f}")

    print("=" * 70 + "\n")


def export_size_data_csv(
    mask_sizes: Dict[str, int],
    bbox_sizes: Dict[str, int],
    output_path: str
) -> None:


    all_neurons = set(mask_sizes.keys()) | set(bbox_sizes.keys())
    common_neurons = set(mask_sizes.keys()) & set(bbox_sizes.keys())


    rows = []
    for name in sorted(all_neurons):
        mask_size = mask_sizes.get(name)
        bbox_size = bbox_sizes.get(name)


        ratio = None
        if name in common_neurons and mask_size and mask_size > 0:
            ratio = bbox_size / mask_size

        rows.append({
            'neuron_name': name,
            'mask_size': mask_size if mask_size is not None else '',
            'bbox_size': bbox_size if bbox_size is not None else '',
            'ratio': f'{ratio:.4f}' if ratio is not None else ''
        })


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['neuron_name', 'mask_size', 'bbox_size', 'ratio'])
        writer.writeheader()
        writer.writerows(rows)

    logging.info(f"Exported neuron size data to {output_path}")

def export_statistics_csv(
    mask_stats: Dict,
    bbox_stats: Dict,
    common_stats: Optional[Dict],
    output_path: str
) -> None:

    rows = []


    metrics = ['count', 'min', 'max', 'mean', 'median', 'std', 'q25', 'q75']
    for metric in metrics:
        rows.append({
            'metric': metric,
            'mask_value': mask_stats[metric],
            'bbox_value': bbox_stats[metric]
        })


    if common_stats:
        rows.append({
            'metric': 'common_count',
            'mask_value': common_stats['common_count'],
            'bbox_value': common_stats['common_count']
        })
        rows.append({
            'metric': 'mean_ratio',
            'mask_value': '',
            'bbox_value': common_stats['mean_ratio']
        })
        rows.append({
            'metric': 'median_ratio',
            'mask_value': '',
            'bbox_value': common_stats['median_ratio']
        })


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'mask_value', 'bbox_value'])
        writer.writeheader()
        writer.writerows(rows)

    logging.info(f"Exported statistics to {output_path}")


def plot_size_comparison(
    mask_sizes: Dict[str, int],
    bbox_sizes: Dict[str, int],
    output_path: str,
    title: Optional[str] = None
) -> None:

    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    mask_values = list(mask_sizes.values())
    bbox_values = list(bbox_sizes.values())


    common_neurons = set(mask_sizes.keys()) & set(bbox_sizes.keys())
    common_mask = [mask_sizes[n] for n in common_neurons]
    common_bbox = [bbox_sizes[n] for n in common_neurons]


    fig, axes = plt.subplots(2, 2, figsize=(14, 10))


    ax1 = axes[0, 0]


    all_values = mask_values + bbox_values
    max_val = max(all_values)
    bins = np.linspace(0, max_val, 50)

    ax1.hist(mask_values, bins=bins, alpha=0.6, label=f'Voxel Masks (n={len(mask_values)})',
             color='steelblue', edgecolor='black', linewidth=0.5)
    ax1.hist(bbox_values, bins=bins, alpha=0.6, label=f'Bounding Boxes (n={len(bbox_values)})',
             color='darkorange', edgecolor='black', linewidth=0.5)

    ax1.set_xlabel('Size (voxels / voxels³)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Size Distributions (Overlaid Histograms)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)


    ax2 = axes[0, 1]


    log_bins = np.logspace(np.log10(max(1, min(all_values))),
                           np.log10(max_val), 50)

    ax2.hist(mask_values, bins=log_bins, alpha=0.6, label='Voxel Masks',
             color='steelblue', edgecolor='black', linewidth=0.5)
    ax2.hist(bbox_values, bins=log_bins, alpha=0.6, label='Bounding Boxes',
             color='darkorange', edgecolor='black', linewidth=0.5)

    ax2.set_xscale('log')
    ax2.set_xlabel('Size (log scale)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Size Distributions (Log Scale)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)


    ax3 = axes[1, 0]

    if common_neurons:
        ax3.scatter(common_mask, common_bbox, alpha=0.6, s=50,
                    edgecolor='black', linewidth=0.5)


        max_common = max(max(common_mask), max(common_bbox))
        ax3.plot([0, max_common], [0, max_common], 'r--', alpha=0.5, label='y=x (equal)')


        if len(common_mask) > 1:
            z = np.polyfit(common_mask, common_bbox, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(common_mask), max(common_mask), 100)
            ax3.plot(x_line, p(x_line), 'g-', alpha=0.7,
                     label=f'Trend: y={z[0]:.2f}x + {z[1]:.1f}')

        ax3.set_xlabel('Voxel Mask Size')
        ax3.set_ylabel('Bounding Box Volume')
        ax3.set_title(f'Per-Neuron Comparison (n={len(common_neurons)} common)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No common neurons found',
                 ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Per-Neuron Comparison')


    ax4 = axes[1, 1]

    box_data = [mask_values, bbox_values]
    bp = ax4.boxplot(box_data, tick_labels=['Voxel Masks', 'Bounding Boxes'],
                     patch_artist=True)

    colors = ['steelblue', 'darkorange']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax4.set_ylabel('Size')
    ax4.set_title('Distribution Comparison (Box Plot)')
    ax4.grid(True, alpha=0.3, axis='y')


    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    else:
        fig.suptitle('Voxel Mask vs Bounding Box Size Comparison', fontsize=14, fontweight='bold')

    plt.tight_layout()


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logging.info(f"Saved comparison plot to {output_path}")

def plot_ratio_distribution(
    mask_sizes: Dict[str, int],
    bbox_sizes: Dict[str, int],
    output_path: str
) -> None:

    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")


    common_neurons = set(mask_sizes.keys()) & set(bbox_sizes.keys())

    if not common_neurons:
        return


    ratios = []
    for name in common_neurons:
        mask_size = mask_sizes[name]
        bbox_size = bbox_sizes[name]
        if mask_size > 0:
            ratio = bbox_size / mask_size
            ratios.append(ratio)

    if not ratios:
        return


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))


    ax1.hist(ratios, bins=30, alpha=0.7, color='teal', edgecolor='black', linewidth=0.5)
    ax1.axvline(np.median(ratios), color='red', linestyle='--', linewidth=2,
                label=f'Median: {np.median(ratios):.2f}')
    ax1.axvline(np.mean(ratios), color='orange', linestyle=':', linewidth=2,
                label=f'Mean: {np.mean(ratios):.2f}')
    ax1.set_xlabel('Bbox Volume / Mask Voxels Ratio')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Size Ratios')
    ax1.legend()
    ax1.grid(True, alpha=0.3)


    log_ratios = np.log10(ratios)
    ax2.hist(log_ratios, bins=30, alpha=0.7, color='teal', edgecolor='black', linewidth=0.5)
    ax2.axvline(np.median(log_ratios), color='red', linestyle='--', linewidth=2,
                label=f'Median: {np.median(log_ratios):.2f}')
    ax2.set_xlabel('log10(Bbox / Mask Ratio)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Log-Scale Ratio Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()


    ratio_output = output_path.replace('.png', '_ratios.png')
    plt.savefig(ratio_output, dpi=150, bbox_inches='tight')
    plt.close()

    logging.info(f"Saved ratio plot to {ratio_output}")


def main():

    parser = argparse.ArgumentParser(
        description="Compare mask bbox sizes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--mask-json', required=True,
                        help="Mask json.")
    parser.add_argument('--bbox-json', required=True,
                        help="Bbox json.")
    parser.add_argument('--output-png', required=True,
                        help="Output png.")
    parser.add_argument('--title',
                        help="Title.")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Verbose.")

    args = parser.parse_args()


    setup_logging(args.verbose)


    if not Path(args.mask_json).exists():
        logging.error(f"Mask JSON not found: {args.mask_json}")
        sys.exit(1)

    if not Path(args.bbox_json).exists():
        logging.error(f"Bbox JSON not found: {args.bbox_json}")
        sys.exit(1)


    mask_sizes = load_mask_sizes(args.mask_json)
    bbox_sizes = load_bbox_sizes(args.bbox_json)

    if not mask_sizes:
        logging.error("No neurons found in mask JSON")
        sys.exit(1)

    if not bbox_sizes:
        logging.error("No neurons found in bbox JSON")
        sys.exit(1)


    mask_stats = compute_statistics(list(mask_sizes.values()), 'Voxel Masks')
    bbox_stats = compute_statistics(list(bbox_sizes.values()), 'Bounding Boxes')


    common_neurons = set(mask_sizes.keys()) & set(bbox_sizes.keys())
    common_stats = None

    if common_neurons:
        ratios = []
        for name in common_neurons:
            if mask_sizes[name] > 0:
                ratios.append(bbox_sizes[name] / mask_sizes[name])

        if ratios:
            common_stats = {
                'common_count': len(common_neurons),
                'mean_ratio': float(np.mean(ratios)),
                'median_ratio': float(np.median(ratios)),
            }


    print_statistics(mask_stats, bbox_stats, common_stats)


    output_base = str(Path(args.output_png).with_suffix(''))
    neuron_csv_path = f"{output_base}_neuron_sizes.csv"
    stats_csv_path = f"{output_base}_statistics.csv"

    export_size_data_csv(mask_sizes, bbox_sizes, neuron_csv_path)
    export_statistics_csv(mask_stats, bbox_stats, common_stats, stats_csv_path)


    try:
        plot_size_comparison(mask_sizes, bbox_sizes, args.output_png, args.title)
        plot_ratio_distribution(mask_sizes, bbox_sizes, args.output_png)
        print(f"Output: {args.output_png}")
        print(f"Output: {neuron_csv_path}")
        print(f"Output: {stats_csv_path}")
    except ImportError as e:
        logging.error(str(e))
        sys.exit(1)

if __name__ == '__main__':
    main()
