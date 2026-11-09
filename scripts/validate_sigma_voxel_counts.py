#!/usr/bin/env python3


import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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


def load_mask_data(json_path: str) -> Dict[str, Tuple[int, np.ndarray]]:

    with open(json_path, 'r') as f:
        mask_data = json.load(f)

    result = {}
    for entry in mask_data:
        name = entry['name']
        coords = entry['mask_coordinates']
        voxel_count = len(coords)

        if voxel_count == 0:
            continue


        xyz_coords = np.array([[c[2], c[1], c[0]] for c in coords])
        centroid = xyz_coords.mean(axis=0)

        result[name] = (voxel_count, centroid)

    logging.debug(f"Loaded {len(result)} neuron masks from {json_path}")
    return result

def load_xlsx_sheets(xlsx_path: str) -> Dict[str, pd.DataFrame]:

    sheets = pd.read_excel(xlsx_path, sheet_name=None)
    logging.info(f"Loaded {len(sheets)} sheets from {xlsx_path}: {list(sheets.keys())}")
    return sheets

def load_sigma_values(
    sheets: Dict[str, pd.DataFrame],
    sample_id: str
) -> Dict[str, np.ndarray]:

    sigma_names = [f"sigma({i})" for i in range(1, 7)]


    for sname in sigma_names:
        if sname not in sheets:
            return {}
        if sample_id not in sheets[sname].columns:
            return {}

    neuron_ids = sheets["sigma(1)"]["neuron_id"]
    result = {}

    for idx, neuron_name in enumerate(neuron_ids):
        sigma_vals = []
        all_valid = True

        for sname in sigma_names:
            val = sheets[sname].loc[idx, sample_id]
            if pd.isna(val):
                all_valid = False
                break
            sigma_vals.append(float(val))

        if all_valid:
            result[neuron_name] = np.array(sigma_vals)

    return result

def discover_samples(
    sheets: Dict[str, pd.DataFrame],
    mask_dir: str
) -> List[Tuple[str, str]]:

    mask_dir = Path(mask_dir)


    xlsx_samples = set()
    if "sigma(1)" in sheets:
        xlsx_samples = set(
            c for c in sheets["sigma(1)"].columns if c != "neuron_id"
        )


    mask_files = sorted(mask_dir.glob("*_mask_coords.json"))
    mask_samples = {}
    for mask_path in mask_files:
        sample_id = mask_path.stem.replace("_mask_coords", "")
        mask_samples[sample_id] = str(mask_path)


    common = sorted(xlsx_samples & set(mask_samples.keys()))

    pairs = [(sid, mask_samples[sid]) for sid in common]
    logging.info(
        f"Found {len(pairs)} samples in both xlsx ({len(xlsx_samples)} total) "
        f"and mask dir ({len(mask_samples)} total)"
    )

    return pairs


def build_covariance_matrix(sigma: np.ndarray) -> np.ndarray:

    s1, s2, s3, s4, s5, s6 = sigma
    return np.array([
        [s1, s2, s3],
        [s2, s4, s5],
        [s3, s5, s6]
    ])

def count_ellipsoid_voxels(
    centroid: np.ndarray,
    sigma: np.ndarray,
    threshold: float
) -> Optional[int]:

    cov = build_covariance_matrix(sigma)


    try:
        eigenvalues = np.linalg.eigvalsh(cov)
    except np.linalg.LinAlgError:
        return None

    if np.any(eigenvalues <= 0):
        return None


    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return None


    radii = np.sqrt(eigenvalues) * threshold
    max_radius = np.max(radii)


    x_min = int(np.floor(centroid[0] - max_radius))
    x_max = int(np.ceil(centroid[0] + max_radius)) + 1
    y_min = int(np.floor(centroid[1] - max_radius))
    y_max = int(np.ceil(centroid[1] + max_radius)) + 1
    z_min = int(np.floor(centroid[2] - max_radius))
    z_max = int(np.ceil(centroid[2] + max_radius)) + 1


    xs = np.arange(x_min, x_max)
    ys = np.arange(y_min, y_max)
    zs = np.arange(z_min, z_max)


    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing='ij')
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


    diff = points - centroid[np.newaxis, :]

    mahal_sq = np.sum(diff @ cov_inv * diff, axis=1)


    count = int(np.sum(mahal_sq <= threshold ** 2))

    return count


def validate_all_samples(
    sheets: Dict[str, pd.DataFrame],
    mask_dir: str,
    threshold: float,
    verbose: bool = False
) -> pd.DataFrame:

    sample_pairs = discover_samples(sheets, mask_dir)

    if not sample_pairs:
        logging.error("No matching samples found between xlsx and mask directory")
        return pd.DataFrame()

    rows = []
    total_matched = 0
    total_skipped_sigma = 0
    total_skipped_invalid = 0

    for sample_id, json_path in sample_pairs:
        mask_data = load_mask_data(json_path)
        sigma_data = load_sigma_values(sheets, sample_id)


        common_neurons = set(mask_data.keys()) & set(sigma_data.keys())
        sample_matched = 0
        sample_skipped = 0

        for neuron_name in sorted(common_neurons):
            mask_count, centroid = mask_data[neuron_name]
            sigma = sigma_data[neuron_name]

            sigma_count = count_ellipsoid_voxels(centroid, sigma, threshold)

            if sigma_count is None:
                sample_skipped += 1
                total_skipped_invalid += 1
                continue

            ratio = sigma_count / mask_count if mask_count > 0 else np.nan

            rows.append({
                'sample_id': sample_id,
                'neuron_name': neuron_name,
                'mask_count': mask_count,
                'sigma_count': sigma_count,
                'ratio': ratio,
            })

            sample_matched += 1

        total_matched += sample_matched
        total_skipped_sigma += len(mask_data) - len(common_neurons)
        total_skipped_invalid += 0

        if verbose:
            logging.debug(f'{sample_id}: matched {sample_matched}, no-sigma {len(mask_data) - len(common_neurons)}, invalid-sigma {sample_skipped}')

    return pd.DataFrame(rows)


def compute_statistics(values: List, name: str) -> Dict:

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

def print_statistics(df: pd.DataFrame, threshold: float):

    print("\n" + "=" * 70)
    print(f"Sigma Voxel Count Validation (threshold={threshold})")
    print("=" * 70)

    mask_stats = compute_statistics(df['mask_count'].tolist(), 'Mask Voxels')
    sigma_stats = compute_statistics(df['sigma_count'].tolist(), 'Sigma Ellipsoid')

    print(f"\nTotal neuron-sample pairs: {len(df)}")
    print(f"Unique samples: {df['sample_id'].nunique()}")
    print(f"Unique neurons: {df['neuron_name'].nunique()}")

    print("\nMask Voxel Counts:")
    print(f"  Min:     {mask_stats['min']}")
    print(f"  Max:     {mask_stats['max']}")
    print(f"  Mean:    {mask_stats['mean']:.1f}")
    print(f"  Median:  {mask_stats['median']:.1f}")
    print(f"  Std:     {mask_stats['std']:.1f}")
    print(f"  Q25-Q75: {mask_stats['q25']:.1f} - {mask_stats['q75']:.1f}")

    print("\nSigma Ellipsoid Voxel Counts:")
    print(f"  Min:     {sigma_stats['min']}")
    print(f"  Max:     {sigma_stats['max']}")
    print(f"  Mean:    {sigma_stats['mean']:.1f}")
    print(f"  Median:  {sigma_stats['median']:.1f}")
    print(f"  Std:     {sigma_stats['std']:.1f}")
    print(f"  Q25-Q75: {sigma_stats['q25']:.1f} - {sigma_stats['q75']:.1f}")


    valid_ratios = df['ratio'].dropna()
    if len(valid_ratios) > 0:
        print("\nRatio (sigma_count / mask_count):")
        print(f"  Mean:    {valid_ratios.mean():.3f}")
        print(f"  Median:  {valid_ratios.median():.3f}")
        print(f"  Std:     {valid_ratios.std():.3f}")
        print(f"  Q25-Q75: {valid_ratios.quantile(0.25):.3f} - {valid_ratios.quantile(0.75):.3f}")

    print("=" * 70 + "\n")

    return mask_stats, sigma_stats


def export_neuron_csv(df: pd.DataFrame, output_path: str):

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, float_format='%.4f')
    logging.info(f"Exported neuron data to {output_path}")

def export_statistics_csv(
    mask_stats: Dict,
    sigma_stats: Dict,
    df: pd.DataFrame,
    output_path: str
):

    rows = []

    metrics = ['count', 'min', 'max', 'mean', 'median', 'std', 'q25', 'q75']
    for metric in metrics:
        rows.append({
            'metric': metric,
            'mask_value': mask_stats[metric],
            'sigma_value': sigma_stats[metric],
        })


    valid_ratios = df['ratio'].dropna()
    if len(valid_ratios) > 0:
        rows.append({'metric': 'ratio_mean', 'mask_value': '', 'sigma_value': valid_ratios.mean()})
        rows.append({'metric': 'ratio_median', 'mask_value': '', 'sigma_value': valid_ratios.median()})
        rows.append({'metric': 'ratio_std', 'mask_value': '', 'sigma_value': valid_ratios.std()})

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'mask_value', 'sigma_value'])
        writer.writeheader()
        writer.writerows(rows)

    logging.info(f"Exported statistics to {output_path}")


def plot_size_comparison(
    df: pd.DataFrame,
    output_path: str,
    threshold: float
):

    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    mask_values = df['mask_count'].values
    sigma_values = df['sigma_count'].values

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))


    ax1 = axes[0, 0]

    all_values = np.concatenate([mask_values, sigma_values])
    max_val = np.max(all_values)
    bins = np.linspace(0, max_val, 50)

    ax1.hist(mask_values, bins=bins, alpha=0.6,
             label=f'Mask Voxels (n={len(mask_values)})',
             color='steelblue', edgecolor='black', linewidth=0.5)
    ax1.hist(sigma_values, bins=bins, alpha=0.6,
             label=f'Sigma Ellipsoid (n={len(sigma_values)})',
             color='darkorange', edgecolor='black', linewidth=0.5)

    ax1.set_xlabel('Voxel Count')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Voxel Count Distributions')
    ax1.legend()
    ax1.grid(True, alpha=0.3)


    ax2 = axes[0, 1]

    min_positive = max(1, np.min(all_values[all_values > 0]))
    log_bins = np.logspace(np.log10(min_positive), np.log10(max_val), 50)

    ax2.hist(mask_values, bins=log_bins, alpha=0.6, label='Mask Voxels',
             color='steelblue', edgecolor='black', linewidth=0.5)
    ax2.hist(sigma_values, bins=log_bins, alpha=0.6, label='Sigma Ellipsoid',
             color='darkorange', edgecolor='black', linewidth=0.5)

    ax2.set_xscale('log')
    ax2.set_xlabel('Voxel Count (log scale)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Voxel Count Distributions (Log Scale)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)


    ax3 = axes[1, 0]

    ax3.scatter(mask_values, sigma_values, alpha=0.4, s=20,
                edgecolor='black', linewidth=0.3)


    max_common = max(np.max(mask_values), np.max(sigma_values))
    ax3.plot([0, max_common], [0, max_common], 'r--', alpha=0.5, label='y=x (equal)')


    if len(mask_values) > 1:
        z = np.polyfit(mask_values, sigma_values, 1)
        p = np.poly1d(z)
        x_line = np.linspace(np.min(mask_values), np.max(mask_values), 100)
        ax3.plot(x_line, p(x_line), 'g-', alpha=0.7,
                 label=f'Trend: y={z[0]:.2f}x + {z[1]:.1f}')

    ax3.set_xlabel('Mask Voxel Count')
    ax3.set_ylabel('Sigma Ellipsoid Voxel Count')
    ax3.set_title(f'Per-Neuron Comparison (n={len(mask_values)})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)


    ax4 = axes[1, 1]

    bp = ax4.boxplot([mask_values, sigma_values],
                     tick_labels=['Mask Voxels', 'Sigma Ellipsoid'],
                     patch_artist=True)

    colors = ['steelblue', 'darkorange']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax4.set_ylabel('Voxel Count')
    ax4.set_title('Distribution Comparison (Box Plot)')
    ax4.grid(True, alpha=0.3, axis='y')


    fig.suptitle(
        f'Mask vs Sigma Ellipsoid Voxel Counts (threshold={threshold})',
        fontsize=14, fontweight='bold'
    )

    plt.tight_layout()

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logging.info(f"Saved comparison plot to {output_path}")

def plot_ratio_distribution(df: pd.DataFrame, output_path: str):

    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    valid_ratios = df['ratio'].dropna().values
    if len(valid_ratios) == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))


    ax1.hist(valid_ratios, bins=30, alpha=0.7, color='teal',
             edgecolor='black', linewidth=0.5)
    ax1.axvline(np.median(valid_ratios), color='red', linestyle='--', linewidth=2,
                label=f'Median: {np.median(valid_ratios):.2f}')
    ax1.axvline(np.mean(valid_ratios), color='orange', linestyle=':', linewidth=2,
                label=f'Mean: {np.mean(valid_ratios):.2f}')
    ax1.axvline(1.0, color='black', linestyle='-', linewidth=1, alpha=0.5,
                label='Ratio = 1.0')
    ax1.set_xlabel('Sigma Count / Mask Count')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Voxel Count Ratios')
    ax1.legend()
    ax1.grid(True, alpha=0.3)


    positive_ratios = valid_ratios[valid_ratios > 0]
    if len(positive_ratios) > 0:
        log_ratios = np.log10(positive_ratios)
        ax2.hist(log_ratios, bins=30, alpha=0.7, color='teal',
                 edgecolor='black', linewidth=0.5)
        ax2.axvline(np.median(log_ratios), color='red', linestyle='--', linewidth=2,
                    label=f'Median: {np.median(log_ratios):.2f}')
        ax2.axvline(0.0, color='black', linestyle='-', linewidth=1, alpha=0.5,
                    label='log10(1.0) = 0')
        ax2.set_xlabel('log10(Sigma Count / Mask Count)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Log-Scale Ratio Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No positive ratios', ha='center', va='center',
                 transform=ax2.transAxes)

    plt.tight_layout()


    ratio_output = output_path.replace('.png', '_ratios.png')
    output_dir = Path(ratio_output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(ratio_output, dpi=150, bbox_inches='tight')
    plt.close()

    logging.info(f"Saved ratio plot to {ratio_output}")


def main():

    parser = argparse.ArgumentParser(
        description="Validate sigma voxel counts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--xlsx', required=True,
                        help="Xlsx.")
    parser.add_argument('--mask-dir', required=True,
                        help="Mask dir.")
    parser.add_argument('--output-png', required=True,
                        help="Output png.")
    parser.add_argument('--threshold', type=float, default=2.0,
                        help="Threshold.")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Verbose.")

    args = parser.parse_args()


    setup_logging(args.verbose)


    if not Path(args.xlsx).exists():
        logging.error(f"xlsx file not found: {args.xlsx}")
        sys.exit(1)

    if not Path(args.mask_dir).is_dir():
        logging.error(f"Mask directory not found: {args.mask_dir}")
        sys.exit(1)


    print(f"Loading xlsx: {args.xlsx}")
    sheets = load_xlsx_sheets(args.xlsx)


    print(f"\nValidating sigma voxel counts (threshold={args.threshold})...")
    df = validate_all_samples(sheets, args.mask_dir, args.threshold, args.verbose)

    if df.empty:
        logging.error("No valid neuron-sample pairs found")
        sys.exit(1)


    mask_stats, sigma_stats = print_statistics(df, args.threshold)


    output_base = str(Path(args.output_png).with_suffix(''))
    neuron_csv_path = f"{output_base}_neuron_data.csv"
    stats_csv_path = f"{output_base}_statistics.csv"

    export_neuron_csv(df, neuron_csv_path)
    export_statistics_csv(mask_stats, sigma_stats, df, stats_csv_path)


    try:
        plot_size_comparison(df, args.output_png, args.threshold)
        plot_ratio_distribution(df, args.output_png)

        print(f"Output: {args.output_png}")
        print(f"Output: {args.output_png.replace('.png', '_ratios.png')}")
        print(f"Output: {neuron_csv_path}")
        print(f"Output: {stats_csv_path}")
    except ImportError as e:
        logging.error(str(e))
        sys.exit(1)

if __name__ == '__main__':
    main()
