#!/usr/bin/env python3


import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

DEFAULT_ATANASDB_ROOT = os.environ.get(
    'ATANASDB_ROOT', 'Inputs/AtanasDB/000776'
)


try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False


def setup_logging(verbose: bool = False):

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def read_atanasdb_xlsx(xlsx_path: str) -> Dict[str, pd.DataFrame]:

    logging.info(f"Reading xlsx: {xlsx_path}")

    sheets = {}
    xls = pd.ExcelFile(xlsx_path)

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name)


        first_col = df.columns[0]
        df = df.rename(columns={first_col: 'neuron_id'})


        df['neuron_id'] = df['neuron_id'].astype(str)
        df = df.set_index('neuron_id')

        sheets[sheet_name] = df
        logging.debug(f"  Loaded sheet '{sheet_name}': {df.shape}")

    logging.info(f"Loaded {len(sheets)} sheets from xlsx")
    return sheets

def get_sample_ids(sheets_dict: Dict[str, pd.DataFrame]) -> List[str]:


    first_sheet = list(sheets_dict.values())[0]
    return list(first_sheet.columns)

def get_neurons_with_data(
    sheets_dict: Dict[str, pd.DataFrame],
    sample_id: str,
    filter_named: bool = True
) -> List[str]:

    x_df = sheets_dict['x_pca']
    y_df = sheets_dict['y_pca']
    z_df = sheets_dict['z_pca']

    neurons_with_data = []

    for neuron_id in x_df.index:
        x = x_df.loc[neuron_id, sample_id]
        y = y_df.loc[neuron_id, sample_id]
        z = z_df.loc[neuron_id, sample_id]


        if pd.notna(x) and pd.notna(y) and pd.notna(z):

            if filter_named:
                import re
                if re.search(r'[A-Za-z]', str(neuron_id)):
                    neurons_with_data.append(neuron_id)
            else:
                neurons_with_data.append(neuron_id)

    return neurons_with_data


def _check_image_dependencies():

    missing = []
    if not HAS_H5PY:
        missing.append('h5py')
    if not HAS_TIFFFILE:
        missing.append('tifffile')

    if missing:
        raise ImportError(
            f"Image extraction requires: {', '.join(missing)}. "
            f"Install with: pip install {' '.join(missing)}"
        )

def construct_nwb_path(atanasdb_root: str, sample_id: str) -> str:

    import re

    match = re.match(r'sub-(\d{4})-(\d{2})-(\d{2})-\d+-\w+', sample_id)
    if not match:
        raise ValueError(f"Invalid sample ID format: {sample_id}")

    year, month, day = match.groups()
    date_str = f"{year}{month}{day}"

    nwb_filename = f"{sample_id}_ses-{date_str}_behavior+image+ophys.nwb"
    return str(Path(atanasdb_root) / sample_id / nwb_filename)

def normalize_to_uint16(data: np.ndarray) -> np.ndarray:

    if data.max() == 0:
        return np.zeros(data.shape, dtype=np.uint16)

    data_normalized = (data.astype(np.float64) / data.max() * 65535).astype(np.uint16)
    return data_normalized

def get_nwb_image_dimensions(nwb_path: str) -> Tuple[int, int, int]:

    if not HAS_H5PY:
        raise ImportError("h5py is required for reading NWB dimensions")

    with h5py.File(nwb_path, 'r') as f:
        if 'acquisition/NeuroPALImageRaw/data' not in f:
            raise ValueError(f"NeuroPALImageRaw/data not found in {nwb_path}")

        shape = f['acquisition/NeuroPALImageRaw/data'].shape

        return (shape[2], shape[1], shape[0])


def export_centers_json(
    sheets_dict: Dict[str, pd.DataFrame],
    sample_id: str,
    output_path: str,
    filter_named: bool = True
) -> int:

    x_df = sheets_dict['x_pca']
    y_df = sheets_dict['y_pca']
    z_df = sheets_dict['z_pca']

    json_list = []

    for neuron_id in x_df.index:
        x = x_df.loc[neuron_id, sample_id]
        y = y_df.loc[neuron_id, sample_id]
        z = z_df.loc[neuron_id, sample_id]


        if pd.isna(x) or pd.isna(y) or pd.isna(z):
            continue


        if filter_named:
            import re
            if not re.search(r'[A-Za-z]', str(neuron_id)):
                continue

        json_list.append({
            "name": str(neuron_id),
            "bounds": [float(z), float(y), float(x)]
        })


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(json_list, f, indent=4)

    logging.info(f"Exported {len(json_list)} neurons to {output_path}")
    return len(json_list)

def export_all_samples_json(
    sheets_dict: Dict[str, pd.DataFrame],
    output_dir: str,
    filter_named: bool = True
) -> Dict[str, int]:

    sample_ids = get_sample_ids(sheets_dict)
    results = {}

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for sample_id in sample_ids:
        json_file = output_path / f"{sample_id}.json"
        count = export_centers_json(sheets_dict, sample_id, str(json_file), filter_named)
        results[sample_id] = count

    return results


def compute_ellipsoid_bounding_box(
    center: Tuple[float, float, float],
    sigma_params: np.ndarray,
    image_bounds: Tuple[int, int, int] = (128, 256, 512)
) -> Tuple[Optional[Tuple[List[int], List[int]]], Optional[str]]:

    z_center, y_center, x_center = center
    max_z, max_y, max_x = image_bounds


    if np.any(np.isnan(sigma_params)) or np.any(np.isinf(sigma_params)):
        logging.debug(f"Invalid sigma values at {center}: NaN or Inf detected")
        return (None, "nan_inf_sigma")


    sigma1, sigma2, sigma3, sigma4, sigma5, sigma6 = sigma_params
    Sigma = np.array([
        [sigma1, sigma2, sigma3],
        [sigma2, sigma4, sigma5],
        [sigma3, sigma5, sigma6]
    ])


    try:
        det = np.linalg.det(Sigma)
        if det <= 0:
            logging.debug(f"Non-positive-definite matrix at {center}: det={det:.6f}")
            return (None, "non_positive_det")
    except np.linalg.LinAlgError:
        logging.debug(f"Determinant calculation failed at {center}")
        return (None, "det_calculation_failed")


    try:
        _ = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        logging.debug(f"Singular matrix at {center}")
        return (None, "singular_matrix")


    try:
        eigenvalues, _ = np.linalg.eigh(Sigma)
    except np.linalg.LinAlgError:
        logging.debug(f"Eigenvalue decomposition failed at {center}")
        return (None, "eigenvalue_decomp_failed")

    if np.any(eigenvalues <= 0):
        logging.debug(f"Negative eigenvalue at {center}: {eigenvalues}")
        return (None, "negative_eigenvalue")


    radii = np.sqrt(eigenvalues)
    max_radius = np.max(radii)


    z_min = max(int(z_center - max_radius), 0)
    z_max = min(int(z_center + max_radius) + 1, max_z)
    y_min = max(int(y_center - max_radius), 0)
    y_max = min(int(y_center + max_radius) + 1, max_y)
    x_min = max(int(x_center - max_radius), 0)
    x_max = min(int(x_center + max_radius) + 1, max_x)


    if z_min >= z_max or y_min >= y_max or x_min >= x_max:
        logging.debug(f"Invalid bounds at {center}: empty bounding box")
        return (None, "empty_bbox")

    return (([z_min, y_min, x_min], [z_max, y_max, x_max]), None)

def export_bbox_json(
    sheets_dict: Dict[str, pd.DataFrame],
    sample_id: str,
    output_path: str,
    filter_named: bool = True,
    image_bounds: Tuple[int, int, int] = (128, 256, 512)
) -> Tuple[int, Dict[str, int]]:

    import re

    x_df = sheets_dict['x_pca']
    y_df = sheets_dict['y_pca']
    z_df = sheets_dict['z_pca']


    sigma_sheets = ['sigma(1)', 'sigma(2)', 'sigma(3)', 'sigma(4)', 'sigma(5)', 'sigma(6)']

    json_list = []
    failure_counts = {
        'missing_coords': 0,
        'missing_sigma': 0,
        'nan_inf_sigma': 0,
        'non_positive_det': 0,
        'singular_matrix': 0,
        'det_calculation_failed': 0,
        'eigenvalue_decomp_failed': 0,
        'negative_eigenvalue': 0,
        'empty_bbox': 0,
    }

    for neuron_id in x_df.index:

        if filter_named:
            if not re.search(r'[A-Za-z]', str(neuron_id)):
                continue


        x = x_df.loc[neuron_id, sample_id]
        y = y_df.loc[neuron_id, sample_id]
        z = z_df.loc[neuron_id, sample_id]


        if pd.isna(x) or pd.isna(y) or pd.isna(z):
            failure_counts['missing_coords'] += 1
            continue


        try:
            sigma_params = np.array([
                sheets_dict[sheet].loc[neuron_id, sample_id]
                for sheet in sigma_sheets
            ])
        except KeyError:
            failure_counts['missing_sigma'] += 1
            continue


        if np.any(pd.isna(sigma_params)):
            failure_counts['missing_sigma'] += 1
            continue


        center = (float(z), float(y), float(x))
        bounds, failure_reason = compute_ellipsoid_bounding_box(
            center, sigma_params, image_bounds
        )

        if bounds is None:
            failure_counts[failure_reason] += 1
            continue

        min_bounds, max_bounds = bounds

        json_list.append({
            "name": str(neuron_id),
            "bounds": [min_bounds, max_bounds]
        })


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(json_list, f, indent=4)

    logging.info(f"Exported {len(json_list)} bboxes to {output_path}")
    return len(json_list), failure_counts

def bbox_from_centers_json(
    sheets_dict: Dict[str, pd.DataFrame],
    centers_json_path: str,
    output_path: str,
    sample_id: str,
    image_bounds: Tuple[int, int, int] = (128, 256, 512)
) -> Tuple[int, Dict[str, int]]:


    with open(centers_json_path, 'r') as f:
        centers = json.load(f)

    sigma_sheets = ['sigma(1)', 'sigma(2)', 'sigma(3)', 'sigma(4)', 'sigma(5)', 'sigma(6)']

    json_list = []
    failure_counts = {
        'neuron_not_found': 0,
        'missing_sigma': 0,
        'nan_inf_sigma': 0,
        'non_positive_det': 0,
        'singular_matrix': 0,
        'det_calculation_failed': 0,
        'eigenvalue_decomp_failed': 0,
        'negative_eigenvalue': 0,
        'empty_bbox': 0,
    }

    for entry in centers:
        neuron_id = str(entry['name'])
        center_coords = entry['bounds']


        if neuron_id not in sheets_dict['x_pca'].index:
            failure_counts['neuron_not_found'] += 1
            continue


        try:
            sigma_params = np.array([
                sheets_dict[sheet].loc[neuron_id, sample_id]
                for sheet in sigma_sheets
            ])
        except KeyError:
            failure_counts['missing_sigma'] += 1
            continue


        if np.any(pd.isna(sigma_params)):
            failure_counts['missing_sigma'] += 1
            continue


        z_center, y_center, x_center = center_coords
        center = (float(z_center), float(y_center), float(x_center))


        bounds, failure_reason = compute_ellipsoid_bounding_box(
            center, sigma_params, image_bounds
        )

        if bounds is None:
            failure_counts[failure_reason] += 1
            continue

        min_bounds, max_bounds = bounds

        json_list.append({
            "name": neuron_id,
            "bounds": [min_bounds, max_bounds]
        })


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(json_list, f, indent=4)

    logging.info(f"Generated {len(json_list)} bboxes from {len(centers)} centers")
    return len(json_list), failure_counts

def print_bbox_summary(
    total_input: int,
    success_count: int,
    failure_counts: Dict[str, int]
) -> None:

    print("\n" + "="*60)
    print("Bounding Box Generation Summary")
    print("="*60)
    print(f"  Total input:      {total_input}")
    print(f"  Successful:       {success_count}")
    print(f"  Failed:           {total_input - success_count}")

    if total_input > 0:
        success_rate = 100 * success_count / total_input
        print(f"  Success rate:     {success_rate:.1f}%")


    total_failures = sum(failure_counts.values())
    if total_failures > 0:
        print("\nFailure Breakdown:")
        for reason, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            if count > 0:
                pct = 100 * count / total_input if total_input > 0 else 0
                print(f"  {reason:25s}: {count:5d} ({pct:5.1f}%)")

    print("="*60 + "\n")


def extract_tiff_from_nwb(
    nwb_path: str,
    output_dir: str,
    sample_id: str,
    format: str = 'merged'
) -> Dict[str, str]:

    _check_image_dependencies()

    output_paths = {}
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logging.info(f"Reading NWB file: {nwb_path}")

    with h5py.File(nwb_path, 'r') as f:

        if 'acquisition/NeuroPALImageRaw/data' not in f:
            raise ValueError(f"NeuroPALImageRaw/data not found in {nwb_path}")

        data = f['acquisition/NeuroPALImageRaw/data'][:]
        logging.info(f"Loaded data shape: {data.shape}, dtype: {data.dtype}")


        if 'general/optophysiology/NeuroPALImVol/grid_spacing' in f:
            grid_spacing = f['general/optophysiology/NeuroPALImVol/grid_spacing'][:]
            logging.info(f"Grid spacing: {grid_spacing} um")

    num_channels = data.shape[-1]
    logging.info(f"Number of channels: {num_channels}")


    if format in ('separate', 'both'):
        for ch in range(num_channels):
            channel_data = data[:, :, :, ch]
            channel_normalized = normalize_to_uint16(channel_data)


            channel_normalized = np.transpose(channel_normalized, (2, 1, 0))

            output_file = output_path / f"{sample_id}_ch{ch}.tiff"
            tifffile.imwrite(str(output_file), channel_normalized)
            output_paths[f'ch{ch}'] = str(output_file)
            logging.info(f"Exported channel {ch} to {output_file}")


    if format in ('merged', 'both'):

        channels_normalized = []
        for ch in range(num_channels):
            channel_data = data[:, :, :, ch]
            channels_normalized.append(normalize_to_uint16(channel_data))


        merged_data = np.stack(channels_normalized, axis=-1)

        merged_data = np.transpose(merged_data, (2, 1, 0, 3))

        output_file = output_path / f"{sample_id}.tiff"
        tifffile.imwrite(str(output_file), merged_data, photometric='rgb')
        output_paths['merged'] = str(output_file)
        logging.info(f"Exported merged TIFF to {output_file}")

    return output_paths

def extract_all_images(
    sheets_dict: Dict[str, pd.DataFrame],
    atanasdb_root: str,
    output_dir: str,
    format: str = 'merged'
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str]]:

    _check_image_dependencies()

    sample_ids = get_sample_ids(sheets_dict)
    results = {}
    errors = {}

    logging.info(f"Extracting images for {len(sample_ids)} samples...")

    for i, sample_id in enumerate(sample_ids, 1):
        logging.info(f"Processing {i}/{len(sample_ids)}: {sample_id}")

        try:
            nwb_path = construct_nwb_path(atanasdb_root, sample_id)

            if not Path(nwb_path).exists():
                errors[sample_id] = "NWB file not found"
                continue

            output_paths = extract_tiff_from_nwb(
                nwb_path, output_dir, sample_id, format
            )
            results[sample_id] = output_paths

        except Exception as e:
            logging.error(f"Failed to extract {sample_id}: {e}")
            errors[sample_id] = str(e)

    return results, errors

def print_extraction_summary(
    results: Dict[str, Dict[str, str]],
    errors: Dict[str, str]
) -> None:

    print("\n" + "="*60)
    print("TIFF Extraction Summary")
    print("="*60)
    print(f"  Successful: {len(results)}")
    print(f"  Failed:     {len(errors)}")

    if errors:
        print("\nFailures:")
        for sample_id, error in list(errors.items())[:10]:
            print(f"  {sample_id}: {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")

    print("="*60 + "\n")


def compute_statistics(sheets_dict: Dict[str, pd.DataFrame]) -> Dict:

    x_df = sheets_dict['x_pca']
    sample_ids = get_sample_ids(sheets_dict)

    stats = {
        'num_sheets': len(sheets_dict),
        'sheet_names': list(sheets_dict.keys()),
        'num_samples': len(sample_ids),
        'num_rows': len(x_df),
        'samples': {}
    }


    total_neurons = 0
    total_named = 0

    for sample_id in sample_ids:
        neurons = get_neurons_with_data(sheets_dict, sample_id, filter_named=False)
        named_neurons = get_neurons_with_data(sheets_dict, sample_id, filter_named=True)

        stats['samples'][sample_id] = {
            'total_neurons': len(neurons),
            'named_neurons': len(named_neurons)
        }

        total_neurons += len(neurons)
        total_named += len(named_neurons)

    stats['avg_neurons_per_sample'] = total_neurons / len(sample_ids) if sample_ids else 0
    stats['avg_named_per_sample'] = total_named / len(sample_ids) if sample_ids else 0


    all_x = x_df.values.flatten()
    all_x = all_x[~np.isnan(all_x.astype(float))]

    stats['x_range'] = {
        'min': float(np.min(all_x)),
        'max': float(np.max(all_x)),
        'mean': float(np.mean(all_x))
    }

    return stats

def print_statistics(stats: Dict) -> None:

    print("\n" + "="*60)
    print("AtanasDB Data Statistics")
    print("="*60)

    print(f"\nSheets: {stats['num_sheets']}")
    print(f"  Names: {', '.join(stats['sheet_names'])}")

    print(f"\nSamples: {stats['num_samples']}")
    print(f"Total rows: {stats['num_rows']}")

    print(f"\nNeurons per sample:")
    print(f"  Average total: {stats['avg_neurons_per_sample']:.1f}")
    print(f"  Average named: {stats['avg_named_per_sample']:.1f}")

    print(f"\nX coordinate range:")
    print(f"  Min: {stats['x_range']['min']:.2f}")
    print(f"  Max: {stats['x_range']['max']:.2f}")
    print(f"  Mean: {stats['x_range']['mean']:.2f}")

    print("\nPer-sample breakdown (first 5):")
    for i, (sample_id, sample_stats) in enumerate(stats['samples'].items()):
        if i >= 5:
            print(f"  ... and {len(stats['samples']) - 5} more samples")
            break
        print(f"  {sample_id}: {sample_stats['named_neurons']} named / {sample_stats['total_neurons']} total")

    print("="*60 + "\n")


def cmd_convert(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)

    if args.sample_id:

        sample_ids = get_sample_ids(sheets)
        if args.sample_id not in sample_ids:
            logging.error(f"Sample '{args.sample_id}' not found. Available samples:")
            for sid in sample_ids[:5]:
                logging.error(f"  {sid}")
            logging.error(f"  ... ({len(sample_ids)} total)")
            sys.exit(1)

        output_path = Path(args.output_dir) / f"{args.sample_id}.json"
        count = export_centers_json(
            sheets,
            args.sample_id,
            str(output_path),
            filter_named=not args.include_all
        )
        print(f"Exported {count} neurons to {output_path}")
    else:

        results = export_all_samples_json(
            sheets,
            args.output_dir,
            filter_named=not args.include_all
        )
        total = sum(results.values())
        print(f"Exported {len(results)} samples ({total} total neurons) to {args.output_dir}")

def cmd_list_samples(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)
    sample_ids = get_sample_ids(sheets)

    print(f"\nAvailable samples ({len(sample_ids)}):\n")
    for i, sample_id in enumerate(sample_ids, 1):
        print(f"  {i:2d}. {sample_id}")
    print()

def cmd_list_neurons(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)

    sample_ids = get_sample_ids(sheets)
    if args.sample_id not in sample_ids:
        logging.error(f"Sample '{args.sample_id}' not found.")
        sys.exit(1)

    neurons = get_neurons_with_data(
        sheets,
        args.sample_id,
        filter_named=not args.include_all
    )

    filter_desc = "all" if args.include_all else "named"
    print(f"\nNeurons with data in {args.sample_id} ({filter_desc}): {len(neurons)}\n")

    for i, neuron_id in enumerate(neurons, 1):

        x = sheets['x_pca'].loc[neuron_id, args.sample_id]
        y = sheets['y_pca'].loc[neuron_id, args.sample_id]
        z = sheets['z_pca'].loc[neuron_id, args.sample_id]
        print(f"  {i:3d}. {neuron_id:12s}  x={x:7.2f}  y={y:7.2f}  z={z:7.2f}")
    print()

def cmd_stats(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)
    stats = compute_statistics(sheets)
    print_statistics(stats)

    if args.output_json:
        with open(args.output_json, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics saved to {args.output_json}")

def cmd_bbox(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)

    sample_ids = get_sample_ids(sheets)
    if args.sample_id not in sample_ids:
        logging.error(f"Sample '{args.sample_id}' not found. Available samples:")
        for sid in sample_ids[:5]:
            logging.error(f"  {sid}")
        logging.error(f"  ... ({len(sample_ids)} total)")
        sys.exit(1)


    if args.image_bounds:
        image_bounds = tuple(map(int, args.image_bounds.split(',')))
        logging.info(f"Using specified image bounds: {image_bounds}")
    else:

        try:
            nwb_path = construct_nwb_path(args.atanasdb_root, args.sample_id)
            if Path(nwb_path).exists():
                image_bounds = get_nwb_image_dimensions(nwb_path)
                logging.info(f"Auto-detected image bounds from NWB: {image_bounds} (Z, Y, X)")
            else:
                logging.error(f"NWB file not found for auto-detection: {nwb_path}")
                logging.error("Please specify --image-bounds manually or provide correct --atanasdb-root")
                sys.exit(1)
        except Exception as e:
            logging.error(f"Failed to auto-detect image bounds: {e}")
            logging.error("Please specify --image-bounds manually")
            sys.exit(1)

    output_path = Path(args.output_dir) / f"{args.sample_id}_bbox.json"
    success_count, failure_counts = export_bbox_json(
        sheets,
        args.sample_id,
        str(output_path),
        filter_named=not args.include_all,
        image_bounds=image_bounds
    )


    neurons = get_neurons_with_data(sheets, args.sample_id, filter_named=not args.include_all)
    print_bbox_summary(len(neurons), success_count, failure_counts)
    print(f"Output: {output_path}")

def cmd_bbox_from_centers(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)


    sample_ids = get_sample_ids(sheets)
    if args.sample_id not in sample_ids:
        logging.error(f"Sample '{args.sample_id}' not found.")
        sys.exit(1)


    centers_path = Path(args.centers_json)
    if not centers_path.exists():
        logging.error(f"Centers JSON not found: {args.centers_json}")
        sys.exit(1)


    if args.image_bounds:
        image_bounds = tuple(map(int, args.image_bounds.split(',')))
        logging.info(f"Using specified image bounds: {image_bounds}")
    else:

        try:
            nwb_path = construct_nwb_path(args.atanasdb_root, args.sample_id)
            if Path(nwb_path).exists():
                image_bounds = get_nwb_image_dimensions(nwb_path)
                logging.info(f"Auto-detected image bounds from NWB: {image_bounds} (Z, Y, X)")
            else:
                logging.error(f"NWB file not found for auto-detection: {nwb_path}")
                logging.error("Please specify --image-bounds manually or provide correct --atanasdb-root")
                sys.exit(1)
        except Exception as e:
            logging.error(f"Failed to auto-detect image bounds: {e}")
            logging.error("Please specify --image-bounds manually")
            sys.exit(1)


    if args.output_json:
        output_path = args.output_json
    else:

        output_path = str(centers_path.parent / f"{centers_path.stem}_bbox.json")


    with open(args.centers_json, 'r') as f:
        centers = json.load(f)

    success_count, failure_counts = bbox_from_centers_json(
        sheets,
        args.centers_json,
        output_path,
        args.sample_id,
        image_bounds=image_bounds
    )

    print_bbox_summary(len(centers), success_count, failure_counts)
    print(f"Output: {output_path}")

def cmd_extract_image(args):


    if args.nwb_file:
        nwb_path = args.nwb_file
        if not Path(nwb_path).exists():
            logging.error(f"NWB file not found: {nwb_path}")
            sys.exit(1)

        sample_id = args.sample_id
        if not sample_id:
            filename = Path(nwb_path).stem
            sample_id = filename.split('_ses-')[0]
    elif args.sample_id:
        sample_id = args.sample_id
        nwb_path = construct_nwb_path(args.atanasdb_root, args.sample_id)
        if not Path(nwb_path).exists():
            logging.error(f"NWB file not found: {nwb_path}")
            logging.error(f"Expected path: {nwb_path}")
            sys.exit(1)
    else:
        logging.error("Must specify either --nwb-file or --sample-id")
        sys.exit(1)

    try:
        output_paths = extract_tiff_from_nwb(
            nwb_path,
            args.output_dir,
            sample_id,
            args.format
        )

        print(f"\nExtracted TIFF(s) for {sample_id}:")
        for file_type, path in output_paths.items():
            print(f"  {file_type}: {path}")

    except ImportError as e:
        logging.error(str(e))
        sys.exit(1)
    except Exception as e:
        logging.error(f"Failed to extract image: {e}")
        sys.exit(1)

def cmd_extract_all_images(args):

    sheets = read_atanasdb_xlsx(args.input_xlsx)

    try:
        results, errors = extract_all_images(
            sheets,
            args.atanasdb_root,
            args.output_dir,
            args.format
        )

        print_extraction_summary(results, errors)
        print(f"Output directory: {args.output_dir}")
        print(f"Format: {args.format}")

    except ImportError as e:
        logging.error(str(e))
        sys.exit(1)


def main():

    parser = argparse.ArgumentParser(
        description="Atanasdb data preparation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


    parser.add_argument('--verbose', '-v', action='store_true',
                       help="Verbose.")

    subparsers = parser.add_subparsers(dest='command', help='Command to run')


    parser_convert = subparsers.add_parser('convert', help="Convert.")
    parser_convert.add_argument('--input-xlsx', required=True,
                               help="Input xlsx.")
    parser_convert.add_argument('--output-dir', default='Outputs/json/',
                               help="Output dir.")
    parser_convert.add_argument('--sample-id',
                               help="Sample id.")
    parser_convert.add_argument('--include-all', action='store_true',
                               help="Include all.")
    parser_convert.set_defaults(func=cmd_convert)


    parser_list_samples = subparsers.add_parser('list-samples',
                                                 help="List samples.")
    parser_list_samples.add_argument('--input-xlsx', required=True,
                                     help="Input xlsx.")
    parser_list_samples.set_defaults(func=cmd_list_samples)


    parser_list_neurons = subparsers.add_parser('list-neurons',
                                                 help="List neurons.")
    parser_list_neurons.add_argument('--input-xlsx', required=True,
                                     help="Input xlsx.")
    parser_list_neurons.add_argument('--sample-id', required=True,
                                     help="Sample id.")
    parser_list_neurons.add_argument('--include-all', action='store_true',
                                     help="Include all.")
    parser_list_neurons.set_defaults(func=cmd_list_neurons)


    parser_stats = subparsers.add_parser('stats', help="Stats.")
    parser_stats.add_argument('--input-xlsx', required=True,
                             help="Input xlsx.")
    parser_stats.add_argument('--output-json',
                             help="Output json.")
    parser_stats.set_defaults(func=cmd_stats)


    parser_bbox = subparsers.add_parser('bbox',
                                        help="Bbox.")
    parser_bbox.add_argument('--input-xlsx', required=True,
                            help="Input xlsx.")
    parser_bbox.add_argument('--sample-id', required=True,
                            help="Sample id.")
    parser_bbox.add_argument('--output-dir', default='Outputs/bbox/',
                            help="Output dir.")
    parser_bbox.add_argument('--include-all', action='store_true',
                            help="Include all.")
    parser_bbox.add_argument('--atanasdb-root',
                            default=DEFAULT_ATANASDB_ROOT,
                            help="Atanasdb root.")
    parser_bbox.add_argument('--image-bounds',
                            help="Image bounds.")
    parser_bbox.set_defaults(func=cmd_bbox)


    parser_bbox_centers = subparsers.add_parser('bbox-from-centers',
                                                 help="Bbox from centers.")
    parser_bbox_centers.add_argument('--input-xlsx', required=True,
                                     help="Input xlsx.")
    parser_bbox_centers.add_argument('--centers-json', required=True,
                                     help="Centers json.")
    parser_bbox_centers.add_argument('--sample-id', required=True,
                                     help="Sample id.")
    parser_bbox_centers.add_argument('--output-json',
                                     help="Output json.")
    parser_bbox_centers.add_argument('--atanasdb-root',
                                     default=DEFAULT_ATANASDB_ROOT,
                                     help="Atanasdb root.")
    parser_bbox_centers.add_argument('--image-bounds',
                                     help="Image bounds.")
    parser_bbox_centers.set_defaults(func=cmd_bbox_from_centers)


    parser_extract = subparsers.add_parser('extract-image',
                                           help="Extract image.")
    parser_extract.add_argument('--nwb-file',
                               help="Nwb file.")
    parser_extract.add_argument('--atanasdb-root',
                               default=DEFAULT_ATANASDB_ROOT,
                               help="Atanasdb root.")
    parser_extract.add_argument('--sample-id',
                               help="Sample id.")
    parser_extract.add_argument('--output-dir', default='Outputs/json/',
                               help="Output dir.")
    parser_extract.add_argument('--format', choices=['merged', 'separate', 'both'],
                               default='merged',
                               help="Format.")
    parser_extract.set_defaults(func=cmd_extract_image)


    parser_extract_all = subparsers.add_parser('extract-all-images',
                                               help="Extract all images.")
    parser_extract_all.add_argument('--input-xlsx', required=True,
                                   help="Input xlsx.")
    parser_extract_all.add_argument('--atanasdb-root',
                                   default=DEFAULT_ATANASDB_ROOT,
                                   help="Atanasdb root.")
    parser_extract_all.add_argument('--output-dir', default='Outputs/json/',
                                   help="Output dir.")
    parser_extract_all.add_argument('--format', choices=['merged', 'separate', 'both'],
                                   default='merged',
                                   help="Format.")
    parser_extract_all.set_defaults(func=cmd_extract_all_images)

    args = parser.parse_args()


    setup_logging(args.verbose)


    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)

if __name__ == '__main__':
    main()
