#!/usr/bin/env python3


import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


def setup_logging(verbose: bool = False):

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def extract_mask_from_nwb(
    nwb_path: str,
    include_unnamed: bool = False
) -> Tuple[List[Dict], Dict]:

    if not HAS_H5PY:
        raise ImportError("h5py is required. Install with: pip install h5py")

    logging.info(f"Reading NWB file: {nwb_path}")

    with h5py.File(nwb_path, 'r') as f:

        sample_id = Path(nwb_path).parent.name


        id_labels_path = 'processing/NeuroPAL/NeuroPALSegmentation/NeuroPALNeurons/ID_labels'
        if id_labels_path not in f:
            raise ValueError(f"ID_labels not found at {id_labels_path}")

        id_labels_raw = f[id_labels_path][:]
        logging.debug(f"ID_labels shape: {id_labels_raw.shape}, dtype: {id_labels_raw.dtype}")


        neuron_names = []
        for label in id_labels_raw:
            if isinstance(label, bytes):
                name = label.decode('utf-8').strip()
            else:
                name = str(label).strip()
            neuron_names.append(name)

        logging.info(f"Found {len(neuron_names)} neuron labels")


        image_mask_path = 'processing/NeuroPAL/NeuroPALSegmentation/NeuronSegmentationROIs/image_mask'
        if image_mask_path not in f:
            raise ValueError(f"image_mask not found at {image_mask_path}")

        image_mask = f[image_mask_path][:]
        logging.info(f"image_mask shape: {image_mask.shape}, dtype: {image_mask.dtype}")


        if image_mask.ndim == 4 and image_mask.shape[0] == 1:
            image_mask = image_mask[0]
            logging.debug(f"Squeezed image_mask to shape: {image_mask.shape}")


    unique_ids = np.unique(image_mask)
    unique_ids = unique_ids[unique_ids > 0]
    logging.info(f"Found {len(unique_ids)} unique neuron IDs in image_mask")


    mask_data = []
    skipped_unnamed = 0
    skipped_out_of_range = 0

    for neuron_id in unique_ids:

        name_idx = int(neuron_id) - 1

        if name_idx < 0 or name_idx >= len(neuron_names):
            skipped_out_of_range += 1
            continue

        name = neuron_names[name_idx]


        is_unnamed = (name == '' or name.lower() == 'nan')

        if is_unnamed:
            if include_unnamed:

                name = f'UNNAMED_{neuron_id:03d}'
            else:
                skipped_unnamed += 1
                continue


        coords = np.where(image_mask == neuron_id)


        mask_coordinates = [
            [int(coords[2][i]), int(coords[1][i]), int(coords[0][i])]
            for i in range(len(coords[0]))
        ]

        mask_data.append({
            "name": name,
            "mask_coordinates": mask_coordinates
        })

        logging.debug(f"  {name}: {len(mask_coordinates)} voxels")


    metadata = {
        'sample_id': sample_id,
        'nwb_path': str(nwb_path),
        'total_labels': len(neuron_names),
        'total_unique_ids_in_mask': len(unique_ids),
        'neurons_extracted': len(mask_data),
        'skipped_unnamed': skipped_unnamed,
        'skipped_out_of_range': skipped_out_of_range,
        'image_mask_shape': list(image_mask.shape),
    }

    return mask_data, metadata


def save_mask_json(mask_data: List[Dict], output_path: str) -> None:


    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(mask_data, f, indent=2)

    logging.info(f"Saved {len(mask_data)} neuron masks to {output_path}")


def construct_nwb_path(atanasdb_root: str, sample_id: str) -> str:


    match = re.match(r'sub-(\d{4})-(\d{2})-(\d{2})-\d+-\w+', sample_id)
    if not match:
        raise ValueError(f"Invalid sample ID format: {sample_id}")

    year, month, day = match.groups()
    date_str = f"{year}{month}{day}"

    nwb_filename = f"{sample_id}_ses-{date_str}_behavior+image+ophys.nwb"
    return str(Path(atanasdb_root) / sample_id / nwb_filename)

def discover_nwb_files(atanasdb_root: str) -> List[Tuple[str, str]]:

    root = Path(atanasdb_root)
    nwb_files = []

    for nwb_path in sorted(root.glob('*/sub-*.nwb')):
        sample_id = nwb_path.parent.name
        nwb_files.append((sample_id, str(nwb_path)))

    return nwb_files

def extract_all_samples(
    atanasdb_root: str,
    output_dir: str,
    include_unnamed: bool = False
) -> Dict[str, str]:

    nwb_files = discover_nwb_files(atanasdb_root)
    logging.info(f"Found {len(nwb_files)} NWB files in {atanasdb_root}")

    results = {}
    errors = {}

    for i, (sample_id, nwb_path) in enumerate(nwb_files, 1):
        logging.info(f"Processing {i}/{len(nwb_files)}: {sample_id}")

        try:
            mask_data, metadata = extract_mask_from_nwb(nwb_path, include_unnamed)

            output_path = Path(output_dir) / f"{sample_id}_mask_coords.json"
            save_mask_json(mask_data, str(output_path))

            results[sample_id] = str(output_path)

        except Exception as e:
            logging.error(f"Failed to process {sample_id}: {e}")
            errors[sample_id] = str(e)


    print("\n" + "=" * 60)
    print("Extraction Summary")
    print("=" * 60)
    print(f"  Successful: {len(results)}")
    print(f"  Failed:     {len(errors)}")

    if errors:
        print("\nFailures:")
        for sample_id, error in list(errors.items())[:10]:
            print(f"  {sample_id}: {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")

    print("=" * 60 + "\n")

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Extract nwb voxel masks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--nwb-file',
                             help="Nwb file.")
    input_group.add_argument('--atanasdb-root',
                             help="Atanasdb root.")


    parser.add_argument('--output', '-o',
                        help="Output.")
    parser.add_argument('--output-dir',
                        help="Output dir.")


    parser.add_argument('--include-unnamed', action='store_true',
                        help="Include unnamed.")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Verbose.")

    args = parser.parse_args()


    setup_logging(args.verbose)


    if args.nwb_file:

        if not args.output:

            sample_id = Path(args.nwb_file).parent.name
            args.output = f"{sample_id}_mask_coords.json"
            logging.info(f"Using default output: {args.output}")

        if not Path(args.nwb_file).exists():
            logging.error(f"NWB file not found: {args.nwb_file}")
            sys.exit(1)

        try:
            mask_data, metadata = extract_mask_from_nwb(
                args.nwb_file,
                include_unnamed=args.include_unnamed
            )
            save_mask_json(mask_data, args.output)


            print("\n" + "=" * 60)
            print("Extraction Summary")
            print("=" * 60)
            print(f"  Sample ID:        {metadata['sample_id']}")
            print(f"  Image mask shape: {metadata['image_mask_shape']}")
            print(f"  Total labels:     {metadata['total_labels']}")
            print(f"  IDs in mask:      {metadata['total_unique_ids_in_mask']}")
            print(f"  Neurons extracted: {metadata['neurons_extracted']}")
            print(f"  Skipped unnamed:    {metadata['skipped_unnamed']}")
            print(f"  Skipped out-of-range: {metadata['skipped_out_of_range']}")
            print(f"\nOutput: {args.output}")
            print("=" * 60 + "\n")

        except Exception as e:
            logging.error(f"Failed to extract: {e}")
            sys.exit(1)

    else:

        if not args.output_dir:
            args.output_dir = 'Outputs/debug_masks/'
            logging.info(f"Using default output directory: {args.output_dir}")

        if not Path(args.atanasdb_root).exists():
            logging.error(f"AtanasDB root not found: {args.atanasdb_root}")
            sys.exit(1)

        results = extract_all_samples(
            args.atanasdb_root,
            args.output_dir,
            include_unnamed=args.include_unnamed
        )

        print(f"Output directory: {args.output_dir}")
        print(f"Total files created: {len(results)}")

if __name__ == '__main__':
    main()
