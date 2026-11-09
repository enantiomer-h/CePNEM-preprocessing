# CePNEM preprocessing

Extract NWB neuron images and annotations; transform TIFF volumes, coordinates, and voxel masks.

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name atanasdb-v1
export ATANASDB_PROJECT_ROOT="$PWD"
export ATANASDB_ROOT=/path/to/000776
export ATANASDB_OUTPUT_DIR="$PWD/Outputs"
export NEURONID_REFERENCE_XLSX=/path/to/reference.xlsx
quarto render notebooks/extract_atanasdb_for_pipeline.qmd
```

`scripts/` provides image, coordinate, mask, and workbook transformations; use each script's `--help`. `utils/` provides TIFF/HDF5 conversion. Extraction writes feature workbooks and intermediate data to the output directory.

[MIT license](LICENSE) · [Attribution](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff)
