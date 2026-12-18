# LEGOLAS 🧝‍♀️🏹

A fast and accurate machine learning model built on PyTorch for predicting protein
chemical shifts from PDB structures and molecular dynamics trajectories. This model is
designed to be run on either CPUs or GPUs.

![Model Architecture](images/model_architecture.png "Model Architecture")

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)

## Installation

1. Clone the repository:
```bash
 git clone https://github.com/roitberg-group/legolas.git
 cd legolas
```
2. Set up a conda environment using the provided legolas_env.yaml:
```bash
# The environment provides, among other dependencies:
# - torchani
# - python 3.11
# - cudatoolkit 12.9
# - pytorch 2.8
conda env create -f legolas_env.yaml
conda activate legolas
```
3. Install LEGOLAS in the environment:
```bash
pip install .
```
4. (optional) Install the TorchANI 2.0 compiled extensions. LEGOLAS is most efficient with them.

```bash
# torchani provides the "ani" CLI command
ani build-extensions
```

## Usage

### To run LEGOLAS, use the following command:

```bash
# atypes = HA, H, CA, CB, C, N
legolas <COORDINATES_FILE(S)> [-b BATCH_SIZE] [-atype REQUESTED_ATYPES] [-t TOPOLOGY] [-o OUTPUT_FILETYPE] [-d OUTPUT_DIR]
```

### Examples:

```bash
# All atom types:
legolas test/data/A001_1KF3A.pdbH

# Specfy atom types:
legolas test/data/A001_1KF3A.pdbH -atype H,C,N

# Run on molecular dynamics trajectory:
legolas test/data/{trajectory_file}.nc -t data/{topology_file}.parm7

# Specify output file type ("csv", "parquet", "pdbcs", "all", default=all)
# pdbcs output file type is only available for PDB inputs (not trajectories)
legolas test/data/A001_1KF3A.pdbH -o csv,pdbcs

# Write the output files to another directory
legolas test/data/A001_1KF3A.pdbH -d results
```

### To use LEGOLAS from Python:

```python
from legolas import ChemicalShiftPredictor

# Loads the models of all atom types, or only the requested ones
predictor = ChemicalShiftPredictor()
predictor = ChemicalShiftPredictor(requested_atypes=["H", "CA"])

# Returns a pandas DataFrame with the same columns as the .csv output
df = predictor.predict("test/data/A001_1KF3A.pdbH")
df = predictor.predict("trajectory.nc", topology="topology.parm7")
```

### Expected `.csv` Output

| Column Name          | Description |
|-----------------------|-------------|
| `ATOM_TYPE`           | Atom type: N, CA, CB, C, HA, H |
| `SEQ_ID`              | Residue sequence number |
| `RES_TYPE`            | Three-letter code for the 20 standard amino acids |
| `CHEMICAL_SHIFT`      | Predicted chemical shift (average over 5 models) |
| `CHEMICAL_SHIFT_STD`  | Standard deviation across 5 models (lower std = higher confidence)

## Contributing

If you find a bug or have some feature request, please feel free to open an issue on
GitHub or send us a pull request.

## License

This project is licensed under the [MIT License](LICENSE).

## Citation

Please cite the following paper if you use LEGOLAS:

Mikayla Y. Darrows, Dimuthu Kodituwakku, Jinze Xue, Ignacio Pickering, Nicholas S.
Terrel, Adrian E. Roitberg. LEGOLAS: a Machine Learning method for rapid and accurate
predictions of protein NMR chemical shifts.


J. Chem. Theory Comput. 2025, 21, 8, 4266–4275


https://doi.org/10.1021/acs.jctc.5c00026
