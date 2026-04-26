# MIMO Score-Based Channel Estimation

This repository contains a notebook-driven implementation of score-based generative models for MIMO channel estimation, based on the paper *MIMO Channel Estimation using Score-Based Generative Models*. The project focuses on learning a prior over wireless channel realizations and then using posterior sampling for channel recovery from pilot observations.

The implementation in this repo is organized around two experiment workflows:

- `notebooks/NCSNpp_SDE_workflow.ipynb`: the main score-based diffusion workflow using an NCSN++ / score-SDE style model.
- `notebooks/NCSNv2_no_SDE_workflow.ipynb`: an older non-SDE NCSNv2-style workflow.

In both cases, the experiments are set up around CDL channel families (`CDL-A` to `CDL-D`) and use notebook cells for training, inference, and comparison against baselines. The `ncsnv2/` directory is the model implementation used for training the score network in the NCSNv2-based workflow.

## Setup

This project targets Python `3.11` (see `pyproject.toml`).

### Option 1: Using `pip`

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Using `uv`

Create the environment and install dependencies from the lockfile:

```bash
uv venv
uv sync
```

Activate the environment if needed:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

## Data

The dataset used by this project must be downloaded separately from:

- [UTexas Box dataset link](https://utexas.box.com/s/f7g7yqdw5w0fea0b59aym3xsvbvw1uch)

After downloading, place the extracted `.mat` files inside the top-level `data/` directory.

### `data/` directory layout

The important files in `data/` are MATLAB channel datasets for the CDL channel families used in the experiments:

- `data/CDL-A_Nt64_Nr16_ULA0.50_seed1234.mat`
- `data/CDL-A_Nt64_Nr16_ULA0.50_seed4321.mat`
- `data/CDL-B_Nt64_Nr16_ULA0.50_seed1234.mat`
- `data/CDL-B_Nt64_Nr16_ULA0.50_seed4321.mat`
- `data/CDL-C_Nt64_Nr16_ULA0.50_seed1234.mat`
- `data/CDL-C_Nt64_Nr16_ULA0.50_seed4321.mat`
- `data/CDL-D_Nt64_Nr16_ULA0.50_seed1234.mat`
- `data/CDL-D_Nt64_Nr16_ULA0.50_seed4321.mat`

These files correspond to:

- `CDL-A`, `CDL-B`, `CDL-C`, `CDL-D`: channel model families used for in-distribution and out-of-distribution evaluation.
- `Nt64_Nr16`: 64 transmit antennas and 16 receive antennas.
- `ULA0.50`: antenna spacing / geometry configuration used in the experiments.
- `seed1234`, `seed4321`: different random seeds for the generated channel datasets.

The notebooks are currently configured around training on `CDL-C` and evaluating on `CDL-A` through `CDL-D`. In the checked-in notebook outputs, `CDL-C` is the training distribution used for the saved example runs.

## Repository structure

- `data/`: downloaded `.mat` channel datasets used by the notebooks.
- `notebooks/`: end-to-end experiment notebooks for training, score-based inference, and result analysis.
- `notebooks/notebook_outputs/`: saved parameter snapshots, plots, and comparison outputs produced by notebook runs.
- `notebooks/results/`: example result figures generated from notebook experiments.
- `ncsnv2/`: model code used for the NCSNv2-based score training workflow.
- `pyproject.toml`, `requirements.txt`, `uv.lock`: Python dependency definitions for `pip` and `uv`.

## Paper and citation

If you use this repository, please cite the paper below.

### arXiv preprint

Marius Arvinte and Jonathan I. Tamir, *MIMO Channel Estimation using Score-Based Generative Models*, arXiv:2204.07122, 2022.

- [arXiv abstract page](https://arxiv.org/abs/2204.07122)

### IEEE journal version

Marius Arvinte and Jonathan I. Tamir, *MIMO Channel Estimation Using Score-Based Generative Models*, *IEEE Transactions on Wireless Communications*, vol. 22, no. 6, pp. 3698-3713, June 2023. DOI: `10.1109/TWC.2022.3220784`.

- [IEEE Xplore page](https://ieeexplore.ieee.org/document/9957135)
- [IEEE stamp PDF link](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9957135)

### BibTeX

```bibtex
@article{arvinte2023mimo,
  author = {Arvinte, Marius and Tamir, Jonathan I.},
  title = {MIMO Channel Estimation Using Score-Based Generative Models},
  journal = {IEEE Transactions on Wireless Communications},
  volume = {22},
  number = {6},
  pages = {3698--3713},
  year = {2023},
  doi = {10.1109/TWC.2022.3220784}
}

@misc{arvinte2022mimo,
  author = {Arvinte, Marius and Tamir, Jonathan I.},
  title = {MIMO Channel Estimation using Score-Based Generative Models},
  year = {2022},
  eprint = {2204.07122},
  archivePrefix = {arXiv},
  primaryClass = {eess.SP},
  url = {https://arxiv.org/abs/2204.07122}
}
```
