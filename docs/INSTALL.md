# Installation: choose one route

CycForce is Python source plus three pretrained JSON parameter files. Git is useful for obtaining and updating source, but is not a computational dependency. Conda is optional. Python 3.10+ with NumPy, SciPy and ASE is required. The project itself need not be installed if you run its modules from the repository root. Neither a PyPI package nor a conda-forge package is published by this project at present.

## 1. Get the source

    git clone https://github.com/tromer-unb/CycForce.git
    cd CycForce

Without Git, download Code > Download ZIP on the repository page, extract it, and open a terminal in the extracted folder.

## 2. Conda (recommended for a clean environment)

Install Miniforge or another Conda distribution first if necessary.

    conda env create -f environment.yml
    conda activate cycforce
    python -m examples.predict examples/graphene_lin.extxyz

The environment installs dependencies only. To update an existing environment:

    conda env update -f environment.yml --prune

## 3. Python / pip (without Conda)

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m examples.predict examples/graphene_lin.extxyz

On Windows PowerShell activate with .venv\Scripts\Activate.ps1 instead. On Windows Command Prompt use .venv\Scripts\activate.bat. If you already have a compatible Python environment with the three dependencies, skip environment creation and dependency installation.

## 4. Optional package installation

From the repository root, with your chosen environment active:

    python -m pip install -e .

This makes the CycForce import available from other folders; no model fitting is performed. Without editable installation, run modules with python -m from the repository root. Your own scripts can be placed at the repository root and run with Python directly.

To install only the package from GitHub into an existing environment (Git required):

    python -m pip install "git+https://github.com/tromer-unb/CycForce.git"

The latter does not clone the documentation or example directory into your working folder. Do not use pip install cycforce or conda install cycforce as official distribution commands at this time.

## Verify and update

    python -m tests.checkpoints
    python -m tests.smoke
    git pull --ff-only

The test commands run on your computer, not GitHub. Use the same Python interpreter and environment for installation and execution. No GPU is required for inference, and no training is performed. Record the exact commit and model hash for research.

## Optional HPC acceleration

See [HPC acceleration](ACCELERATION.md) for CUDA, compiled CPU, MPI, PBS scripts, GPU output-coefficient fitting and measured carbon benchmarks. Existing CPU commands remain valid.
