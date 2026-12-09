<p align="center"><img src="assets/cycforce-logo.svg" alt="CycForce — cycle-aware potentials for carbon" width="900"></p>

# CycForce

**Differentiable cycle-aware machine-learned interatomic potentials for elemental carbon**

Research release candidate **1.0.0rc2** · Python / ASE · MIT (repository license)

CycForce combines continuous atomic geometry, periodic closed-path products and nonlinear site features in a conservative energy model. Use a pretrained carbon checkpoint, fine-tune its output coefficients for your own reference data, or train a new parameterization. The same interface accepts isolated molecules, nanotubes, sheets and bulk cells.

**[Download the illustrated PDF tutorial](docs/CycForce_User_Guide.pdf)** · [Installation guide](docs/INSTALL.md) · [Quick start](#quick-start) · [Model guide](docs/MODELS.md) · [Training and fine-tuning](docs/TRAINING.md) · [Science and limitations](docs/SCIENCE.md) · [Português](docs/QUICKSTART_PT.md)

## Quick start

Requires Python 3.10+ and NumPy, SciPy, ASE. Conda and Git are optional; no GPU or DFT code is required for inference. All calculations run locally.

### Get the code

```bash
git clone https://github.com/tromer-unb/CycForce.git
cd CycForce
```

Alternatively, use **Code → Download ZIP**, extract and open a terminal in the folder.

### Option A — Conda (recommended)

```bash
conda env create -f environment.yml
conda activate cycforce
python -m examples.predict examples/graphene_lin.extxyz
```

### Option B — Python and pip, without Conda

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.predict examples/graphene_lin.extxyz
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. If NumPy, SciPy and ASE are already installed in your compatible environment, skip environment setup and run the prediction command directly from the repository root.

### Option C — Install CycForce as a Python package (optional)

```bash
python -m pip install -e .
```

Use this if you want to import CycForce from other directories. Alternatively install the package from GitHub using `python -m pip install "git+https://github.com/tromer-unb/CycForce.git"`. There is no official PyPI or conda-forge publication of CycForce yet. Conda installs its dependencies, not a separate CycForce package.

```python
from ase.io import read
from cycforce import CycForce

atoms = read("examples/graphene_lin.extxyz")
atoms.calc = CycForce("model-1")
print(atoms.get_potential_energy())  # total eV
print(atoms.get_forces())            # eV/angstrom
```

[Detailed installation instructions](docs/INSTALL.md)

## Choose a checkpoint

| Checkpoint | Training structures | Suggested starting use |
|---|---:|---|
| **model-1** (default) | 543 | Broad-domain forces and fullerene modes |
| model-2 | 543 | Stronger curvature retention; graphdiyne sampled stability |
| model-3 | 351 | Spatial isotope-contrast diagnostic, longest historical MD and bulk NPT coverage |

All three include 182 fitted output coefficients and prescribed 1 eV bending coefficient (different fitted values). No checkpoint is uniformly best. [Exact registry](MODEL_REGISTRY.json) and [precomputed benchmark tables](benchmarks/README.md) are available.

## Adapt to your own data

Use reference **total energies and Cartesian forces**, e.g. DFT-labeled EXTXYZ frames. Keep parent structures and trajectories separated between train, validation and final test.

```bash
python -m cycforce.finetune --base model-1 \
  --train train.extxyz --test validation.extxyz \
  --prior 0.001 --output my_carbon_model.json
```

Load the new file with `CycForce("my_carbon_model.json")`. The original checkpoints are unchanged. For a fresh fit, use `python -m cycforce.train --help`. For a fully self-contained **synthetic** API tutorial, run `python -m examples.make_demo_data` locally and follow the [training guide](docs/TRAINING.md). Synthetic labels are not DFT or accuracy benchmarks.

## Run locally

| Task | Command / resource |
|---|---|
| Prediction | `python -m examples.predict examples/C60.extxyz --model model-1` |
| Fixed-cell relaxation | `python -m examples.relax examples/graphene_lin.extxyz --output relaxed.extxyz` |
| Short NVE trajectory | `python -m examples.md examples/graphene_lin.extxyz --output trajectory.extxyz` |
| Model selection | [Model guide](docs/MODELS.md) |
| Validate and fine-tune | [Training guide](docs/TRAINING.md) |
| Local checks | `python -m tests.checkpoints`, `python -m tests.smoke` |

## High-performance computing (optional)

The original three carbon checkpoints and default CPU behavior are unchanged.
Optional compiled CPU traversal, CPU process groups, CUDA-resident inference,
experimental multi-node MPI and GPU output-coefficient fitting are now included.

```python
from cycforce import CycForce
calc = CycForce("model-1", device="cuda", topology="cuda_resident")
```

On LCCMat (RTX 3060, 12 GiB), model-1 evaluated forces for 8,192 graphene
atoms in 0.125 s (17.03x versus compiled serial CPU in the same job).
100,352 atoms ran in 1.38 s per force call, and three NVE MD steps
completed on both one GPU and 32 MPI ranks across two nodes.
These are measured short software benchmarks, not long-time physical validation.

![Carbon GPU scaling](docs/figures/hpc_scaling.png)

**[HPC discussion and installation](docs/ACCELERATION.md)** ·
[Runnable examples and PBS scripts](examples/hpc/README.md) ·
[Measured data and plotting scripts](benchmarks/hpc/README.md) ·
[Updated PDF guide](docs/CycForce_User_Guide.pdf)

## Scientific scope

The development study includes C2, C60/fullerenes, nanotubes, graphene, biphenylene, graphdiyne, diamond and amorphous carbon. The 120-configuration monolayer demonstration reduced reserved force MAE from 0.2218 to 0.1255 eV/angstrom; it is not a claim for 120 distinct allotropes. The original datasets and complete private reproduction archives are not mirrored here. See [data provenance](docs/DATA.md).

Limitations include the finite 3.5 angstrom cutoff, underestimated C2 frequency, missing chain bond alternation, incomplete amorphous relaxations, and missing independent complete biphenylene/graphdiyne DFT force constants. Model-1/2 have short dynamics tests; the 10 ps trajectory belongs to model-3. No universal accuracy or long-time convergence is claimed.

## Citation and contributions

Manuscript in preparation: *CycForce: A Differentiable Cycle-Aware Machine-Learned Interatomic Potential for Carbon across Dimensions*. No journal acceptance or DOI is asserted. Cite this repository and exact commit/version until the paper is available. See [citation guidance](docs/CITATION.md), [contributing](CONTRIBUTING.md) and [changelog](CHANGELOG.md). Report issues with minimal local reproductions.

The repository's existing MIT license applies to the software and associated documentation. Third-party source datasets and comparator files retain their original terms; they are not redistributed in this release.
