# CycForce

**Differentiable cycle-aware machine-learned interatomic potentials for elemental carbon**

Research release candidate **1.0.0rc2** · Python / ASE · MIT (repository license)

CycForce combines continuous atomic geometry, periodic closed-path products and nonlinear site features in a conservative energy model. Use a pretrained carbon checkpoint, fine-tune its output coefficients for your own reference data, or train a new parameterization. The same interface accepts isolated molecules, nanotubes, sheets and bulk cells.

**[Download the illustrated PDF tutorial](docs/CycForce_User_Guide.pdf)** · [Quick start](#quick-start) · [Model guide](docs/MODELS.md) · [Training and fine-tuning](docs/TRAINING.md) · [Science and limitations](docs/SCIENCE.md) · [Português](docs/QUICKSTART_PT.md)

## Quick start

Requires Python 3.10 or newer. Run on your own computer or HPC environment; GitHub only stores files. No automatic computational workflows are configured.

```bash
git clone https://github.com/tromer-unb/CycForce.git
cd CycForce
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/predict.py examples/graphene_lin.extxyz
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of the source command. You can also run the Python interpreter inside the environment directly.

```python
from ase.io import read
from cycforce import CycForce

atoms = read("examples/graphene_lin.extxyz")
atoms.calc = CycForce("model-1")
print(atoms.get_potential_energy())  # total eV
print(atoms.get_forces())            # eV/angstrom
```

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

Load the new file with `CycForce("my_carbon_model.json")`. The original checkpoints are unchanged. For a fresh fit, use `python -m cycforce.train --help`. For a fully self-contained **synthetic** API tutorial, run `python examples/make_demo_data.py` locally and follow the [training guide](docs/TRAINING.md). Synthetic labels are not DFT or accuracy benchmarks.

## Run locally

| Task | Command / resource |
|---|---|
| Prediction | `python examples/predict.py examples/C60.extxyz --model model-1` |
| Fixed-cell relaxation | `python examples/relax.py examples/graphene_lin.extxyz --output relaxed.extxyz` |
| Short NVE trajectory | `python examples/md.py examples/graphene_lin.extxyz --output trajectory.extxyz` |
| Model selection | [Model guide](docs/MODELS.md) |
| Validate and fine-tune | [Training guide](docs/TRAINING.md) |
| Local checks | `python tests/checkpoints.py`, `python tests/smoke.py` |

## Scientific scope

The development study includes C2, C60/fullerenes, nanotubes, graphene, biphenylene, graphdiyne, diamond and amorphous carbon. The 120-configuration monolayer demonstration reduced reserved force MAE from 0.2218 to 0.1255 eV/angstrom; it is not a claim for 120 distinct allotropes. The original datasets and complete private reproduction archives are not mirrored here. See [data provenance](docs/DATA.md).

Limitations include the finite 3.5 angstrom cutoff, underestimated C2 frequency, missing chain bond alternation, incomplete amorphous relaxations, and missing independent complete biphenylene/graphdiyne DFT force constants. Model-1/2 have short dynamics tests; the 10 ps trajectory belongs to model-3. No universal accuracy or long-time convergence is claimed.

## Citation and contributions

Manuscript in preparation: *CycForce: A Differentiable Cycle-Aware Machine-Learned Interatomic Potential for Carbon across Dimensions*. No journal acceptance or DOI is asserted. Cite this repository and exact commit/version until the paper is available. See [citation guidance](docs/CITATION.md), [contributing](CONTRIBUTING.md) and [changelog](CHANGELOG.md). Report issues with minimal local reproductions.

The repository's existing MIT license applies to the software and associated documentation. Third-party source datasets and comparator files retain their original terms; they are not redistributed in this release.
