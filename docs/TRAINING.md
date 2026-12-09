# Train and fine-tune locally

## Inputs
Use ASE-readable EXTXYZ with explicit PBC and a cell; carbon only (atomic number 6). Total energy in eV, forces in eV/angstrom, optional stress in eV/angstrom^3 with ASE tensile-positive sign. For a 2D sheet, use T T F and a vacuum cell. For a molecule use F F F; for nanotubes use only the axial direction. Energies must use a consistent reference convention. Geometry-only structures can be evaluated, not used as supervised labels. For phonons and MD include off-equilibrium frames, displacements, strain and relevant temperatures.

Example header (numbers are placeholders, not physical reference data):
```text
Properties=species:S:1:pos:R:3:forces:R:3 energy=... Lattice="..." pbc="T T F"
```

Use ASE SinglePointCalculator to create real labeled files:
```python
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
# a, energy, forces come from your actual reference calculation
a.calc = SinglePointCalculator(a, energy=energy, forces=forces)
write("train.extxyz", a, append=True)
```
Do not include test structures in this file. For 120 structures, an illustrative split is 84/18/18; separate structural families and trajectories rather than random adjacent frames.

## Fine-tune
```bash
python -m cycforce.finetune --base model-1 --train train.extxyz --test validation.extxyz --prior 0.001 --output adapted.json
```
Only the 182 output coefficients change. Fixed normalization, hidden map, cycle flag and bending term are retained. The positive prior penalizes changes to parent coefficients; increasing it is not a guarantee of retained off-domain accuracy. Optional `--hessian STRUCTURE NPZ` (key H, shape 3N x 3N, eV/A^2, exact Cartesian order), `--force-weight`, `--virial-weight`, `--h-weight`. Test file supplied to CLI is evaluated, not fitted. Use validation for tuning; reserve final test. A new JSON and metrics JSON are produced; output overwrite is rejected by fine-tune. Use a new filename.
```python
from ase.io import read
from cycforce.finetune import score
test = read("test.extxyz", index=":")
print(score(test, "model-1"))
print(score(test, "adapted.json"))
```
Check relative energies, forces, phonons, relaxation, MD and extrapolation independently. Energy offset learning can reduce absolute energy MAE without equivalent force improvement.

## Train from scratch
```bash
python -m cycforce.train --train train.extxyz --test validation.extxyz --output scratch.json
```
New normalization and random hidden weights are fitted/generated from training only. No pretrained prior. Optional Hessian targets. Use a new output path; the scratch CLI can overwrite an existing output, so never point it at a bundled checkpoint.

## Run the synthetic API demo
```bash
python -m examples.make_demo_data
python -m cycforce.finetune --base model-1 --train demo_local/train.extxyz --test demo_local/validation.extxyz --output demo_local/adapted.json
python -c 'from ase.io import read; from cycforce.finetune import score; a=read("demo_local/test.extxyz",index=":"); print(score(a,"model-1")); print(score(a,"demo_local/adapted.json"))'
```
The script generates labels from model-3 on perturbed graphene; it checks the workflow, not independent physical accuracy. Use real DFT for research. No downloads of original DFT archives are required for this synthetic demo.

## Actual research example
The private research replay used 120 DFT-labeled monolayer configurations from Wen/Tadmor, with 84/18/18 filename-derived groups. Final force MAE 0.221785 -> 0.125505 eV/A; absolute energy MAE 0.176847 -> 0.004442 eV/atom (offset contributes). Not 120 unique allotropes; no structural independence proof; no adapted-model phonon/MD assessment. The public repo includes summary, not raw reference data. See DATA.md.

## Optional HPC acceleration

See [HPC acceleration](ACCELERATION.md) for CUDA, compiled CPU, MPI, PBS scripts, GPU output-coefficient fitting and measured carbon benchmarks. Existing CPU commands remain valid.
