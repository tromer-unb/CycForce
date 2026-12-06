# Multielement research protocol

Experimental branch; carbon checkpoints remain unchanged. No validated non-carbon checkpoints are supplied.

## Scope

Start with h-BN and cubic BN, then wurtzite BN, diamond Si and Ge, silicene, germanene, and SiC. Distinguish elemental transfer of the formalism from chemical transfer of fitted parameters.

## Model design

Use species-aware site features, symmetric unordered pair channels, and cycle species labels invariant under cyclic permutation and reversal. Preserve translation, rotation, identical-atom permutation and periodic-image invariance. Derive forces from the same scalar energy. Use actual atomic masses in the dynamical matrix, not in the static electronic energy. The carbon checkpoints must never silently accept other elements.

## Reference data

Collect consistent DFT total energies, forces and, for bulk elastic fits, stress; record functional, pseudopotential, cutoff, k-grid, convergence, units and structure provenance. Include strain, displacement, thermal snapshots and distinct parent structures. Split by parent or trajectory, not random neighboring frames. Reserve final test before fitting. Do not treat synthetic labels as physical validation.

## Validation gates

1. Finite-difference forces; translation, rotation, permutation and periodic invariance; acoustic sum rule.
2. Equilibrium geometry, energy ordering and elastic constants; report uncertainty and comparison to reference.
3. Phonons across the Brillouin zone, not just Gamma. For polar BN and SiC, explicitly distinguish short-range predictions from nonanalytic electrostatic corrections; require Born charges and dielectric response when applicable. For 2D, use appropriate dimensional electrostatics.
4. Short local NVE tests and energy drift, with timestep convergence. No heavy GitHub calculations or automatic training.
5. Compare with a non-cycle baseline using matched data and splits; report energy and force errors and failure cases.

## Checkpoints

Use user-facing model-1, model-2 etc within a material-specific namespace. Store supported species, fit provenance, units, cutoff and validation status. Do not publish untrained placeholders as pretrained models.

## Status

Research protocol only. No non-carbon fit, DFT run, phonon calculation or numerical accuracy claim has been performed in this branch yet.
