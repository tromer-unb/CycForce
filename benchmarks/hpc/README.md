# Measured carbon HPC data

These JSON files are carbon-only extracts of completed PBS jobs at LCCMat
(December 2026). Internal host labels were anonymized; numerical measurements
are unchanged. No Multi data, third-party reference structures, or private
paths are included.

- cpu_16.json / cpu_32.json: jobs 63304 and 63305, CPU scaling.
- gpu_neighbors.json: job 63313, GPU cell list and hybrid inference.
- resident_lccmat.json: job 63319, RTX 3060 12 GiB, scaling and 3-step MD.
- md100k.json: job 63314, 32 MPI ranks on two nodes.
- mpi_all.json: job 63317, 3 carbon checkpoints, 16 ranks.
- validation_63318.txt: original/compiled/resident equivalence for three checkpoints.
- validation_63311.txt / validation_63316.txt: synthetic fine-tune/scratch fitting.
- plot_results.py: reproducible figures, using archived numerical data.

`steady_s` and `median_s` report warm force-call times; `warm_s` includes first
call setup. `pool_bytes` is CuPy pool reservation, not total peak GPU usage.
`delta_energy` is eV, `delta_force` eV/angstrom and `delta_stress` eV/angstrom
cubed. The CPU scaling file's `max_abs` mixes energy/force/stress units; it
is a software check, not a physical error metric. At the large GPU sizes no
serial CPU baseline was run; finite values and short MD were checked.
Generate figures with `python benchmarks/hpc/plot_results.py`.
