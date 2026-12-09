# Carbon HPC examples

Run from the repository root with the environment described in
[the HPC guide](../../docs/ACCELERATION.md). These are carbon-only,
portable versions of the LCCMat scripts, not CI jobs.

| Example | Purpose |
|---|---|
| benchmark_cpu.py | CPU baseline, compiled and 1--32 threads |
| benchmark_gpu.py | GPU hybrid/resident scaling and 100,352-atom short MD |
| verify_mpi.py | Three carbon checkpoints, two-node equivalence |
| md_mpi.py | Compact slab MPI, two decompositions and three NVE steps |
| cpu16.pbs / cpu32.pbs | PBS CPU allocation |
| gpu.pbs | One GPU |
| mpi16.pbs / mpi32.pbs | Two nodes, 16/32 ranks |
| fit_gpu.pbs | Scratch and fine-tuning with synthetic labels |

Activate the appropriate Python environment before submission. If the
cluster does not inherit environment settings, add its module/Conda setup
inside the PBS script. Adapt queues, walltime and memory to your cluster.
Use the matching MPI launcher (templates use MPICH/Hydra). Submit only from
the repository root:

```bash
qsub examples/hpc/cpu16.pbs
qsub examples/hpc/cpu32.pbs
qsub examples/hpc/gpu.pbs
qsub examples/hpc/mpi32.pbs
qsub examples/hpc/fit_gpu.pbs
```

Results are written locally under results/. Run separate working copies for
concurrent MPI jobs to avoid overwriting result filenames. The GPU example
sets a memory-pool limit and reports OOM rather than silently switching to
CPU. The large MPI example is experimental and requires at least 8 ranks
and sufficient cell length. These are not long-duration production MD runs.
Optional local regression: `python -m unittest discover -s tests -p 'test_*.py' -v`.
