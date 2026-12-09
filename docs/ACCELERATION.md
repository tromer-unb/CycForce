# Carbon HPC acceleration (experimental backends)

The default remains the original CPU calculator. The three archived model JSONs
are unchanged. The new options accelerate the same scalar energy and analytical
forces and stress; they are not new fits or new independent DFT validation.

## Install and select a backend

Python 3.10+, ASE, NumPy and SciPy remain sufficient for the default path.
Optional dependencies can be installed in the active environment:

```bash
python -m pip install -e ".[parallel,compiled]"
python -m pip install -e ".[cuda]"    # NVIDIA CUDA 12 compatible driver/runtime
python -m pip install -e ".[mpi]"     # MPI runtime matching mpi4py
```

For offline HPC nodes, download wheels on a connected machine with the
same Python ABI and platform, transfer them, and use
`python -m pip install --no-index --find-links wheels ...`. CuPy requires
compatible CUDA runtime, NVRTC and cuBLAS shared libraries; follow your
cluster's module or Conda setup. The LCCMat tests used CUDA 12.2, CuPy 13.6
and an RTX 3060 12 GiB. No automatic CPU fallback is intended when CUDA is
explicitly requested.

```python
from ase.build import graphene
from cycforce import CycForce

a = graphene(size=(32, 32, 1), vacuum=10)
a.calc = CycForce("model-1", device="cuda", topology="cuda_resident")
print(a.get_potential_energy(), a.get_forces(), a.get_stress())
a.calc.close()
```

| Option | Execution |
|---|---|
| `CycForce("model-1")` | Original CPU |
| `workers=3` | Independent descriptor tasks in CPU processes (at most three tasks) |
| `topology="compiled"` | Numba serial traversal |
| `topology="compiled_parallel"` | Numba parallel root traversal, workers=1 |
| `device="cuda", topology="cuda"` | CUDA traversal and contractions; host geometry |
| `device="cuda", topology="cuda_neighbors"` | Adds CUDA neighbor search; host descriptors |
| `device="cuda", topology="cuda_resident"` | Device neighbor lists, cycles, descriptor arrays and analytic contractions |

CUDA traversal modes require workers=1; compiled_parallel requires workers=1.
Set NUMBA_NUM_THREADS to the allocated CPUs before Python starts. Set
OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 and OMP_NUM_THREADS=1 to avoid
nested oversubscription. Process-pool scripts require a main guard and
should call close(). GPU resident does not mean no CPU: ASE geometry,
control, static metadata and final host outputs are still CPU-side.

The CUDA cell list uses fractional coordinates and includes periodic images.
Cycle enumeration uses two passes (count/fill) over rooted oriented simple
paths of length 3--6. Descriptor derivatives are contracted on the device,
avoiding construction of the host sparse Jacobian. Both CPU and CUDA
implementations preserve the same weights, feature order and FP64 arithmetic.
Enumeration explicitly refuses more than 10 million oriented cycles per call;
very dense systems may also exceed GPU memory. No truncation is used.

## PBS and MPI

From the repository root, activate your environment and adapt the resource
directives to your scheduler. See [examples/hpc](../examples/hpc/README.md).
The examples use the LCCMat queue names workq/gpuq; no private absolute paths
are required. The MPI templates use MPICH/Hydra; do not mix MPI libraries.
All ranks must execute the same calculator calls. The experimental slab
inclusion-exclusion algorithm uses overlapping subdomains, subtracts the
overlaps, accumulates all forces and rescales local stress by the local/global
volume ratio. It retains replicated geometry and full force reductions.
It is not a production ghost-exchange implementation. It requires a periodic
split axis and a cell wide enough for nonoverlapping halos (8 angstrom
minimum for carbon; halo geometry must be validated for the intended system).

## Training and fine-tuning

```bash
python -m cycforce.train --device cuda --train train.extxyz \
  --test validation.extxyz --output scratch_gpu.json
python -m cycforce.finetune --device cuda --base model-1 \
  --train train.extxyz --test validation.extxyz --output adapted_gpu.json
```

Feature generation, normalizers, design matrices and optional Hessian
anchors remain on CPU. FP64 normal equations are accumulated in GPU chunks
and solved by a CUDA Cholesky kernel, preserving the repulsion lower bound.
This is output-coefficient fitting, not end-to-end GPU training of embeddings.
Use disjoint labeled configurations and new output files. The scratch
command also refuses to overwrite existing files. Small datasets may be
slower on GPU because of launch and compilation overhead.

## Measured performance: LCCMat, December 2026

Carbon model-1, perturbed periodic graphene, NVIDIA GeForce RTX 3060 12 GiB;
one GPU; timings exclude initial compilation. CPU/GPU comparisons use the
same job 63319 and are medians of three force calls (100,352: one call).
Raw carbon-only records are in [benchmarks/hpc](../benchmarks/hpc/README.md).

| Atoms | Compiled CPU (s) | CUDA hybrid (s) | CUDA resident (s) | CPU/resident |
|---:|---:|---:|---:|---:|
| 2,048 | 0.4850 | 0.3503 | 0.05829 | 8.32x |
| 8,192 | 2.1284 | 1.3989 | 0.12498 | 17.03x |
| 32,768 | not measured | not measured | 0.45942 | -- |
| 100,352 | not measured | not measured | 1.37729 | -- |

![Measured scaling](figures/hpc_scaling.png)

The GPU cost is approximately linear beyond 8,192 atoms on these graphene
cells. At small sizes launch overhead dominates. The 100,352-atom CuPy pool
reserved 5.74 GiB (not peak total device memory). No extrapolated speedup
against an unmeasured 100k serial CPU reference is claimed.

![CPU thread scaling](figures/hpc_cpu_threads.png)

The 16/32 CPU jobs show little gain beyond compilation alone: the original
parallel root traversal is only one part of inference. The MPI implementation
also repeats work on overlap regions, and full-vector allreduces are expensive.
Do not interpret a PBS reservation as full utilization.

### 100,352-atom dynamics

Job 63314 used 32 MPI ranks on two nodes and 8 vs 16 slabs. Job 63319
ran on one RTX 3060. Both completed three NVE Velocity Verlet steps at
0.25 fs, initialized with deterministic velocities corresponding to 100 K.
Median times were 27.97 s (MPI) and 1.3877 s (GPU), about 20.2x relative
to this experimental MPI implementation. Initial configurations and velocities
were nearly identical; the GPU benchmark also applies one small
0.0001 angstrom displacement before MD. Thus compare drift behavior, not
bitwise trajectories. Three steps (0.75 fs) establish execution, not
long-time stability.

![MD step timing](figures/hpc_md_timing.png)

![NVE energy variation](figures/hpc_md_energy.png)

At 100,352 atoms the two MPI decompositions differed by 2.33e-10 eV in total
energy, 3.36e-12 eV/angstrom in forces and 2.14e-14 eV/angstrom cubed in
stress. After three MD steps the energy variation was 2.30339e-7 eV/atom
on each backend. On the 8,192-atom CPU/GPU comparison, maximum force
difference was 2.24e-12 eV/angstrom. All three carbon checkpoints passed
CUDA-resident inference and the small two-node MPI equivalence test.
Synthetic fitting checks gave a maximum CPU/GPU coefficient difference of
2.22e-15 for fine-tuning and 3.30e-8 for the scratch fit.

The performance is hardware-, geometry- and model-dependent. Long MD,
multi-GPU, optimized ghost exchange, end-to-end GPU training, and accuracy
against independent references remain separate work. No external MLIP
comparison is inferred. All calculations were performed via PBS, not GitHub.
