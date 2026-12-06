"""Synthetic model-3 labels for checking the API only, NOT DFT."""
from pathlib import Path
import numpy as np
from ase.build import graphene
from ase.io import write
from cycforce import CycForce
out=Path('demo_local');out.mkdir(exist_ok=False)
rng=np.random.default_rng(41)
for name,count,scale in [('train',12,.02),('validation',4,.03),('test',4,.04)]:
 frames=[]
 for _ in range(count):
  a=graphene(size=(2,2,1),vacuum=8);a.positions+=rng.normal(0,scale,a.positions.shape);a.calc=CycForce('model-3')
  a.get_potential_energy();a.get_forces();a.get_stress();frames.append(a)
 write(out/f'{name}.extxyz',frames)
print('Synthetic demonstration data generated; not DFT.')
