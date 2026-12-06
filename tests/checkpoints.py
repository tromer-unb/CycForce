from pathlib import Path
import numpy as np
from ase.io import read
from cycforce import CycForce,MODELS
from cycforce.calculator import load
p=Path(__file__).resolve().parents[1]
for model in MODELS:
 c=CycForce(model)
 for n in ['C60','graphene_lin','cnt_lin','diamond','biphenylene','graphdiyne']:
  a=read(p/'examples'/f'{n}.extxyz');a.calc=c
  assert np.isfinite(a.get_potential_energy()) and np.isfinite(a.get_forces()).all()
 print(model,'PASS')
assert load()==load('model-1')==load('model_1')
