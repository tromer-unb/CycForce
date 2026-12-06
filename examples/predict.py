import argparse
from ase.io import read
from cycforce import CycForce
p=argparse.ArgumentParser();p.add_argument('structure');p.add_argument('--model',default='model-1');a=p.parse_args()
x=read(a.structure);x.calc=CycForce(a.model)
print('atoms:',len(x));print('total energy (eV):',x.get_potential_energy());print('forces (eV/A):\n',x.get_forces())
if x.cell.rank==3:print('stress (eV/A^3):',x.get_stress())
