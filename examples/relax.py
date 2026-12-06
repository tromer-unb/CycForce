import argparse
from ase.io import read,write
from ase.optimize import FIRE
from cycforce import CycForce
p=argparse.ArgumentParser();p.add_argument('structure');p.add_argument('--model',default='model-1');p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args()
x=read(a.structure);x.calc=CycForce(a.model);ok=FIRE(x,maxstep=.035).run(fmax=.05,steps=a.steps)
write(a.output,x);print('Converged:',ok)
