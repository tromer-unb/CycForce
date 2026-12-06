import argparse,numpy as np
from pathlib import Path
from ase import units
from ase.io import read,write
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
from cycforce import CycForce
p=argparse.ArgumentParser();p.add_argument('structure');p.add_argument('--model',default='model-1');p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=100);p.add_argument('--temperature',type=float,default=300);a=p.parse_args()
if Path(a.output).exists():raise FileExistsError(a.output)
x=read(a.structure);x.calc=CycForce(a.model)
MaxwellBoltzmannDistribution(x,temperature_K=a.temperature,rng=np.random.default_rng(41));Stationary(x)
dyn=VelocityVerlet(x,timestep=.25*units.fs)
def save():
 print(dyn.nsteps,x.get_temperature(),(x.get_potential_energy()+x.get_kinetic_energy())/len(x))
 write(a.output,x,append=True)
dyn.attach(save,interval=10);dyn.run(a.steps)
