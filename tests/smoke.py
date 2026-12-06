from pathlib import Path
import numpy as np
from ase.io import read
from cycforce import CycForce
P=Path(__file__).resolve().parents[1];rng=np.random.default_rng(29)
for n in ['graphene_lin','cnt_lin','diamond','biphenylene','graphdiyne']:
 a=read(P/'examples'/f'{n}.extxyz');a.positions+=rng.normal(0,.02,a.positions.shape);a.calc=CycForce()
 e=a.get_potential_energy();f=a.get_forces();s=a.get_stress()*a.get_volume()
 u=rng.normal(size=f.shape);u/=np.linalg.norm(u)
 b=a.copy();c=a.copy();b.positions+=1e-5*u;c.positions-=1e-5*u;b.calc=CycForce();c.calc=CycForce()
 np.testing.assert_allclose((b.get_potential_energy()-c.get_potential_energy())/2e-5,-np.sum(f*u),atol=1e-6)
 b=a.copy();b.rotate(33,'x',rotate_cell=True);b.calc=CycForce();np.testing.assert_allclose(e,b.get_potential_energy(),atol=1e-8)
 a.set_masses(np.full(len(a),13.));np.testing.assert_allclose(e,a.get_potential_energy(),atol=1e-10)
 # Force is a mass-independent derivative of energy
 np.testing.assert_allclose(f,a.get_forces(),atol=1e-10)
 print(n,'PASS')
print('All five inference checks passed')
