"""Run locally: python -m tests.check_multielement."""
import numpy as np
from ase.build import graphene, bulk
from cycforce.multielement import design, canonical_cycle

def check(a, **kwargs):
    E,F=design(a,**kwargs)
    assert any(k[0]=='cycle' and k[1]==6 for k in E)
    keys=sorted(E)
    assert any(k[0]=='pair' for k in keys)
    rng=np.random.default_rng(42)
    c=dict(zip(keys,rng.normal(size=len(keys))))
    def energy(at):
        e,_=design(at,**kwargs)
        return sum(c[k]*e.get(k,0.) for k in keys)
    f=sum(c[k]*F[k] for k in keys)
    assert np.linalg.norm(f.sum(0))<1e-9
    b=a.copy()
    b.positions+=rng.normal(scale=.025,size=b.positions.shape)
    _,ff=design(b,**kwargs)
    f=sum(c[k]*ff.get(k,0.) for k in keys)
    h=1e-5
    for q in range(len(b)):
        for d in range(3):
            p,m=b.copy(),b.copy()
            p.positions[q,d]+=h
            m.positions[q,d]-=h
            np.testing.assert_allclose(f[q,d],-(energy(p)-energy(m))/(2*h),atol=2e-7,rtol=1e-5)
    np.testing.assert_allclose(energy(b),energy(b[::-1]),atol=1e-9)
    shifted=b.copy(); shifted.translate([.31,-.52,.77])
    np.testing.assert_allclose(energy(b),energy(shifted),atol=1e-9)
    wrapped=b.copy(); wrapped.positions[0]+=b.cell[0]
    np.testing.assert_allclose(energy(b),energy(wrapped),atol=1e-9)
    rot=b.copy(); rot.rotate(37,'z',rotate_cell=True)
    np.testing.assert_allclose(energy(b),energy(rot),atol=1e-9)
    np.testing.assert_allclose(energy(b.repeat((2,1,1))),2*energy(b),atol=1e-8)
    print(a.get_chemical_formula(), 'PASS',len(keys),'active channels')

if __name__=='__main__':
    assert canonical_cycle([5,7,7,5])==canonical_cycle([7,5,5,7])
    check(graphene(formula='BN',a=2.50,vacuum=8))
    check(bulk('BN','zincblende',a=3.62))
    check(bulk('Si','diamond',a=5.43),cutoff=4.5,cycle_cutoff=2.8)
    check(bulk('Ge','diamond',a=5.66),cutoff=4.5,cycle_cutoff=2.9)
