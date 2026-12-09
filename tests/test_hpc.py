"""Explicit optional backend regression tests; run on allocated HPC nodes."""
import unittest
import numpy as np
from ase.build import graphene, bulk, molecule, nanotube
from cycforce import CycForce
from cycforce.fit_backend import solve_head

def values(a, model, **kw):
    b=a.copy(); c=CycForce(model,**kw); b.calc=c
    try:return np.r_[b.get_potential_energy(),b.get_forces().ravel(),b.get_stress()]
    finally:c.close()

def structures():
    m=molecule("C60");m.center(vacuum=8)
    t=nanotube(4,4);t.center(vacuum=8,axis=(0,1))
    return [graphene(vacuum=8),bulk("C","diamond",a=3.57),m,t,graphene(size=(4,4,1),vacuum=8)]

class HPCRegression(unittest.TestCase):
    def test_compiled_parallel(self):
        try:import numba
        except ImportError:self.skipTest("Numba optional")
        numba.set_num_threads(min(4,numba.config.NUMBA_NUM_THREADS))
        for model in ("model-1","model-2","model-3"):
            for a in structures():
                a.positions[0]+=[.013,.007,.004]
                ref=values(a,model)
                for mode in ("compiled","compiled_parallel"):
                    np.testing.assert_allclose(values(a,model,topology=mode),ref,atol=1e-8,rtol=1e-9)
    def test_cuda_resident(self):
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount()<1:self.skipTest("No CUDA device")
        except (ImportError,RuntimeError):self.skipTest("CUDA optional")
        for model in ("model-1","model-2","model-3"):
            for a in structures():
                a.positions[0]+=[.013,.007,.004]
                ref=values(a,model)
                for mode in ("cuda_neighbors","cuda_resident"):
                    np.testing.assert_allclose(values(a,model,device="cuda",topology=mode),ref,atol=1e-8,rtol=1e-9)
    def test_cuda_neighbors(self):
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount()<1:self.skipTest("No CUDA device")
        except (ImportError,RuntimeError):self.skipTest("CUDA optional")
        from ase.neighborlist import neighbor_list
        from cycforce.gpu_neighbor import device_neighbors
        for a in structures():
            for rc in (1.9,3.5,5.):
                i,j,S,D=neighbor_list("ijSD",a,rc)
                k,l,_,d,s=map(cp.asnumpy,device_neighbors(a,rc))
                x=np.c_[i,j,S];y=np.c_[k,l,s]
                ix=np.lexsort(x.T[::-1]);iy=np.lexsort(y.T[::-1])
                np.testing.assert_array_equal(x[ix],y[iy])
                np.testing.assert_allclose(D[ix],d[iy],atol=1e-10,rtol=1e-10)
    def test_fit_solver(self):
        rng=np.random.default_rng(5);X=rng.normal(size=(500,32));y=rng.normal(size=500);reg=np.eye(32)*.01
        ref=solve_head(X,y,reg,bound=(15,.1))
        self.assertGreaterEqual(ref[15],.1)
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount()<1:self.skipTest("No CUDA device")
        except (ImportError,RuntimeError):self.skipTest("CUDA optional")
        np.testing.assert_allclose(solve_head(X,y,reg,"cuda",bound=(15,.1)),ref,atol=1e-10,rtol=1e-10)
if __name__=="__main__":unittest.main()
