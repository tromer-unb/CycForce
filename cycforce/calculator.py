"""Portable, carbon-only ASE calculator. E in eV, F in eV/A, stress eV/A^3."""
from pathlib import Path
import json,numpy as np
from ase.calculators.calculator import Calculator,all_changes
from .adaptive import features
from .base import voigt
from .site_features import descriptors
from .bending import bending
from .execution import Execution, task
DEFAULT=Path(__file__).with_name('model_1.json')
MODELS={f'model-{i}':DEFAULT.with_name(f'model_{i}.json') for i in (1,2,3)}
def resolve_model(path=None):
 if path is None:return DEFAULT
 key=str(path).replace('_','-')
 return MODELS[key] if key in MODELS else Path(path)
def load(path=None):
 return json.loads(resolve_model(path).read_text())
def design(a,p,cycle=True,k_sp=1.):
 x,f,v=features(a);z,J,V,*_=descriptors(a,cycle)
 sd=np.array(p['sd']);W=np.array(p['W']);h=np.tanh((z-np.array(p['mu']))/sd@W+np.array(p['bias']))
 G=((1-h*h)[:,None,:]*W[None,:,:]/sd[None,:,None]).reshape(len(a)*24,-1)
 e0,f0,v0=bending(a,'short_linear')
 return np.r_[x,h.sum(0)],np.concatenate([f,(-J.T@G).reshape(len(a),3,-1)],axis=2),np.c_[voigt(v),V.T@G],k_sp*e0,k_sp*f0,k_sp*v0
class CycForce(Calculator):
 implemented_properties=['energy','free_energy','forces','stress']
 def __init__(self,model=None,*,device="cpu",workers=1,topology="python",**kw):
  super().__init__(**kw);self.execution=Execution(device,workers,topology);self.model=load(model);self.c=np.array(self.model['coef']);self.p=self.model['params'];self.cycle=self.model['cycle'];self.k=float(self.model['k_sp'])
  if len(self.c)!=182:raise ValueError('Expected 182 coefficients')
  self.mu=np.array(self.p['mu']);self.sd=np.array(self.p['sd']);self.W=np.array(self.p['W']);self.b=np.array(self.p['bias'])
 def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
  super().calculate(atoms,properties,system_changes);a=self.atoms
  if not len(a) or not np.all(a.numbers==6):raise ValueError('Nonempty elemental carbon only')
  ex=self.execution
  xp=ex.xp
  if ex.topology=="cuda_resident":
   from .gpu_resident import evaluate
   self.results=evaluate(a,self);return
  (x,f,v),(z,J,V,*_),(e0,f0,v0)=ex.gather(task(features,a),task(descriptors,a,self.cycle),task(bending,a,'short_linear'))
  x,f,z,V,mu,sd,W,b,c,f0,v0=map(xp.asarray,(x,f,z,V,self.mu,self.sd,self.W,self.b,self.c,f0,v0))
  h=xp.tanh((z-mu)/sd@W+b);g=(((1-h*h)*c[86:])@W.T/sd).ravel()
  e=float(x@c[:86]+h.sum(0)@c[86:]+self.k*e0)
  if ex.device=="cpu":
   jg=J.T@g
  else:
   # Sparse Jacobian transpose multiplication on CUDA without densification.
   coo=J.tocoo()
   jg=xp.bincount(xp.asarray(coo.col),weights=xp.asarray(coo.data)*g[xp.asarray(coo.row)],minlength=J.shape[1])
  self.results=dict(energy=e,free_energy=e,forces=ex.host(f@c[:86]-jg.reshape(-1,3)+self.k*f0))
  if a.cell.rank==3:self.results['stress']=ex.host((xp.asarray(voigt(v))@c[:86]+V.T@g+self.k*v0)/a.get_volume())
 def close(self):
  self.execution.close()

# Historical internal alias, for scripts predating the public naming.
NanoFriedmann=CycForce
