"""Fit new elemental-carbon models on explicitly separated ASE EXTXYZ datasets.
Optional Hessian NPZ anchors: full H (eV/A^2) matching structure atom ordering.
No automatic DFT, no automatic PBC inference. Stress follows ASE sign.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from .fit_backend import solve_head
from ase.io import read
from .calculator import design,NanoFriedmann,MODELS
from .site_features import descriptors
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--train',required=True);p.add_argument('--test',required=True);p.add_argument('--output',required=True)
 p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 p.add_argument('--seed',type=int,default=41);p.add_argument('--local',action='store_true');p.add_argument('--k-sp',type=float,default=0.)
 p.add_argument('--hessian',nargs=2,action='append',metavar=('STRUCTURE','NPZ'),default=[]);p.add_argument('--h-weight',type=float,default=9.)
 p.add_argument('--force-weight',type=float,default=.1);p.add_argument('--virial-weight',type=float,default=.1);p.add_argument('--ridge',type=float,default=1e-5)
 a=p.parse_args();out=Path(a.output).resolve()
 if out.exists() or out in [x.resolve() for x in MODELS.values()]:raise ValueError('Choose a new output filename; bundled checkpoints are immutable')
 tr=read(a.train,index=':');te=read(a.test,index=':')
 if not tr or not te:raise ValueError('Nonempty training and test sets required')
 if min(a.k_sp,a.h_weight,a.force_weight,a.virial_weight)<0 or a.ridge<=0:raise ValueError('invalid weights')
 def fingerprint(x):
  import hashlib
  return hashlib.sha256(np.round(np.r_[x.positions.ravel(),x.cell.array.ravel(),x.pbc],8).tobytes()).hexdigest()
 if {fingerprint(x) for x in tr}&{fingerprint(x) for x in te}:raise ValueError('Identical train/test configurations')
 for x in tr+te:
  if not np.all(x.numbers==6):raise ValueError('elemental carbon only')
 z=np.concatenate([descriptors(x,not a.local)[0] for x in tr]);rng=np.random.default_rng(a.seed)
 par=dict(mu=z.mean(0).tolist(),sd=np.maximum(z.std(0),.05).tolist(),W=(rng.normal(size=(24,96))/np.sqrt(24)*.8).tolist(),bias=rng.uniform(-1,1,96).tolist())
 rows=[];ys=[];vr=[];vy=[]
 for x in tr:
  n=len(x);E=x.get_potential_energy();F=x.get_forces()
  P,J,V,e,f,v=design(x,par,not a.local,a.k_sp)
  rows.extend([P[None,:]/n,J.reshape(-1,182)*np.sqrt(a.force_weight/(3*n))]);ys.extend([np.array([(E-e)/n]),(F-f).ravel()*np.sqrt(a.force_weight/(3*n))])
  if a.virial_weight:
   try:target=x.get_stress()*x.get_volume()
   except Exception:continue
   vr.append(V/n*np.sqrt(a.virial_weight/6));vy.append((target-v)/n*np.sqrt(a.virial_weight/6))
 X=np.vstack(rows);y=np.concatenate(ys);scale=np.maximum(np.sqrt(np.mean(X*X,axis=0)),1e-10);nrows=len(y)
 rows=[X]+vr;ys=[y]+vy
 for xyz,hpath in (a.hessian if a.h_weight else []):
  x=read(xyz);H=np.load(hpath)['H'];n=len(x)
  if H.shape!=(3*n,3*n) or not np.allclose(H,H.T,atol=1e-6):raise ValueError('Hessian shape/symmetry')
  HH=[];hc=[];delta=1e-4
  for j in range(3*n):
   b=x.copy();c=x.copy();b.positions.flat[j]+=delta;c.positions.flat[j]-=delta
   _,fb,_,_,gb,_=design(b,par,not a.local,a.k_sp);_,fc,_,_,gc,_=design(c,par,not a.local,a.k_sp)
   HH.append(-(fb-fc).reshape(3*n,182)/(2*delta));hc.append(-(gb-gc).ravel()/(2*delta))
  HH=np.stack(HH,axis=1);hc=np.stack(hc,axis=1);w=np.sqrt(a.h_weight*len(tr)/len(a.hessian))/max(np.linalg.norm(H),1e-12)
  rows.append(HH.reshape(-1,182)*w);ys.append((H-hc).ravel()*w)
  _,f,v,_,f0,v0=design(x,par,not a.local,a.k_sp);w=np.sqrt(len(tr)/len(a.hessian));comp=[k for k,(i,j) in enumerate([(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]) if x.pbc[i] and x.pbc[j]]
  rows.append(f.reshape(-1,182)*w/np.sqrt(3*n));ys.append(-f0.ravel()*w/np.sqrt(3*n))
  if comp:rows.append(v[comp]*w/(n*np.sqrt(len(comp))));ys.append(-v0[comp]*w/(n*np.sqrt(len(comp))))
 X=np.vstack(rows)/scale;y=np.concatenate(ys);reg=np.eye(182)*a.ridge*nrows;reg[0,0]=0;c=solve_head(X,y,reg,a.device,bound=(15,.1*scale[15]))
 model=dict(coef=(c/scale).tolist(),params=par,cycle=not a.local,k_sp=a.k_sp,settings=vars(a))
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(model,indent=2))
 for name,frames in [('train',tr),('test',te)]:
  e=[];f=[];v=[]
  for x in frames:
   E=x.get_potential_energy();F=x.get_forces();b=x.copy();b.calc=NanoFriedmann(out);e.append(abs(b.get_potential_energy()-E)/len(x));f.extend(abs(b.get_forces()-F).ravel())
   try:v.extend(abs(b.get_stress()-x.get_stress())*x.get_volume()/len(x))
   except Exception:pass
  print(name,'E MAE',np.mean(e),'F MAE',np.mean(f),'virial MAE',np.mean(v) if v else 'not supplied')
if __name__=='__main__':main()
