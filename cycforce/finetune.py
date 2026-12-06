"""Regularized transfer learning with a frozen CycForce feature map.

Fit output-coefficient changes to new labels. Parent file is never modified.
Training/test files must be independently grouped upstream; exact duplicates
across them are rejected. Optional reference Hessians belong to training.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from ase.io import read
from .calculator import design,load,resolve_model,CycForce
def fingerprint(a):
 return hashlib.sha256(np.round(np.r_[a.positions.ravel(),a.cell.array.ravel(),a.pbc],8).tobytes()).hexdigest()
def score(frames,model):
 c=CycForce(model);e=[];f=[];v=[]
 for a in frames:
  b=a.copy();b.calc=c;e.append(abs(b.get_potential_energy()-a.get_potential_energy())/len(a))
  f.extend(abs(b.get_forces()-a.get_forces()).ravel())
  if a.pbc.any() and a.cell.rank==3:
   try:
    comp=[k for k,(i,j) in enumerate([(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]) if a.pbc[i] and a.pbc[j]]
    v.extend(abs(b.get_stress()[comp]-a.get_stress()[comp])*a.get_volume()/len(a))
   except Exception:pass
 return dict(cases=len(frames),energy_MAE=float(np.mean(e)),force_MAE=float(np.mean(f)),active_virial_MAE=float(np.mean(v)) if v else None)
def fit(args):
 parent=resolve_model(args.base).resolve();out=Path(args.output).resolve()
 if out==parent or out.exists() or out in [x.resolve() for x in __import__('cycforce').MODELS.values()]:raise ValueError('Choose a new output filename; parent checkpoints are immutable')
 report=out.with_suffix('.metrics.json')
 if report.exists():raise ValueError('Metrics file already exists')
 if args.prior<=0 or min(args.force_weight,args.virial_weight,args.h_weight)<0:raise ValueError('Invalid weights')
 p=load(parent);c0=np.array(p['coef']);par=p['params'];cycle=p['cycle'];ks=p['k_sp']
 tr=read(args.train,index=':');te=read(args.test,index=':')
 if not tr or not te or {fingerprint(a) for a in tr}&{fingerprint(a) for a in te}:raise ValueError('Nonempty disjoint train/test required')
 for a in tr+te:
  if not len(a) or not np.all(a.numbers==6):raise ValueError('Elemental carbon only')
  if not np.isfinite(a.get_potential_energy()) or not np.isfinite(a.get_forces()).all():raise ValueError('Finite total energy and Cartesian force labels required')
 # Exact residual relative to the pretrained scalar energy.
 rows=[];targets=[]
 for a in tr:
  n=len(a);P,F,V,e,f,v=design(a,par,cycle,ks)
  rows.extend([P[None,:]/n,F.reshape(-1,182)*np.sqrt(args.force_weight/(3*n))])
  targets.extend([np.array([(a.get_potential_energy()-e-P@c0)/n]),(a.get_forces()-f-F@c0).ravel()*np.sqrt(args.force_weight/(3*n))])
  comp=[k for k,(i,j) in enumerate([(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]) if a.pbc[i] and a.pbc[j]]
  if args.virial_weight and comp and a.cell.rank==3:
   try:t=a.get_stress()[comp]*a.get_volume()
   except Exception:continue
   w=np.sqrt(args.virial_weight/len(comp))/n
   rows.append(V[comp]*w);targets.append((t-v[comp]-V[comp]@c0)*w)
 A=np.vstack(rows);y=np.concatenate(targets)
 # A scale floor limits large changes to unobserved columns.
 scale=np.maximum(np.sqrt(np.mean(A*A,axis=0)),.01);nr=len(y)
 # Hessian residuals, optional. No assumed zero-force/strain constraints.
 for xyz,npz in (args.hessian if args.h_weight else []):
  a=read(xyz);n=len(a);H=np.load(npz)['H']
  if not np.all(a.numbers==6) or H.shape!=(3*n,3*n) or not np.isfinite(H).all() or not np.allclose(H,H.T,atol=1e-6):raise ValueError('Hessian structure/shape/symmetry')
  if fingerprint(a) in {fingerprint(x) for x in te}:raise ValueError('Hessian anchor overlaps exact test structure')
  J=[];hc=[]
  for j in range(3*n):
   b=a.copy();c=a.copy();b.positions.flat[j]+=1e-4;c.positions.flat[j]-=1e-4
   _,fb,_,_,gb,_=design(b,par,cycle,ks);_,fc,_,_,gc,_=design(c,par,cycle,ks)
   J.append(-(fb-fc).reshape(3*n,182)/2e-4);hc.append(-(gb-gc).ravel()/2e-4)
  J=np.stack(J,axis=1);hc=np.stack(hc,axis=1)
  w=np.sqrt(args.h_weight*len(tr)/len(args.hessian))/max(np.linalg.norm(H),1e-12)
  rows.append(J.reshape(-1,182)*w);targets.append((H-hc-J@c0).ravel()*w)
 X=np.vstack(rows)/scale;y=np.concatenate(targets)
 M=X.T@X+np.eye(182)*args.prior*nr;rhs=X.T@y
 u=solve(M,rhs,assume_a='pos')
 lo=(.1-c0[15])*scale[15]
 if u[15]<lo:
  ix=np.arange(182)!=15;u[15]=lo;u[ix]=solve(M[np.ix_(ix,ix)],rhs[ix]-M[ix,15]*lo,assume_a='pos')
 c=c0+u/scale
 model=dict(p,coef=c.tolist(),transfer=dict(parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),parent=parent.name,settings=vars(args),train_sha256=hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),test_sha256=hashlib.sha256(Path(args.test).read_bytes()).hexdigest()))
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(model,indent=2))
 metrics=dict(parent_train=score(tr,parent),parent_test=score(te,parent),adapted_train=score(tr,out),adapted_test=score(te,out),coefficient_delta_L2=float(np.linalg.norm(c-c0)),prior=args.prior,warning='Local adaptation does not establish retained accuracy outside the target domain.')
 report.write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));return metrics
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',default='model-1');p.add_argument('--train',required=True);p.add_argument('--test',required=True);p.add_argument('--output',required=True)
 p.add_argument('--prior',type=float,default=1e-3);p.add_argument('--force-weight',type=float,default=.1);p.add_argument('--virial-weight',type=float,default=.1)
 p.add_argument('--hessian',nargs=2,action='append',default=[]);p.add_argument('--h-weight',type=float,default=9.)
 fit(p.parse_args())
if __name__=='__main__':main()
