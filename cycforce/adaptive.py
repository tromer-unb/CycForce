from .base import features as old,voigt
from .strain_basis import switch,sums
"""Analytical site/edge derivatives of coordination-adaptive carbon descriptors."""
from pathlib import Path
from . import topology as topo
import sys,json,numpy as np
from .gpu_neighbor import neighbor_list
from ase.calculators.calculator import Calculator,all_changes
def new(a):
    n=len(a);i,j,r,d,S=neighbor_list('ijdDS',a,3.5,self_interaction=False);u=d/r[:,None]
    w,dw=switch(r,1.1,2.25);v,dv=switch(r,2.9,3.5);wc=dw[:,None]*u
    c=sums(i,w,n);vals=[];jac=[]
    # A site scalar, its derivative with respect to all outgoing edges.
    fields=[];gr=[]
    uu=u[:,:,None]*u[:,None,:]-np.eye(3)/3
    for center in [1.35,1.9,2.65]:
        g=np.exp(-((r-center)/.40)**2);t=v*g;dt=(dv-2*v*(r-center)/.40**2)*g
        b=sums(i,t,n);fields.append(b);gr.append(dt[:,None]*u)
        X=sums(i,t[:,None]*u,n);dot=np.sum(X[i]*u,axis=1)
        fields.append((X*X).sum(1));gr.append(2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        Q=sums(i,t[:,None,None]*uu,n);Qu=np.einsum('eab,eb->ea',Q[i],u);dot=np.sum(Qu*u,axis=1)
        fields.append((Q*Q).sum((1,2)));gr.append(2*dt[:,None]*dot[:,None]*u+4*(t/r)[:,None]*(Qu-dot[:,None]*u))
    def add(x,g):vals.append(float(np.sum(x)));jac.append(g)
    # 27 strictly local scalar products, same extra parameter budget as graph basis.
    for b,g in zip(fields,gr):
        add(c*b,c[i,None]*g+b[i,None]*wc)
        add(c*c*b,c[i,None]**2*g+2*(c*b)[i,None]*wc)
        k=fields[0];kg=gr[0];add(k*b,k[i,None]*g+b[i,None]*kg)
    # Graph fields h_i=sum_j w_ij c_j, contrast k_i=sum_j w_ij(c_i-c_j)^2.
    h=sums(i,w*c[j],n);dif=c[i]-c[j];k=sums(i,w*dif*dif,n)
    for idx in [0,1,2,4,8]:
        b=fields[idx];g=gr[idx]
        dc=sums(j,b[i]*w,n)
        add(b*h,h[i,None]*g+(b[i]*c[j]+dc[i])[:,None]*wc)
        dc=sums(i,2*b[i]*w*dif,n)-sums(j,2*b[i]*w*dif,n)
        add(b*k,k[i,None]*g+(b[i]*dif*dif+dc[i])[:,None]*wc)
    # Root-weighted cycle sum: average site coordination or angular field on cycle.
    # Root enumeration / (2*l) averages over roots and directions.
    if topo.active():
        roots,edges,p,L=topo.cycles(i,j,S,w,n);k=L-3;v=p/(2*L)
        rootval=np.zeros((n,4));eg=np.zeros((len(i),8));weights=np.stack([c,fields[2]],axis=1)
        np.add.at(rootval,(roots,k),v)
        rr,ee=topo.flatten(edges)
        for h in range(2):np.add.at(eg,(ee,2*k[rr]+h),v[rr]/w[ee]*weights[roots[rr],h])
    else:
        adj=[[] for _ in range(n)]
        for e in np.flatnonzero(w>0):adj[i[e]].append((int(e),int(j[e]),tuple(map(int,S[e]))))
        rootval=np.zeros((n,4));eg=np.zeros((len(i),8));weights=np.stack([c,fields[2]],axis=1)
        for root in range(n):
            start=(root,0,0,0);used={start};path=[]
            def dfs(v,x,y,z,prod):
                for e,t,(aa,bb,cc) in adj[v]:
                    ident=(t,x+aa,y+bb,z+cc);l=len(path)+1
                    if ident==start:
                        if l<3:continue
                        f=prod*w[e]/(2*l);k=l-3;rootval[root,k]+=f
                        for q in path+[e]:eg[q,2*k:2*k+2]+=f/w[q]*weights[root]
                    elif l<6 and ident not in used:
                        used.add(ident);path.append(e);dfs(t,*ident[1:],prod*w[e]);path.pop();used.remove(ident)
            dfs(root,0,0,0,1.)
    for k in range(4):
        for z,(b,g) in enumerate(zip([c,fields[2]],[wc,gr[2]])):
            add(rootval[:,k]*b,eg[:,2*k+z,None]*wc+rootval[i,k,None]*g)
    G=np.stack(jac,axis=-1)
    return np.array(vals),sums(i,G,n)-sums(j,G,n),np.einsum('ea,ebk->abk',d,G)
def features(a):
    p,f,v=old(a);x,g,s=new(a)
    return np.r_[p,x],np.concatenate([f,g],axis=2),np.concatenate([v,s],axis=2)
class Calc(Calculator):
    implemented_properties=['energy','forces','stress']
    def __init__(self,c,**kw):super().__init__(**kw);self.c=np.asarray(c)
    def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
        super().calculate(atoms,properties,system_changes);p,f,v=features(self.atoms)
        self.results={'energy':float(p@self.c),'forces':f@self.c,'stress':voigt(v@self.c)/self.atoms.get_volume()}
