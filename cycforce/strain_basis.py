"""Conservative linear energy model with differentiable weighted graph descriptors.
Carbon only, no mass in potential energy; smooth quintic cutoffs."""
import numpy as np
from .cycles import cycle_terms
from ase.neighborlist import neighbor_list
from ase.calculators.calculator import Calculator,all_changes
CENTERS=np.linspace(.8,3.3,14);RC=3.5
def switch(r,a,b):
    x=np.clip((r-a)/(b-a),0,1)
    return 1-10*x**3+15*x**4-6*x**5,(-30*x*x+60*x**3-30*x**4)/(b-a)
def sums(i,x,n):
    a=np.zeros((n,)+x.shape[1:]);np.add.at(a,i,x);return a
def basis(a,deriv=True):
    if not np.all(a.numbers==6):raise ValueError('carbon only')
    n=len(a);i,j,r,d,S=neighbor_list('ijdDS',a,RC,self_interaction=False)
    if np.any(r<1e-6):raise ValueError('coincident atoms')
    u=d/r[:,None];v,dv=switch(r,2.9,RC);w,dw=switch(r,1.65,2.25)
    vals=[float(n)];gr=[np.zeros((len(i),3))]
    def radial(x,dx):
        vals.append(float(x.sum()/2));gr.append(.5*dx[:,None]*u)
    for c in CENTERS:
        g=np.exp(-((r-c)/.22)**2);radial(v*g,(dv-2*v*(r-c)/.22**2)*g)
    # Short-range repulsion descriptor, with smooth cutoff (coefficient not constrained).
    radial(w*(1.25/r)**8,(dw-8*w/r)*(1.25/r)**8)
    pair_end=len(vals)
    # Local coordination powers and rotationally invariant vector/tensor moments.
    cn=sums(i,w,n)
    for k in [2,3,4]:
        vals.append(float(np.sum(cn**k)));gr.append((k*cn[i]**(k-1)*dw)[:,None]*u)
    for center in [1.42,2.45]:
        g=np.exp(-((r-center)/.45)**2);t=v*g;dt=(dv-2*v*(r-center)/.45**2)*g
        X=sums(i,t[:,None]*u,n)
        vals.append(float((X*X).sum()))
        dot=np.sum(X[i]*u,axis=1)
        gr.append(2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        uu=u[:,:,None]*u[:,None,:];Q=sums(i,t[:,None,None]*(uu-np.eye(3)/3),n)
        vals.append(float((Q*Q).sum()))
        Qu=np.einsum('eab,eb->ea',Q[i],u);dot=np.sum(Qu*u,axis=1)
        gr.append(2*dt[:,None]*dot[:,None]*u+4*(t/r)[:,None]*(Qu-dot[:,None]*u))
    local_end=len(vals)
    # Weighted two-step walks: h=A c; smooth graph contrast and local walk density.
    w,dw=switch(r,1.10,2.25)
    cn=sums(i,w,n)
    h=sums(i,w*cn[j],n)
    # derivative w.r.t. each directed weight, including dependency through cn.
    for name in ['contrast','walk2','walk_square','walk_coord','walk_cubic']:
        if name=='contrast':
            diff=cn[i]-cn[j];vals.append(float(.5*np.sum(w*diff**2)))
            dc=sums(i,w*diff,n)-sums(j,w*diff,n)
            z=.5*diff**2+dc[i]
        else:
            if name=='walk2':val=h;dh=np.ones(n);dc=np.zeros(n)
            elif name=='walk_square':val=h*h;dh=2*h;dc=np.zeros(n)
            elif name=='walk_coord':val=cn*h;dh=cn;dc=h
            else:val=cn*cn*h;dh=cn*cn;dc=2*cn*h
            vals.append(float(val.sum()))
            dc=dc+sums(j,dh[i]*w,n)
            z=dh[i]*cn[j]+dc[i]
        gr.append((z*dw)[:,None]*u)
    graph_end=len(vals)
    cv,cj=cycle_terms(i,j,S,w,n)
    vals.extend(cv.tolist())
    for z in cj.T:gr.append((z*dw)[:,None]*u)
    phi=np.array(vals);g=np.stack(gr,axis=-1)
    F=sums(i,g,n)-sums(j,g,n)
    return phi,F,np.einsum("ea,ebk->abk",d,g),pair_end,local_end,graph_end

def extra(a):
    n=len(a);i,j,r,d=neighbor_list('ijdD',a,RC,self_interaction=False);u=d/r[:,None];v,dv=switch(r,2.9,RC)
    vals=[];grad=[];uu=u[:,:,None]*u[:,None,:]
    for center in [1.1,1.9,2.9]:
        z=np.exp(-((r-center)/.45)**2);t=v*z;dt=(dv-2*v*(r-center)/.45**2)*z
        c=sums(i,t,n);vals.append(float(c@c));grad.append((2*c[i]*dt)[:,None]*u)
        X=sums(i,t[:,None]*u,n);dot=np.sum(X[i]*u,axis=1)
        vals.append(float((X*X).sum()));grad.append(2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        Q=sums(i,t[:,None,None]*(uu-np.eye(3)/3),n);Qu=np.einsum('eab,eb->ea',Q[i],u);dot=np.sum(Qu*u,axis=1)
        vals.append(float((Q*Q).sum()));grad.append(2*dt[:,None]*dot[:,None]*u+4*(t/r)[:,None]*(Qu-dot[:,None]*u))
    G=np.stack(grad,axis=-1);return np.array(vals),sums(i,G,n)-sums(j,G,n),np.einsum("ea,ebk->abk",d,G)
