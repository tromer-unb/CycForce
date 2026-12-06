from .strain_basis import switch,sums
from .base import voigt
"""Smooth coordination-gated linear-chain bending correction."""
from pathlib import Path
import sys,json,numpy as np
from ase.calculators.calculator import Calculator,all_changes
from ase.neighborlist import neighbor_list

def bending(a,mode="coord"):
    i,j,r,d=neighbor_list('ijdD',a,1.9,self_interaction=False)
    if np.any(r<1e-6):raise ValueError('coincident atoms')
    u=d/r[:,None];n=len(a)
    w,dw=switch(r,1.50,1.90)
    c=sums(i,w,n);x=sums(i,w[:,None]*u,n);x2=(x*x).sum(1)
    # C2 compact gate, unit around c=2 and vanishes near c=1 and 3.
    t=c-2;g,dg=switch(abs(t),.08,.65);dg*=np.sign(t)
    dot=(x[i]*u).sum(1)
    grad=(dg[i]*x2[i]*dw+2*g[i]*dot*dw)[:,None]*u+2*(g[i]*w/r)[:,None]*(x[i]-dot[:,None]*u)
    if mode!='coord':
        sw,dsw=switch(r,1.27,1.36);short=sums(i,sw,n)
        h,dh=switch(short,.1,.9);h=1-h;dh=-dh
        grad=h[i,None]*grad+(g[i]*x2[i]*dh[i]*dsw)[:,None]*u
        g=g*h
        if mode=='short_linear':
            h,dh=switch(x2,.12,.65)
            dx=2*(dot*dw)[:,None]*u+2*(w/r)[:,None]*(x[i]-dot[:,None]*u)
            grad=h[i,None]*grad+(g[i]*x2[i]*dh[i])[:,None]*dx
            g=g*h
        elif mode!='short':raise ValueError(mode)
    f=sums(i,grad,n)-sums(j,grad,n)
    return float(g@x2),f,voigt(d.T@grad)

