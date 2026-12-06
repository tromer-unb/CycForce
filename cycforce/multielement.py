"""Experimental species-aware periodic pair/cycle energy basis (not fitted).
Analytic Cartesian force basis; distances in angstrom, coefficients in eV.
"""
from collections import defaultdict
import numpy as np
from ase.neighborlist import neighbor_list

def canonical_cycle(numbers):
    z=tuple(map(int,numbers))
    if len(z)<3:
        raise ValueError("A cycle needs at least three vertices")
    return min(s[k:]+s[:k] for s in (z,z[::-1]) for k in range(len(z)))

def radial(r, center, width, cutoff):
    x=r/cutoff
    if x>=1:
        return 0.,0.
    s=(1-x)**3*(1+3*x+6*x*x)
    ds=-30*x*x*(1-x)**2/cutoff
    g=np.exp(-((r-center)/width)**2)
    return s*g,(ds-2*s*(r-center)/width**2)*g

def design(atoms, cutoff=3.5, cycle_cutoff=2.25, max_cycle=6,
           centers=(1.2,1.6,2.,2.5,3.), width=.4):
    """Return dictionaries of energy features and negative Cartesian gradients.
    Cycle keys include length and dihedral-canonical chemical sequence.
    Each lifted simple ring is counted once per periodic cell.
    """
    if not len(atoms) or not 0<cycle_cutoff<=cutoff or not 3<=max_cycle<=8 or width<=0:
        raise ValueError("Invalid atoms or basis settings")
    z=atoms.numbers
    i,j,d,S=neighbor_list('ijDS',atoms,cutoff,self_interaction=False)
    r=np.linalg.norm(d,axis=1)
    if np.any(r<1e-8):
        raise ValueError("Coincident atoms")
    u=d/r[:,None]
    E=defaultdict(float)
    F=defaultdict(lambda:np.zeros((len(atoms),3)))
    def add(key,value,edges):
        E[key]+=value
        for e,derivative in edges:
            g=derivative*u[e]
            F[key][i[e]]+=g
            F[key][j[e]]-=g
    for Z in z:
        add(('site',int(Z)),1.,[])
    adj=[[] for _ in z]
    w=np.zeros(len(i)); dw=w.copy()
    for e,(a,b) in enumerate(zip(i,j)):
        pair=tuple(sorted((int(z[a]),int(z[b]))))
        for k,c in enumerate(centers):
            v,dv=radial(r[e],c,width,cutoff)
            add(('pair',*pair,k),v/2,[(e,dv/2)])
        w[e],dw[e]=radial(r[e],0.,cycle_cutoff,cycle_cutoff)
        if w[e]>0:
            adj[a].append(e)
    for root in range(len(z)):
        start=(root,0,0,0)
        visited={start}
        def walk(vertex,shift,path,labels):
            for e in adj[vertex]:
                t=int(j[e]); sh=tuple(np.asarray(shift)+S[e])
                dest=(t,*sh); length=len(path)+1
                if dest==start:
                    if length<3:
                        continue
                    ring=path+[e]
                    # Each ring has length possible roots and two orientations.
                    scale=1/(2*length)
                    key=('cycle',length,*canonical_cycle(labels))
                    value=scale*np.prod(w[ring])
                    grad=[(q,scale*dw[q]*np.prod(w[ring[:k]+ring[k+1:]]))
                          for k,q in enumerate(ring)]
                    add(key,value,grad)
                elif length<max_cycle and dest not in visited:
                    visited.add(dest)
                    walk(t,sh,path+[e],labels+[z[t]])
                    visited.remove(dest)
        walk(root,(0,0,0),[],[z[root]])
    return dict(E),dict(F)
