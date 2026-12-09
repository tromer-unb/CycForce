from .strain_basis import switch,sums
"""Site descriptors with sparse edge derivatives; cycles use lifted periodic graph."""
from pathlib import Path
from . import topology as topo
import sys,json,numpy as np
from .gpu_neighbor import neighbor_list
from ase.calculators.calculator import Calculator,all_changes
from scipy.sparse import coo_matrix,csr_matrix
def descriptors(a,cycle=True):
    if not np.all(a.numbers==6):raise ValueError('carbon only')
    n=len(a);i,j,r,d,S=neighbor_list('ijdDS',a,3.5,self_interaction=False);u=d/r[:,None];ne=len(i)
    if np.any(r<1e-6):raise ValueError('coincident atoms')
    v,dv=switch(r,2.9,3.5);w,dw=switch(r,1.1,2.25);wc=dw[:,None]*u
    vals=[];rows=[];cols=[];data=[]
    def add(x,g,site=i,edge=None):
        k=len(vals);vals.append(x)
        if edge is None:edge=np.arange(ne)
        rows.append(np.repeat(site,3));cols.append(np.arange(3*ne).reshape(ne,3)[edge].ravel());data.append(g.ravel())
    # First 20 strictly local features, followed by 4 interchangeable local/cycle features.
    for c in np.linspace(.85,3.3,10):
        g=np.exp(-((r-c)/.28)**2);t=v*g;dt=(dv-2*v*(r-c)/.28**2)*g
        add(sums(i,t,n),dt[:,None]*u)
    uu=u[:,:,None]*u[:,None,:]-np.eye(3)/3
    for c in [1.3,1.75,2.2,2.8]:
        g=np.exp(-((r-c)/.4)**2);t=v*g;dt=(dv-2*v*(r-c)/.4**2)*g
        X=sums(i,t[:,None]*u,n);dot=np.sum(X[i]*u,1)
        add((X*X).sum(1),2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        Q=sums(i,t[:,None,None]*uu,n);Qu=np.einsum('eab,eb->ea',Q[i],u);dot=np.sum(Qu*u,1)
        add((Q*Q).sum((1,2)),2*dt[:,None]*dot[:,None]*u+4*(t/r)[:,None]*(Qu-dot[:,None]*u))
    add(sums(i,w,n),wc)
    g=np.exp(-((r-1.42)/.25)**2);add(sums(i,w*g,n),((dw-2*w*(r-1.42)/.25**2)*g)[:,None]*u)
    if not cycle:
        for c in [1.1,1.55,2.0,2.55]:
            g=np.exp(-((r-c)/.18)**2);add(sums(i,v*g,n),((dv-2*v*(r-c)/.18**2)*g)[:,None]*u)
    else:
        if topo.active():
            roots,edges,p,L=topo.cycles(i,j,S,w,n);k=L-3;v=p/2
            cv=np.zeros((n,4));np.add.at(cv,(roots,k),v)
            rr,ee=topo.flatten(edges)
            for h in range(4):
                mask=k[rr]==h;rt=roots[rr[mask]];ed=ee[mask]
                g=(v[rr[mask]]/w[ed])[:,None]*wc[ed]
                add(cv[:,h],g,rt,ed)
        else:
            adj=[[] for _ in range(n)]
            for e in np.flatnonzero(w>0):adj[i[e]].append((int(e),int(j[e]),tuple(map(int,S[e]))))
            cv=np.zeros((n,4));der=[{} for _ in range(4)]
            for root in range(n):
                start=(root,0,0,0);used={start};path=[]
                def dfs(v,x,y,z,p):
                    for e,t,(aa,bb,cc) in adj[v]:
                        ident=(t,x+aa,y+bb,z+cc);l=len(path)+1
                        if ident==start:
                            if l<3:continue
                            # Rooted cycle, average over the two orientations.
                            f=p*w[e]/2;k=l-3;cv[root,k]+=f
                            for q in path+[e]:
                                key=(root,q);der[k][key]=der[k].get(key,0.)+f/w[q]
                        elif l<6 and ident not in used:
                            used.add(ident);path.append(e);dfs(t,*ident[1:],p*w[e]);path.pop();used.remove(ident)
                dfs(root,0,0,0,1.)
            for k in range(4):
                rr=np.array(list(der[k]),int).reshape(-1,2);g=np.array(list(der[k].values()))
                add(cv[:,k],g[:,None]*wc[rr[:,1]],rr[:,0],rr[:,1])
    # Atomic descriptor Jacobian rows indexed (site, feature), edge Cartesian columns.
    K=len(vals);J=coo_matrix((np.concatenate(data),(np.concatenate([x*K+k for k,x in enumerate(rows)]),np.concatenate(cols))),shape=(n*K,3*ne)).tocsr()
    # Chain edge displacement to atomic positions and homogeneous strain.
    er=np.arange(3*ne);coord=np.tile(np.arange(3),ne)
    B=coo_matrix((np.r_[np.ones(3*ne),-np.ones(3*ne)],(np.r_[er,er],np.r_[np.repeat(j,3)*3+coord,np.repeat(i,3)*3+coord])),shape=(3*ne,3*n)).tocsr()
    strain=np.einsum('ea,bc->ebac',d,np.eye(3)).reshape(3*ne,9)[:,[0,4,8,5,2,1]]
    # Positive fixed repulsion, same form as prior labs; fit coefficient separately via bounded optimizer.
    wr,dwr=switch(r,1.65,2.25);rp=(1.25/r)**8;ep=.5*np.sum(wr*rp);gp=(.5*(dwr-8*wr/r)*rp)[:,None]*u
    return np.stack(vals,1),J@B,J@strain,ep,np.asarray(gp.ravel()@B).ravel(),gp.ravel()@strain
