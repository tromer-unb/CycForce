"""Simple cycle products in the lifted periodic graph, lengths 3..6.
Each oriented anchored cycle contributes product(weights)/(2*length).
All edges vanish C2 at cutoff; no discontinuous ring labels."""
import numpy as np
from . import topology as topo
def cycle_terms(i,j,S,w,n,lengths=(3,4,5,6)):
    if topo.active():
        roots,edges,p,L=topo.cycles(i,j,S,w,n,max(lengths))
        keep=np.isin(L,lengths);edges,p,L=edges[keep],p[keep],L[keep]
        k=np.array([lengths.index(l) for l in L],dtype=int);v=p/(2*L)
        vals=np.zeros(len(lengths));jac=np.zeros((len(i),len(lengths)))
        np.add.at(vals,k,v);r,e=topo.flatten(edges);np.add.at(jac,(e,k[r]),v[r]/w[e])
        return vals,jac
    adj=[[] for _ in range(n)]
    for e in np.flatnonzero(w>0):
        adj[int(i[e])].append((int(e),int(j[e]),tuple(map(int,S[e]))))
    vals=np.zeros(len(lengths));jac=np.zeros((len(i),len(lengths)))
    index={k:l for l,k in enumerate(lengths)}
    lim=max(lengths)
    for root in range(n):
        start=(root,0,0,0);used={start};path=[]
        def dfs(v,x,y,z,prod):
            for e,u,(a,b,c) in adj[v]:
                ident=(u,x+a,y+b,z+c)
                l=len(path)+1
                if ident==start:
                    if l not in index:continue
                    k=index[l];f=prod*w[e]/(2*l);vals[k]+=f
                    for h in path:jac[h,k]+=f/w[h]
                    jac[e,k]+=f/w[e]
                elif l<lim and ident not in used:
                    used.add(ident);path.append(e)
                    dfs(u,*ident[1:],prod*w[e])
                    path.pop();used.remove(ident)
        dfs(root,0,0,0,1.)
    return vals,jac
