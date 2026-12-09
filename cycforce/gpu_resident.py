"""GPU-resident descriptor arithmetic and analytic force contraction."""
import cupy as np
import numpy as hostnp
from . import gpu_math as topo
from .gpu_math import neighbor_list,array,cycle_terms
CENTERS=hostnp.linspace(.8,3.3,14);RC=3.5
def switch(r,a,b):
    x=np.clip((r-a)/(b-a),0,1)
    return 1-10*x**3+15*x**4-6*x**5,(-30*x*x+60*x**3-30*x**4)/(b-a)

def sums(i,x,n):
    a=np.zeros((n,)+x.shape[1:]);np.add.at(a,i,x);return a

def basis(a,deriv=True):
    if not hostnp.all(a.numbers==6):raise ValueError('carbon only')
    n=len(a);i,j,r,d,S=neighbor_list('ijdDS',a,RC,self_interaction=False)
    if np.any(r<1e-6):raise ValueError('coincident atoms')
    u=d/r[:,None];v,dv=switch(r,2.9,RC);w,dw=switch(r,1.65,2.25)
    vals=[float(n)];gr=[np.zeros((len(i),3))]
    def radial(x,dx):
        vals.append(x.sum()/2);gr.append(.5*dx[:,None]*u)
    for c in CENTERS:
        g=np.exp(-((r-c)/.22)**2);radial(v*g,(dv-2*v*(r-c)/.22**2)*g)
    # Short-range repulsion descriptor, with smooth cutoff (coefficient not constrained).
    radial(w*(1.25/r)**8,(dw-8*w/r)*(1.25/r)**8)
    pair_end=len(vals)
    # Local coordination powers and rotationally invariant vector/tensor moments.
    cn=sums(i,w,n)
    for k in [2,3,4]:
        vals.append(np.sum(cn**k));gr.append((k*cn[i]**(k-1)*dw)[:,None]*u)
    for center in [1.42,2.45]:
        g=np.exp(-((r-center)/.45)**2);t=v*g;dt=(dv-2*v*(r-center)/.45**2)*g
        X=sums(i,t[:,None]*u,n)
        vals.append((X*X).sum())
        dot=np.sum(X[i]*u,axis=1)
        gr.append(2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        uu=u[:,:,None]*u[:,None,:];Q=sums(i,t[:,None,None]*(uu-np.eye(3)/3),n)
        vals.append((Q*Q).sum())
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
            diff=cn[i]-cn[j];vals.append(.5*np.sum(w*diff**2))
            dc=sums(i,w*diff,n)-sums(j,w*diff,n)
            z=.5*diff**2+dc[i]
        else:
            if name=='walk2':val=h;dh=np.ones(n);dc=np.zeros(n)
            elif name=='walk_square':val=h*h;dh=2*h;dc=np.zeros(n)
            elif name=='walk_coord':val=cn*h;dh=cn;dc=h
            else:val=cn*cn*h;dh=cn*cn;dc=2*cn*h
            vals.append(val.sum())
            dc=dc+sums(j,dh[i]*w,n)
            z=dh[i]*cn[j]+dc[i]
        gr.append((z*dw)[:,None]*u)
    graph_end=len(vals)
    cv,cj=cycle_terms(i,j,S,w,n)
    vals.extend(cv[k] for k in range(len(cv)))
    for z in cj.T:gr.append((z*dw)[:,None]*u)
    phi=array(vals);g=np.stack(gr,axis=-1)
    F=sums(i,g,n)-sums(j,g,n)
    return phi,F,np.einsum("ea,ebk->abk",d,g),pair_end,local_end,graph_end

def extra(a):
    n=len(a);i,j,r,d=neighbor_list('ijdD',a,RC,self_interaction=False);u=d/r[:,None];v,dv=switch(r,2.9,RC)
    vals=[];grad=[];uu=u[:,:,None]*u[:,None,:]
    for center in [1.1,1.9,2.9]:
        z=np.exp(-((r-center)/.45)**2);t=v*z;dt=(dv-2*v*(r-center)/.45**2)*z
        c=sums(i,t,n);vals.append(c@c);grad.append((2*c[i]*dt)[:,None]*u)
        X=sums(i,t[:,None]*u,n);dot=np.sum(X[i]*u,axis=1)
        vals.append((X*X).sum());grad.append(2*(dt[:,None]*dot[:,None]*u+(t/r)[:,None]*(X[i]-dot[:,None]*u)))
        Q=sums(i,t[:,None,None]*(uu-np.eye(3)/3),n);Qu=np.einsum('eab,eb->ea',Q[i],u);dot=np.sum(Qu*u,axis=1)
        vals.append((Q*Q).sum());grad.append(2*dt[:,None]*dot[:,None]*u+4*(t/r)[:,None]*(Qu-dot[:,None]*u))
    G=np.stack(grad,axis=-1);return array(vals),sums(i,G,n)-sums(j,G,n),np.einsum("ea,ebk->abk",d,G)

def old(a):
    p,f,v,*_=basis(a);x,g,w=extra(a)
    return np.concatenate((p[:23],x,p[23:])),np.concatenate([f[:,:,:23],g,f[:,:,23:]],axis=2),np.concatenate([v[:,:,:23],w,v[:,:,23:]],axis=2)

def voigt(a):
    return a[[0,1,2,1,0,0],[0,1,2,2,2,1]]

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
    def add(x,g):vals.append(np.sum(x));jac.append(g)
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
    return array(vals),sums(i,G,n)-sums(j,G,n),np.einsum('ea,ebk->abk',d,G)

def features(a):
    p,f,v=old(a);x,g,s=new(a)
    return np.concatenate((p,x)),np.concatenate([f,g],axis=2),np.concatenate([v,s],axis=2)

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
    return g@x2,f,voigt(d.T@grad)

def descriptors(a,cycle=True):
    if not hostnp.all(a.numbers==6):raise ValueError('carbon only')
    n=len(a);i,j,r,d,S=neighbor_list('ijdDS',a,3.5,self_interaction=False);u=d/r[:,None];ne=len(i)
    if np.any(r<1e-6):raise ValueError('coincident atoms')
    v,dv=switch(r,2.9,3.5);w,dw=switch(r,1.1,2.25);wc=dw[:,None]*u
    vals=[];rows=[];cols=[];data=[]
    def add(x,g,site=i,edge=None):
        k=len(vals);vals.append(x)
        if edge is None:edge=np.arange(ne)
        rows.append(np.repeat(site,3));cols.append(np.arange(3*ne).reshape(ne,3)[edge].ravel());data.append(g.ravel())
    # First 20 strictly local features, followed by 4 interchangeable local/cycle features.
    for c in hostnp.linspace(.85,3.3,10):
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
                rr=array(list(der[k]),int).reshape(-1,2);g=array(list(der[k].values()))
                add(cv[:,k],g[:,None]*wc[rr[:,1]],rr[:,0],rr[:,1])
    return np.stack(vals,1),rows,cols,data,i,j,d

def evaluate(a,calc):
    x,f,v=features(a)
    z,rows,cols,data,i,j,d=descriptors(a,calc.cycle)
    mu,sd,W,b,c=map(np.asarray,(calc.mu,calc.sd,calc.W,calc.b,calc.c))
    h=np.tanh((z-mu)/sd@W+b);g=((1-h*h)*c[86:])@W.T/sd
    edge=np.zeros(3*len(i))
    for k,(rt,col,der) in enumerate(zip(rows,cols,data)):
        np.add.at(edge,col,der*g[rt,k])
    edge=edge.reshape(-1,3)
    F=f@c[:86]+sums(i,edge,len(a))-sums(j,edge,len(a))
    V=voigt(v)@c[:86]+voigt(d.T@edge)
    e0,f0,v0=bending(a,'short_linear');E=x@c[:86]+h.sum(0)@c[86:]+calc.k*e0
    e=float(E);result=dict(energy=e,free_energy=e,forces=np.asnumpy(F+calc.k*f0))
    if a.cell.rank==3:result['stress']=np.asnumpy((V+calc.k*v0)/a.get_volume())
    return result
