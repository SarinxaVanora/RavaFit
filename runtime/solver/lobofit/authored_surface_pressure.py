"""Source-supported shared cubic surface pressure (rest geometry only).

Recovered source-field retained-clearance stage: exact original face identity,
dense source-local witness, source-retained skin mask and shared smooth
lattice. No separate garment or race solver, no hard contact against skin that
was omitted from the authored source outfit.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,cg
from surface_distance import closest_surface,crossed_faces
from .authored_body_field import retained_mask
def _basis(v, origin, h):
    x=(v-origin)/h;base=np.floor(x).astype(np.int64)-1;u=x-np.floor(x)
    w=np.stack(((1-u)**3,(3*u**3-6*u**2+4),(-3*u**3+3*u**2+3*u+1),u**3),axis=2)/6
    offset=np.array([(i,j,k)for i in range(4)for j in range(4)for k in range(4)])
    key=base[:,None,:]+offset[None,:,:]
    weight=w[:,0,offset[:,0]]*w[:,1,offset[:,1]]*w[:,2,offset[:,2]]
    return key,weight




def refine(v,f,p0,source,target,retained_source,progress=None,iterations=12,*,return_field=False):
    if retained_source is None or not len(retained_source):return (p0,{"witnesses":0},lambda x:np.zeros_like(x)) if return_field else (p0,{"witnesses":0})
    S=source.vertices[source.faces];T=target.vertices[target.faces]
    ss=closest_surface(v,S)[2];ts=closest_surface(p0,T)[2]
    source_hits=crossed_faces(v[f],S);target_hits=crossed_faces(p0[f],T);cuts=np.setdiff1d(target_hits,source_hits)
    nearface=(np.min(ts[f],axis=1)<.003)&(np.max(ss[f],axis=1)>=-1e-5)
    selected=np.unique(np.r_[cuts,np.flatnonzero(nearface)])
    # Original continuous triangle witness set, not point-only clipping.
    bary=np.array([[1/3,1/3,1/3],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    ff=f[selected]
    wsrc=np.concatenate([v,np.einsum('bj,fjk->fbk',bary,v[ff]).reshape(-1,3)])
    wtarget=np.concatenate([p0,np.einsum('bj,fjk->fbk',bary,p0[ff]).reshape(-1,3)])
    sdist=np.r_[ss,closest_surface(wsrc[len(v):],S)[2]]
    tdist=np.r_[ts,closest_surface(wtarget[len(v):],T)[2]]
    valid=retained_mask(wsrc,S,retained_source)&(sdist>=-1e-5)&((sdist<.02)|(tdist<.008))
    idx=np.flatnonzero(valid)
    if not len(idx):return (p0,{"witnesses":0},lambda x:np.zeros_like(x)) if return_field else (p0,{"witnesses":0})
    wp=wsrc[idx];target_pts=wtarget[idx];goal=np.clip(sdist[idx]*.6,.00015,.0015)
    h=.025;origin=np.zeros(3)
    # Original accepted world-aligned lattice includes every terminal vertex
    # as well as the contact witnesses. Preserve its coordinate frame.
    vk,vw=_basis(v,origin,h);keys,w=_basis(wp,origin,h)
    nodes,inv=np.unique(np.vstack([vk.reshape(-1,3),keys.reshape(-1,3)]),axis=0,return_inverse=True)
    inv=inv.reshape(-1);vi=inv[:len(v)*64];wi=inv[len(v)*64:]
    n=len(nodes);W=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(wp)),64),wi)),shape=(len(wp),n))
    lookup={tuple(x):i for i,x in enumerate(nodes)}
    ok=vi>=0;V=sparse.csr_matrix((vw.ravel()[ok],(np.repeat(np.arange(len(v)),64)[ok],vi[ok])),shape=(len(v),n))
    edges=[]
    for i,k in enumerate(nodes):
        for ax in range(3):
            q=k.copy();q[ax]+=1;j=lookup.get(tuple(q))
            if j is not None:edges.append((i,j))
    if edges:
        a,b=np.asarray(edges).T
        G=sparse.coo_matrix((np.ones(len(a)*2),(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
        L=sparse.csgraph.laplacian(G)
    else:L=sparse.csr_matrix((n,n))
    reg=sparse.eye(n)*.025+L*.16;fullreg=sparse.block_diag([reg]*3,format='csr')
    D=np.zeros((n,3));initial=None;history=[]
    for step in range(iterations):
        cur=target_pts+W@D;_,normal,dist,_,_=closest_surface(cur,T)
        violation=goal-dist;bad=violation>0
        count=int(bad.sum())
        if initial is None:initial=count
        history.append(count)
        if not count:break
        A=W[bad];N=normal[bad];blocks=sparse.hstack([A.multiply(N[:,k,None])for k in range(3)],format='csr')
        rhs=blocks.T@violation[bad]-fullreg@D.T.ravel()*.04
        diag=np.asarray(blocks.power(2).sum(axis=0)).ravel()+fullreg.diagonal()
        H=LinearOperator(fullreg.shape,matvec=lambda x:blocks.T@(blocks@x)+fullreg@x,dtype=np.float64)
        pre=LinearOperator(fullreg.shape,matvec=lambda x:x/diag,dtype=np.float64)
        delta,info=cg(H,rhs,M=pre,rtol=1e-4,maxiter=100)
        if not np.isfinite(delta).all():raise ValueError("Nonfinite source retained contact correction")
        delta=delta.reshape(3,-1).T
        norm=np.linalg.norm(delta,axis=1);delta*=np.minimum(1,.005/np.maximum(norm,1e-12))[:,None]
        D+=delta*.8
    p=(p0+V@D).astype(np.float32)
    after=goal-closest_surface(target_pts+W@D,T)[2]
    report={"witnesses":len(idx),"controls":n,"initial_violations":initial,"final_violations":int((after>0).sum()),
        "history":history,"max_adjustment_mm":float(np.linalg.norm(p-p0,axis=1).max()*1000)}
    if progress is not None:progress(f"Shared retained-skin pressure {initial} -> {report['final_violations']} witnesses.")
    def evaluate(points):
        keys,weights=_basis(points,origin,h)
        indexes=np.array([lookup.get(tuple(k),-1)for k in keys.reshape(-1,3)]).reshape(-1,64)
        return np.einsum("ni,nij->nj",weights*(indexes>=0),D[np.maximum(indexes,0)])
    return (p,report,evaluate) if return_field else (p,report)
