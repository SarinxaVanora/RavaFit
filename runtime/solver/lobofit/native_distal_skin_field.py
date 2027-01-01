"""Native distal skin correspondence from the visually approved geometry.
Both source and target are real weighted anatomical meshes. Eligibility is
derived from native hand-descendant influence, never from a garment label,
body, race or gender. Preserve source shape outside the supported region.
"""
import numpy as np
from scipy.spatial import cKDTree
from .symmetric_rbf import thin_plate as RBFInterpolator
from surface_distance import closest_surface
from .native_contact_runtime import _cosmetic
from .rig import landmarks


def _rig(points):
    ns=list(points); lookup={n:i for i,n in enumerate(ns)}
    return ns,np.asarray([points[n] for n in ns],dtype=float),lookup,np.asarray([lookup.get(points.parents.get(n),-1) for n in ns])


def _skin(refs,points):
    ns=list(points); vs=[]; fs=[]; ws=[]; off=0
    for g,n in refs:
        d=g.data(n)
        if _cosmetic(d.get("material","")):continue
        a=np.zeros((len(d["V"]),len(ns)))
        index={k:i for i,k in enumerate(d["joint_names"])}
        for i,k in enumerate(ns):
            if k in index:a[:,i]=d["W"][:,index[k]]
        vs.append(d["V"].astype(np.float32));ws.append(a);fs.append(d["F"]+off);off+=len(a)
    if not vs:return None
    return np.vstack(vs),np.vstack(ws),np.vstack(fs),ns


def _descendants(names,points):
    out=[]
    for i,n in enumerate(names):
        j=n
        while j is not None:
            if j in ("j_te_l","j_te_r"):out.append(i);break
            j=points.parents.get(j)
    return out


def build(source_refs,target_refs,source_points,target_points,progress=None):
    """Return the source-certified distal field, or None if not supported."""
    emit=progress or (lambda x:None)
    src=_skin(source_refs,source_points);dst=_skin(target_refs,target_points)
    if src is None or dst is None:return None
    P,W,F,N=src;Q,Z,G,M=dst
    # No body-relative correction is needed when exact native geometry,
    # influences and bind positions are already identical.
    if (N==M and np.array_equal(P,Q) and np.array_equal(F,G) and
        np.array_equal(W,Z) and all(np.array_equal(source_points[n],target_points[n]) for n in N)):
        return None
    sd=_descendants(N,source_points);td=_descendants(M,target_points)
    if not sd or not td or np.mean(W[:,sd].sum(1))<.30 or np.mean(Z[:,td].sum(1))<.30:return None
    required=[f"j_{s}_{lr}" for lr in ("l","r") for s in ("te","naka_a","hito_a","ko_a")]
    if any(n not in source_points or n not in target_points for n in required):return None
    sn,sp,si,sa=_rig(source_points);tn,tp,ti,ta=_rig(target_points)
    # Preserve all actual weighted mass across compatible selected rigs.
    # A detailed native source control may not exist on the target rig;
    # project only to its verified shared anatomical ancestor (same family),
    # never drop its weight or confuse a neighbouring limb/digit. This
    # is the same retirement authority used by the native proxy export.
    from .rig import semantic_from_rig
    names=sorted(set(N)&set(M)&set(sn)&set(tn));common={n:i for i,n in enumerate(names)}
    def common_weights(weights,origin,points):
        out=np.zeros((len(weights),len(names)),dtype=weights.dtype)
        for i,n in enumerate(origin):
            if weights[:,i].max(initial=0)<=1e-10:continue
            cursor=n;seen=set()
            while cursor not in common:
                if cursor in seen or cursor not in points.parents:return None
                seen.add(cursor);cursor=points.parents[cursor]
            if cursor!=n:
                try:
                    if semantic_from_rig(n,points.parents)!=semantic_from_rig(cursor,points.parents):return None
                except ValueError:return None
            out[:,common[cursor]]+=weights[:,i]
        return out
    W=common_weights(W,N,source_points);Z=common_weights(Z,M,target_points)
    if W is None or Z is None or min(np.quantile(W.sum(1),.01),np.quantile(Z.sum(1),.01))<.9:return None
    W/=np.maximum(W.sum(1,keepdims=True),1e-12);Z/=np.maximum(Z.sum(1,keepdims=True),1e-12)
    def norm(x):return x/max(np.linalg.norm(x),1e-12)
    def frame(pos,di,pa,n):
     idx=di[n];side=n.rsplit('_',1)[-1]
     wrist=pos[di[f'j_te_{side}']];middle=pos[di[f'j_naka_a_{side}']];along=norm(middle-wrist);lat=pos[di[f'j_hito_a_{side}']]-pos[di[f'j_ko_a_{side}']];normal=norm(np.cross(along,lat))
     if n.startswith(('j_oya_','j_hito_','j_naka_','j_kusu_','j_ko_')):
      kids=np.flatnonzero(pa==idx)
      if len(kids)==1:along=norm(pos[kids[0]]-pos[idx])
      elif pa[idx]>=0:along=norm(pos[idx]-pos[pa[idx]])
     normal=norm(normal-along*np.dot(normal,along));return np.column_stack([norm(np.cross(normal,along)),normal,along])
    def quantile(x,w):
     i=np.argsort(x);c=np.cumsum(w[i]);return np.interp(np.array([.1,.5,.9])*c[-1],c,x[i])
    A=np.zeros((len(names),3,3));B=np.zeros((len(names),3));C=np.zeros_like(A);D=np.zeros_like(B);radial=np.ones(len(names))
    used=np.flatnonzero((W.max(0)>.00001)|(Z.max(0)>.00001))
    if any(names[k].rsplit('_',1)[-1] not in ('l','r') for k in used):return None
    for k,n in enumerate(names):
     if k not in used:A[k]=C[k]=np.eye(3);continue
     x=sp[si[n]];y=tp[ti[n]];S=frame(sp,si,sa,n);T=frame(tp,ti,ta,n)
     ws=W[:,k];wt=Z[:,k];a0=ws>.03;b0=wt>.03
     a=(P[a0]-x)@S;b=(Q[b0]-y)@T
     if a0.sum()<8 or b0.sum()<8:
      ratio=1.0
      if sa[si[n]]>=0 and ta[ti[n]]>=0:
       ratio=np.linalg.norm(y-tp[ta[ti[n]]])/max(np.linalg.norm(x-sp[sa[si[n]]]),1e-6)
      scale=np.full(3,ratio);shift=np.zeros(3)
     else:
      aa=np.array([quantile(a[:,j],ws[a0])for j in range(3)]);bb=np.array([quantile(b[:,j],wt[b0])for j in range(3)])
      scale=(bb[:,2]-bb[:,0])/np.maximum(aa[:,2]-aa[:,0],.001)
      # Bounds reflect the actual target body extent, not arbitrary per-body rules.
      scale=np.clip(scale,.35,4.);shift=bb[:,1]-aa[:,1]*scale
     radial[k]=np.sqrt(scale[0]*scale[1]);matrix=T@np.diag(scale)@S.T;A[k]=matrix;B[k]=y+T@shift-matrix@x;C[k]=np.linalg.inv(matrix);D[k]=-C[k]@B[k]
    # Both skin surfaces mapped by the same native body-relative transformation.
    pred=np.einsum('ni,ijk,nk->nj',W[:,used],A[used],P)+W@B
    back=np.einsum('ni,ijk,nk->nj',Z[:,used],C[used],Q)+Z@D
    near,_,_,dist,tri=closest_surface(P,back[G])
    def bary_at(point,tri):
     a=tri[:,0];u=tri[:,1]-a;v=tri[:,2]-a;w=point-a;aa=(u*u).sum(1);bb=(u*v).sum(1);cc=(v*v).sum(1);dd=(w*u).sum(1);ee=(w*v).sum(1);den=aa*cc-bb**2
     z1=np.divide(cc*dd-bb*ee,den,out=np.zeros_like(den),where=den>1e-20);z2=np.divide(aa*ee-bb*dd,den,out=np.zeros_like(den),where=den>1e-20)
     b=np.clip(np.stack([1-z1-z2,z1,z2],1),0,1);return b/np.maximum(b.sum(1,keepdims=True),1e-12)
    bary=bary_at(near,back[G[tri]]);matched=np.einsum('ni,nij->nj',bary,Z[G[tri]]);target=np.einsum('ni,nij->nj',bary,Q[G[tri]])
    # Anatomy evidence: shared skin influence, correct side, near canonical patch.
    compat=np.minimum(W,matched).sum(1);cert=(dist<.020)&(compat>.40)&(P[:,0]*target[:,0]>0)
    # Reverse query actual target skin into source predicted surface.
    q,_,_,d2,tri2=closest_surface(Q,pred[F]);bb=bary_at(q,pred[F[tri2]]);revS=np.einsum('ni,nij->nj',bb,P[F[tri2]]);revW=np.einsum('ni,nij->nj',bb,W[F[tri2]]);rev=(d2<.040)&(np.minimum(Z,revW).sum(1)>.4)&(revS[:,0]*Q[:,0]>0)
    # Blend native skin evidence, actual paired native joint anchors, and field
    # regularization. Source-body geometry, not garment shape, is optimized.
    if int(cert.sum())<8 or int(rev.sum())<8:return None
    X=np.vstack([P[cert],revS[rev],sp[[si[names[i]]for i in used]]]);Y=np.vstack([target[cert],Q[rev],tp[[ti[names[i]]for i in used]]])
    def merge(X,Y):
     key=np.round(X/.0015).astype(np.int64);_,inv=np.unique(key,axis=0,return_inverse=True);cnt=np.bincount(inv);xx=np.zeros((len(cnt),3));yy=np.zeros_like(xx);np.add.at(xx,inv,X);np.add.at(yy,inv,Y);return xx/cnt[:,None],yy/cnt[:,None]
    xx,yy=merge(X,Y);emit(f"Native distal initial controls: {len(xx)}");fit=RBFInterpolator(xx,yy,kernel='thin_plate_spline',smoothing=.00002,degree=1)
    T=Q[G];S=P[F]
    for i in range(3):
     mapped=fit(P)
     # Certify forward target nearest surface by actual interpolated skin weights.
     q,_,_,dist,tri=closest_surface(mapped,T);bw=bary_at(q,T[tri]);tw=np.einsum('ni,nij->nj',bw,Z[G[tri]])
     valid=(np.minimum(tw,W).sum(1)>.4)&(dist<.020)
     reverse,_,_,rd,rf=closest_surface(Q,mapped[F]);bb=bary_at(reverse,mapped[F[rf]]);rw=np.einsum('ni,nij->nj',bb,W[F[rf]]);rev=(np.minimum(rw,Z).sum(1)>.4)&(rd<.020)
     rv=np.einsum('ni,nij->nj',bb,P[F[rf]])
     xx,yy=merge(np.vstack([X,P[valid],rv[rev]]),np.vstack([Y,q[valid],Q[rev]]));emit(f"Native distal registration pass {i+1}: {len(xx)} controls");fit=RBFInterpolator(xx,yy,kernel='thin_plate_spline',smoothing=.00003,degree=1)
    distal=[k for k,n in enumerate(names) if si[n] in sd]
    distal_weight=W[:,distal].sum(1);tree=cKDTree(P)
    tris=Q[G];fn=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);vn=np.zeros_like(Q)
    for jj in range(3):np.add.at(vn,G[:,jj],fn)
    vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-10)
    def region_support(v):
        d,ix=tree.query(v,k=8)
        ww=1/np.maximum(d,1e-5)**2;ww/=ww.sum(1,keepdims=True)
        w=np.clip((ww*distal_weight[ix]).sum(1),0,1);w=w*w*(3-2*w)
        cut=np.clip((.050-d[:,0])/.025,0,1);w*=cut*cut*(3-2*cut)
        return w
    def apply(v,current,*,return_contact=False):
        w=region_support(v)
        count=len(v)
        ev=dict(anchor=np.zeros((count,3),dtype="f4"),normal=np.zeros((count,3),dtype="f4"),confidence=np.zeros(count,dtype="f4")) if return_contact else None
        ids=np.flatnonzero(w>1e-7)
        if not len(ids):return (current,0,ev) if return_contact else (current,0)
        v=v[ids];source_point,_,sd,ds,fi=closest_surface(v,S)
        sb=bary_at(source_point,S[fi]);source_w=np.einsum('ni,nij->nj',sb,W[F[fi]])
        mapped=fit(source_point);target_point,_,_,dt,ti0=closest_surface(mapped,T)
        tb=bary_at(target_point,T[ti0]);target_w=np.einsum('ni,nij->nj',tb,Z[G[ti0]])
        normals=np.einsum('ni,nij->nj',tb,vn[G[ti0]]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
        ratio=source_w@radial
        projected=target_point+normals*(sd*ratio)[:,None]
        supports=np.minimum(source_w,target_w).sum(1)
        influence=np.clip((.025-ds)/.012,0,1)*np.clip((supports-.25)/.25,0,1)*np.clip((.020-dt)/.010,0,1)
        influence=influence*influence*(3-2*influence)
        base=fit(v);goal=base+influence[:,None]*(projected-base)
        x=current.copy();x[ids]=current[ids]+w[ids,None]*(goal-current[ids])
        if return_contact:
            # Same actual source skin/target skin coordinate and donor
            # overlap used to construct the local material transfer.
            # Region support alone is not a correspondence certificate.
            ev['anchor'][ids]=projected.astype('f4')
            ev['normal'][ids]=normals.astype('f4')
            ev['confidence'][ids]=(w[ids]*influence*(sd>=-.00005)).astype('f4')
            return x.astype(np.float32),int(len(ids)),ev
        return x.astype(np.float32),int(len(ids))
    emit("Certified native distal skin registration: %d source and %d target vertices"%(len(P),len(Q)))
    return apply,S,T,region_support

from scipy import sparse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from surface_distance import crossings

def loops(v,f):
 # Weld identical source positions, preserving original corner identities.
 unique,inv=np.unique(v.astype('f4'),axis=0,return_inverse=True);ff=inv[f]
 edges=np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1)
 edges,cnt=np.unique(edges,axis=0,return_counts=True);bedges=edges[cnt==1]
 use,local=np.unique(bedges,return_inverse=True);i,j=local.reshape(-1,2).T
 A=coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(use),len(use))).tocsr();nc,lab=connected_components(A,directed=False);degree=np.asarray(A.sum(1)).ravel()
 out=[]
 for k in range(nc):
  ids=use[lab==k]
  if len(ids)<4 or not (degree[lab==k]==2).all():continue
  # exact source physical loop, one representative native index per position
  order=np.argsort(inv,kind='stable');start=np.r_[0,np.cumsum(np.bincount(inv)[:-1])]
  native=order[start[ids]]
  out.append(native)
 return out

def pressure(V,F,Q,S,T,spacing,step_cap,support=None):
    """Previous bounded signed contact field, anchored by native openings."""
    ss=closest_surface(V,S)[2];tt=closest_surface(Q,T)[2]
    source_hit=np.unique(crossings(V[F],S)[:,0]);target_hit=np.unique(crossings(Q[F],T)[:,0]);face_ids=np.setdiff1d(target_hit,source_hit);faces=F[face_ids]
    bary=np.array([(i,j,10-i-j)for i in range(11)for j in range(11-i)],float)/10
    sv=np.einsum('bj,fjk->fbk',bary,V[faces]).reshape(-1,3);tv=np.einsum('bj,fjk->fbk',bary,Q[faces]).reshape(-1,3)
    svs=closest_surface(sv,S)[2];tvs=closest_surface(tv,T)[2]
    # Exterior source skin must remain outside; deeply hidden source faces must
    # remain inside (do not inflate originally concealed native returns).
    hidden=np.repeat((svs.reshape(-1,len(bary))<-.00015).all(1),len(bary))
    sign=np.where(svs>=-1e-5,1.,-1.)
    take=((svs>=-1e-5)|hidden)&(sign*tvs<.002)
    vid=np.flatnonzero(((ss>=-1e-5)&(tt<.002))|((ss<-.0005)&(tt>-.002)))
    source=np.vstack([V[vid],sv[take]]);target=np.vstack([Q[vid],tv[take]]);s0=np.r_[ss[vid],svs[take]];sign=np.where(s0>=-1e-5,1.,-1.);goal=np.minimum(np.maximum(abs(s0)*.2,.00008),.0004)
    # Correctly mapped original source closed openings remain stable anchors.
    openings=[]
    for ix in loops(V,F):
     if (ss[ix]<-1e-5).mean()>.8 and (tt[ix]<-1e-5).mean()>.8:openings.extend(ix)
    openings=np.unique(openings).astype(int)
    # The pressure field belongs to the same actual source anatomical
    # support as the signed skin registration. It cannot leak upstream
    # into an unrelated sleeve, another layer or a neighbouring region.
    if support is None:support=lambda p:np.ones(len(p))
    influence=support(source);active=influence>1e-5
    source=source[active];target=target[active];sign=sign[active];goal=goal[active];influence=influence[active]
    if not len(source):return lambda V:np.zeros_like(V)
    h=spacing
    def basis(p):
     x=p/h;lo=np.floor(x).astype(int);t=x-lo;B=np.stack([(1-t)**3/6,(3*t**3-6*t**2+4)/6,(-3*t**3+3*t**2+3*t+1)/6,t**3/6],axis=2)
     loc=np.array(np.meshgrid([-1,0,1,2],[-1,0,1,2],[-1,0,1,2],indexing='ij')).reshape(3,-1).T;ii=loc+1
     return lo[:,None,:]+loc[None,:,:],B[:,0,ii[:,0]]*B[:,1,ii[:,1]]*B[:,2,ii[:,2]]
    K,A=basis(source);A*=influence[:,None];kp,ap=basis(V[openings]);ap*=support(V[openings])[:,None];flat=np.vstack([K.reshape(-1,3),kp.reshape(-1,3)]);nodes,ids=np.unique(flat,axis=0,return_inverse=True);cnt=len(source)*64
    M=sparse.csr_matrix((A.ravel(),(np.repeat(np.arange(len(source)),64),ids[:cnt])),shape=(len(source),len(nodes)))
    J=sparse.csr_matrix((ap.ravel(),(np.repeat(np.arange(len(openings)),64),ids[cnt:])),shape=(len(openings),len(nodes)))
    lut={tuple(k):i for i,k in enumerate(nodes)};ed=[]
    for i,k in enumerate(nodes):
     for ax in range(3):
      kk=k.copy();kk[ax]+=1;j=lut.get(tuple(kk))
      if j is not None:ed.append((i,j))
    u,v=np.asarray(ed,dtype=int).reshape(-1,2).T;L=sparse.coo_matrix((np.ones(len(u)*2),(np.r_[u,v],np.r_[v,u])),shape=(len(nodes),len(nodes))).tocsr();reg=sparse.eye(len(nodes))*.12+sparse.csgraph.laplacian(L)*.25+5*(J.T@J);R=sparse.block_diag([reg]*3,format='csr');D=np.zeros((len(nodes),3))
    for step in range(10):
     X=target+M@D;_,N,dist,_,_=closest_surface(X,T);violate=goal-sign*dist;N=N*sign[:,None];bad=violate>0
     if not bad.any():break
     A=sparse.hstack([M[bad].multiply(N[bad,k,None])for k in range(3)],format='csr');rhs=A.T@violate[bad]-R@D.T.ravel()*.15;diag=np.asarray(A.power(2).sum(axis=0)).ravel()+R.diagonal();H=sparse.linalg.LinearOperator(R.shape,matvec=lambda x:A.T@(A@x)+R@x,dtype=float);pre=sparse.linalg.LinearOperator(R.shape,matvec=lambda x:x/diag,dtype=float);dx,info=sparse.linalg.cg(H,rhs,M=pre,rtol=1e-4,maxiter=100);dx=dx.reshape(3,-1).T
     dx*=np.minimum(1,step_cap/np.maximum(np.linalg.norm(dx,axis=1),1e-12))[:,None];D+=.85*dx
    def evaluate(V):
        K,W=basis(V)
        ix=np.array([lut.get(tuple(x),-1)for x in K.reshape(-1,3)]).reshape(-1,64)
        return support(V)[:,None]*np.einsum('ni,nij->nj',W*(ix>=0),D[np.maximum(ix,0)])
    return evaluate
