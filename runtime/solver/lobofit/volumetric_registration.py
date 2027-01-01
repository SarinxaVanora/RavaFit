"""Generic body-volume registration, independent of garment identity.

Every update is one smooth deformation in the currently mapped body volume.
Symmetric area-weighted surface distances constrain the body-to-body map,
while anatomical landmarks preserve homologous location. A conservative
Lipschitz bound on the spline displacement guarantees each incremental map
is injective. Garment vertices are query points only, never fit observations.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import open3d as o3d

def scene(v,f):
    s=o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(v,dtype='f4')),
                    o3d.core.Tensor(np.asarray(f,dtype='u4')))
    return s
def closest(s,p):
    r=s.compute_closest_points(o3d.core.Tensor(np.asarray(p,dtype='f4')))
    c=r['points'].numpy().astype(float); n=r['primitive_normals'].numpy().astype(float)
    return c,n,r['primitive_ids'].numpy().astype(int),r['primitive_uvs'].numpy().astype(float)
def surf_samples(v,f,limit=9000):
    tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2
    good=np.flatnonzero(area>1e-12);a=area[good]
    if len(good)>limit:
        # Deterministic area stratification, independent of triangulation.
        fi=good[np.searchsorted(np.cumsum(a),(np.arange(limit)+.5)*(a.sum()/limit))]
        w=np.full(limit,a.sum()/limit)
    else:fi=good;w=a
    return fi,w/w.sum()
def samples(v,f,fi):
    tri=v[f[fi]];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    return tri.mean(1),n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def grid(points,h,return_evaluator=False):
    lo=points.min(0)-3*h; X=(points-lo)/h;ij=np.floor(X).astype(int);u=X-ij
    dims=ij.max(0)+5;stride=np.array([dims[1]*dims[2],dims[2],1])
    basis=np.stack([(1-u)**3,3*u**3-6*u*u,-3*u**3+3*u*u+3*u+1,u**3],axis=2)/6
    basis[:,:,1]+=4/6
    keys=[];weights=[]
    for i in range(4):
      for j in range(4):
       for k in range(4):
        keys.append((ij+np.array([i-1,j-1,k-1]))@stride)
        weights.append(basis[:,0,i]*basis[:,1,j]*basis[:,2,k])
    keys=np.asarray(keys).T;w=np.asarray(weights).T;nodes=np.unique(keys);N=len(nodes)
    B=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(points)),64),np.searchsorted(nodes,keys).ravel())),shape=(len(points),N))
    coord=np.column_stack(np.unravel_index(nodes,tuple(dims)))
    def differences(order):
        rows=[];cols=[];vals=[];count=0
        for axis,step in enumerate(stride):
            ix=[np.searchsorted(nodes,nodes+j*step) for j in range(1,order+1)]
            ok=coord[:,axis]+order<dims[axis]
            for j,z in enumerate(ix,1):ok&=(z<N)&(nodes[np.minimum(z,N-1)]==nodes+j*step)
            ids=np.flatnonzero(ok);rr=np.arange(count,count+len(ids));count+=len(ids)
            for j,val in enumerate([1,-1] if order==1 else [1,-2,1]):
                rows.append(rr);cols.append(ids if j==0 else ix[j-1][ids]);vals.append(np.full(len(ids),val,dtype=int))
        if not rows:return sparse.csr_matrix((count,N))
        return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(count,N))
    D,D2=differences(1),differences(2)
    # Inactive coefficients have zero displacement. Include grid boundaries
    # in the global derivative bound, not merely adjacent active pairs.
    adjacent=[]
    for axis,step in enumerate(stride):
        for sg in (-1,1):
            neigh=nodes+sg*step
            idx=np.searchsorted(nodes,neigh)
            valid=(coord[:,axis]+sg>=0)&(coord[:,axis]+sg<dims[axis])&(idx<N)&(nodes[np.minimum(idx,N-1)]==neigh)
            adjacent.append((idx,valid))
    def bound(C):
        b=[]
        for axis in range(3):
            a=[]
            for ix,valid in adjacent[axis*2:axis*2+2]:
                delta=C.copy();delta[valid]-=C[ix[valid]]
                a.append(np.linalg.norm(delta,axis=1).max(initial=0)/h)
            b.append(max(a))
        return np.linalg.norm(b)
    if return_evaluator:
        # Evaluate the field with finite lattice support, in bounded-memory
        # chunks. Query coordinates do not define the body map or lattice.
        def evaluate(q,C,chunk=8192):
            q=np.asarray(q,float);out=np.zeros_like(q)
            for start in range(0,len(q),chunk):
                X=(q[start:start+chunk]-lo)/h;ij=np.floor(X).astype(int);u=X-ij
                basis=np.stack([(1-u)**3,3*u**3-6*u*u+4,-3*u**3+3*u*u+3*u+1,u**3],axis=2)/6
                dis=np.zeros((len(X),3))
                for i in range(4):
                  for j in range(4):
                   for k in range(4):
                    xyz=ij+np.array([i-1,j-1,k-1])
                    keys=xyz@stride;ix=np.searchsorted(nodes,keys)
                    valid=np.all((xyz>=0)&(xyz<dims),axis=1)&(ix<N)&(nodes[np.minimum(ix,N-1)]==keys)
                    w=basis[:,0,i]*basis[:,1,j]*basis[:,2,k]
                    dis[valid]+=w[valid,None]*C[ix[valid]]
                out[start:start+len(X)]=dis
            return out
        return B,D,D2,bound,evaluate
    return B,D,D2,bound

def register(source, target, mapped, anchors, anchor_targets, query, emit=print, steps=10):
    """source & target: arrays of (vertices,faces) per actual anatomical
    surface. mapped: initial mapped source surface, same vertex indexing.
    Query is the initial garment map, but never enters data constraints."""
    origin=[np.asarray(s,float) for s in mapped];cur=[s.copy() for s in origin]
    a=np.asarray(anchors,float).copy();g=np.asarray(query,float).copy()
    ap=np.asarray(anchor_targets,float)
    fsrc=[f for _,f in source];ftgt=[f for _,f in target]
    tv=[v for v,_ in target];target_scenes=[scene(v,f) for v,f in target]
    srcsample=[surf_samples(v,f) for v,f in source];tgtsample=[surf_samples(v,f) for v,f in target]
    target_samples=[samples(v,f,fi) for (v,f),(fi,w) in zip(target,tgtsample)]
    offsets=np.r_[0,np.cumsum([len(v) for v in cur])];nbody=offsets[-1]
    # Actual source extent, not body names, determines the field scale.
    height=np.ptp(np.vstack(tv),axis=0).max()
    h=float(np.clip(height*.025,.02,.045))
    def observations(c):
        pts=[];delta=[];weights=[];metrics=[]
        for i,(v,f,t,tf,ss,ts,(tp,tn),target_scene) in enumerate(zip(c,fsrc,tv,ftgt,srcsample,tgtsample,target_samples,target_scenes)):
            sp,sn=samples(v,f,ss[0]);cp,cn,_,_=closest(target_scene,sp)
            # Forward and reverse bidirectional surface distances rather than
            # garment material points, with area and normal confidence.
            rp,rn,_,_=closest(scene(v,f),tp)
            sf=cp-sp;sr=tp-rp
            df=np.linalg.norm(sf,axis=1);dr=np.linalg.norm(sr,axis=1)
            wf=ss[1];wr=ts[1]
            agf=np.clip((np.einsum('ij,ij->i',sn,cn)+.15)/.8,0,1)
            agr=np.clip((np.einsum('ij,ij->i',tn,rn)+.15)/.8,0,1)
            # Prefer normal displacement while retaining weak tangential drift
            # for unmatched body volume. No target->garment assignment.
            sf=.12*sf+.88*(sf*cn).sum(1)[:,None]*cn
            sr=.12*sr+.88*(sr*rn).sum(1)[:,None]*rn
            pts.extend((sp,rp));delta.extend((sf,sr))
            weights.extend((wf*agf,wr*agr))
            metrics.append([float(np.sqrt(np.sum(wf*df*df))*1000),float(np.sqrt(np.sum(wr*dr*dr))*1000)])
        return np.vstack(pts),np.vstack(delta),np.concatenate(weights),np.asarray(metrics)
    def score(metrics,ac):
        return float(np.mean(metrics**2)+.35*np.mean(np.sum((ac-ap)**2,axis=1))*1e6)
    cached_observations=observations(cur);before=cached_observations[3];anchor_before=float(np.median(np.linalg.norm(a-ap,axis=1))*1000)
    last=score(before,a);history=[last]
    # If native body correspondence already agrees, leave it completely alone.
    for it in range(steps):
        # The accepted line-search candidate is already evaluated on this exact
        # body array. Reuse its full correspondences, not a stale approximation.
        p,d,w,_=cached_observations;n=len(p)
        # Fixed area weights mean each native region contributes equally.
        # Control pairs retain structural position, especially in ambiguous
        # folds/junctions where surface distance alone permits sliding.
        control_weight=np.full(len(a),.7*len(cur)/len(a))
        # Robust controls still resist local surface sampling outliers.
        control_weight*=np.minimum(1,.012/np.maximum(np.linalg.norm(ap-a,axis=1),1e-9))
        P=np.vstack([p,a,*cur,g]); B,D,D2,bound=grid(P,h)
        obs=B[:n+len(a)];W=np.r_[w,control_weight];desired=np.vstack([d,ap-a])
        # Scale regularization relative to average observation mass per node.
        mass=W.sum()/B.shape[1]
        R=mass*(.05*sparse.eye(B.shape[1])+1.0*(D.T@D)+4.0*(D2.T@D2))
        Y=obs.T@(obs.multiply(W[:,None]))+R
        C=spsolve(Y.tocsc(),obs.T@(desired*W[:,None]))
        # Each update x -> x + u(x) is injective when ||grad u|| < 1.
        lip=bound(C);scale=min(1,.35/max(lip,1e-12));disp=B@C
        acc=False
        for _ in range(7):
            z=P+disp*scale;ast=z[n:n+len(a)];body=z[n+len(a):n+len(a)+nbody]
            new=[body[offsets[i]:offsets[i+1]] for i in range(len(cur))]
            candidate_observations=observations(new);m=candidate_observations[3];value=score(m,ast)
            if value<last*(1-1e-5):
                cur,a,g=new,ast,z[-len(g):];cached_observations=candidate_observations;last=value;history.append(last);acc=True
                emit(f'iteration {it+1}: body rms {np.mean(m):.3f} mm, objective {value:.3f}, Lipschitz <= {lip*scale:.4f}')
                break
            scale*=.5
        if not acc:break
    after=cached_observations[3]
    report=dict(before_rms_mm=before.tolist(),after_rms_mm=after.tolist(),objective=history,anchor_median_before_mm=anchor_before,anchor_median_after_mm=float(np.median(np.linalg.norm(a-ap,axis=1))*1000),field_cell_mm=h*1000)
    return g,cur,a,report
