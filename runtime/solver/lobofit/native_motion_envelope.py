"""Small shared source-space clearance corrections for weight-infeasible
native body and layer motion. No item, race, gender or animation labels
select the field. Actual source-visible posed witnesses are the authority.
The rest and whole-outfit native motion guards own acceptance.
"""
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from surface_distance import closest_surface
from .shared_motion_donor import _combine
from .native_visible_weight_refine import independent_source_regions
from .contact_delta import new_pairs
from .local_check import _self_delta
from .seams import cross_domain_edges,seam_groups


def _effective(W,probe):
    """Weighted native linear map of a small rest displacement."""
    if probe is None:return np.broadcast_to(np.eye(3),(len(W),3,3))
    if probe[0]=='compound':return np.einsum('ni,ijk->njk',W,probe[1][:,:3,:3])
    _,_,cols,R,_=probe
    return np.eye(3)[None,:,:]+W[:,cols].sum(1)[:,None,None]*(R-np.eye(3))


def _joined_groups(domains,source_names):
    return seam_groups(cross_domain_edges({k:dict(d,W=d['WS'],joint_names=source_names)
                                          for k,d in domains.items()}),domains)


def _join_deltas(delta,groups):
    for group in groups:
        # No movement of an unselected physical source chart.
        q=np.mean([delta[k][i]for k,i in group],axis=0) if all(k in delta for k,i in group) else np.zeros(3)
        for k,i in group:
            if k in delta:delta[k][i]=q


def propose(domains,current,retained_source,retained_target,source_names,
            poses,keys,offsets,witnesses,*,max_mm=2.5,progress=None):
    """Solve a bounded joint body/layer clearance field, not another fit.

    Per-influence articulation matrices map the same small rest-space
    displacement into each valid native pose. Source-space compact cubic
    basis functions carry the displacement coherently across garment layers.
    """
    ss=_combine(retained_source.values());tt=_combine(retained_target.values())
    if ss is None or tt is None or not witnesses:return {},{'status':'no_actual_motion_clearance_witness'}
    keys=list(keys);offsets=np.asarray(offsets);Nfaces=int(offsets[-1])
    S=ss[0][ss[1]];T=tt[0][tt[1]]
    def decode(i):
        j=int(np.searchsorted(offsets,i,side='right')-1);return keys[j],int(i-offsets[j])
    rows={}
    for pi,face,other,ba,bb,n,need in witnesses:
        if need<=0 or not np.isfinite(need):continue
        k,i=decode(face);f=domains[k]['F'][i];point=ba@domains[k]['V'][f]
        if other<Nfaces:
            j,l=decode(other);g=domains[j]['F'][l]
            if independent_source_regions(domains[k],domains[j],f,g):continue
        else:j=None;g=None
        slot=(pi,k,i,other,tuple(np.round(n*4).astype(int)))
        found=rows.get(slot)
        if found is None or need>found[-2]:rows[slot]=(pi,k,f,ba,j,g,bb,n,need,point)
    if not rows:return {},{'status':'no_supported_visible_contact'}
    observations=list(rows.values());points=np.array([r[-1]for r in observations])
    source_evidence=closest_surface(points,S)
    supported=(source_evidence[2]>=-.00005)&(source_evidence[3]<.035)
    observations=[r for r,v in zip(observations,supported)if v or r[4] is not None]
    if not observations:return {},{'status':'no_source_exterior_contact'}
    allV=np.vstack([domains[k]['V']for k in keys]);allQ=np.vstack([domains[k]['Q']for k in keys])
    scale=np.ptp(allQ[:,1])/max(np.ptp(allV[:,1]),1e-6)
    cap=min(max_mm,max_mm*max(scale,.4))
    H=.012;origin=allV.min(0)-3*H;shape=np.ceil((allV.max(0)-origin)/H).astype(int)+4
    stride=np.array([shape[1]*shape[2],shape[2],1]);offset=np.array([(i,j,k)for i in range(4)for j in range(4)for k in range(4)])
    def stencil(v):
        x=(v-origin)/H;base=np.floor(x).astype(int)-1;u=x-np.floor(x)
        w=np.stack(((1-u)**3,(3*u**3-6*u**2+4),(-3*u**3+3*u**2+3*u+1),u**3),axis=2)/6
        return ((base[:,None,:]+offset[None,:,:])*stride).sum(2),w[:,0,offset[:,0]]*w[:,1,offset[:,1]]*w[:,2,offset[:,2]]
    seeds=np.vstack([domains[k]['V'][f]for pi,k,f,ba,j,g,bb,n,need,p in observations]+
                    [domains[j]['V'][g]for pi,k,f,ba,j,g,bb,n,need,p in observations if j is not None])
    active=np.unique(stencil(seeds)[0]);N=len(active)
    B={}
    for k in keys:
        ids,w=stencil(domains[k]['V']);ix=np.searchsorted(active,ids)
        valid=(ix<N)&(active[np.minimum(ix,N-1)]==ids);r,c=np.where(valid&(w>1e-12))
        B[k]=sparse.coo_matrix((w[r,c],(r,ix[r,c])),shape=(len(ids),N)).tocsr()
    rr=[];cc=[];vv=[];rhs=[]
    def contribute(row,k,ix,ba,n,probe,sign=1.):
        M=_effective(current[k][ix],probe);normal=np.einsum('nij,i->nj',M,n)*ba[:,None]*sign
        for u,i in enumerate(ix):
            z=B[k].getrow(i)
            for axis in range(3):
                if not len(z.indices):continue
                rr.extend([row]*len(z.indices));cc.extend((z.indices*3+axis).tolist());vv.extend((z.data*normal[u,axis]).tolist())
    layer_count=0
    for pi,k,f,ba,j,g,bb,n,need,p in observations:
        contribute(len(rhs),k,f,ba,n,poses[pi][1])
        if j is not None:
            contribute(len(rhs),j,g,bb,n,poses[pi][1],-1.);layer_count+=1
        rhs.append(need*1000)
    visible=len(rhs)
    # Protect the original authored exterior standoff, on actual native skin.
    for k in keys:
        d=domains[k];ix=np.flatnonzero(B[k].getnnz(axis=1)>0)
        if not len(ix):continue
        a=closest_surface(d['V'][ix],S);b=closest_surface(d['Q'][ix],T)
        valid=(a[2]>=-.00005)&(a[3]<.014)&(b[3]<.020)
        for i,n,need in zip(ix[valid],b[1][valid],np.clip(a[2][valid]*.75,.00018,.001)-b[2][valid]):
            contribute(len(rhs),k,[i],np.ones(1),n,None);rhs.append(need*1000)
    A=sparse.coo_matrix((vv,(rr,cc)),shape=(len(rhs),3*N)).tocsr();rhs=np.asarray(rhs)
    i=[];j=[]
    for ix,key in enumerate(active):
        for step in stride:
            n=np.searchsorted(active,key+step)
            if n<N and active[n]==key+step:i.extend([ix,n]);j.extend([n,ix])
    L=sparse.coo_matrix((np.ones(len(i)),(i,j)),shape=(N,N)).tocsr();L=sparse.diags(np.asarray(L.sum(1)).ravel())-L
    R=sparse.kron(.30*sparse.eye(N)+1.2*L,sparse.eye(3),format='csr')
    weight=np.ones(len(rhs));weight[visible:]*=1.2
    def fun(x):
        deficit=np.minimum(A@x-rhs,0);return .5*x@(R@x)+8*float(np.dot(weight*deficit,deficit))
    def jac(x):
        deficit=np.minimum(A@x-rhs,0);return R@x+16*A.T@(weight*deficit)
    zero=np.zeros(3*N);x=minimize(fun,zero,jac=jac,method='L-BFGS-B',
        bounds=[(-2.,2.)]*(3*N),options={'maxiter':100,'ftol':1e-8}).x.reshape(N,3)
    delta={k:(B[k]@x)/1000 for k in keys}
    mx=max(np.linalg.norm(v,axis=1).max(initial=0)for v in delta.values())
    if mx>cap/1000:delta={k:v*(cap/1000/mx)for k,v in delta.items()}
    _join_deltas(delta,_joined_groups(domains,source_names))
    q={k:(domains[k]['Q']+v).astype(np.float32)for k,v in delta.items()}
    q={k:v for k,v in q.items()if not np.array_equal(v,domains[k]['Q'])}
    report=dict(status='bounded_motion_clearance_proposal' if q else 'no_clearance_delta',
        body_constraints=visible-layer_count,layer_constraints=layer_count,rest_constraints=len(rhs)-visible,
        controls=N,max_mm=float(max((np.linalg.norm(v-domains[k]['Q'],axis=1).max()*1000 for k,v in q.items()),default=0)),
        objective_before=float(fun(zero)),objective_after=float(fun(x.ravel())))
    if progress:progress(f'Bounded native motion clearance: {visible} joint contact witnesses, {report["max_mm"]:.2f} mm maximum rest offset.')
    return q,report


def _rest_violations(domains,candidate,groups):
    """Exact layer/self/winding and physical source seam preservation."""
    keys=list(domains);bad={k:set()for k in keys}
    def q(k):return candidate.get(k,domains[k]['Q'])
    for a,b in combinations(keys,2):
        if a not in candidate and b not in candidate:continue
        fa,fb=domains[a]['F'],domains[b]['F'];extra=new_pairs(domains[a]['Q'][fa],domains[b]['Q'][fb],q(a)[fa],q(b)[fb])
        if extra:
            x,y=np.asarray(sorted(extra),int).T;bad[a].update(fa[x].ravel().tolist());bad[b].update(fb[y].ravel().tolist())
    for k,v in candidate.items():
        d=domains[k];f=d['F'];a=d['Q'][f];b=v[f];m=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);n=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]);flip=(np.linalg.norm(m,axis=1)>1e-12)&(np.sum(m*n,axis=1)<=0)
        if flip.any():bad[k].update(f[flip].ravel().tolist())
        extra=_self_delta(a.astype(float),b.astype(float),f)
        if extra:bad[k].update(f[np.asarray(list(extra)).ravel()].ravel().tolist())
    for group in groups:
        k,i=group[0]
        for j,l in group[1:]:
            if np.linalg.norm(q(k)[i]-q(j)[l])>max(1e-7,np.linalg.norm(domains[k]['Q'][i]-domains[j]['Q'][l])+1e-7):
                bad[k].add(i);bad[j].add(l)
    return bad


def _body_rest_violations(domains,positions,S,T):
    bad={}
    for k,v in positions.items():
        d=domains[k];changed=np.flatnonzero(np.linalg.norm(v-d['Q'],axis=1)>1e-7)
        if not len(changed):continue
        source=closest_surface(d['V'][changed],S);before=closest_surface(d['Q'][changed],T);after=closest_surface(v[changed],T)
        exterior=(source[2]>=-.00005)&(source[3]<.020)&(after[3]<.035)
        hidden=(source[2]<-.00005)&(source[3]<.014)&(before[2]<-.00005)&(after[3]<.035)
        newext=exterior&(after[2]<np.minimum(before[2],-.00008)-.00015)
        newhid=hidden&(after[2]>np.maximum(before[2],.00008)+.00015)
        if np.any(newext|newhid):bad[k]=set(changed[newext|newhid].tolist())
    return bad


def guard_rest(domains,positions,source_names,*,rounds=5,progress=None,retained_source=None,retained_target=None):
    """Attenuate a source-space pressure field to prevent new rest-layer,
    self-intersection, winding and seam damage. No refit or per-item rule."""
    groups=_joined_groups(domains,source_names)
    delta={k:v-domains[k]['Q']for k,v in positions.items()}
    ss=_combine(retained_source.values())if retained_source else None;tt=_combine(retained_target.values())if retained_target else None
    S=ss[0][ss[1]]if ss is not None else None;T=tt[0][tt[1]]if tt is not None else None
    for epoch in range(rounds):
        _join_deltas(delta,groups)
        q={k:(domains[k]['Q']+v).astype(np.float32)for k,v in delta.items()}
        q={k:v for k,v in q.items()if not np.array_equal(v,domains[k]['Q'])}
        bad=_rest_violations(domains,q,groups)
        if S is not None and T is not None:
            for k,ids in _body_rest_violations(domains,q,S,T).items():bad[k].update(ids)
        count=sum(map(len,bad.values()))
        if progress:progress(f'Bounded clearance rest guard {epoch}: {count} affected source vertices.')
        if not count:return q
        seeds=np.vstack([domains[k]['V'][list(ids)]for k,ids in bad.items()if ids]);tree=cKDTree(seeds);radius=.005+.003*epoch
        for k,v in delta.items():
            p=np.clip(tree.query(domains[k]['V'])[0]/radius,0,1);v*=((p*p*(3-2*p))[:,None])
    return {}


def verify_rest(domains,positions,source_names,retained_source,retained_target):
    """Never promote motion clearance that creates new rest geometry damage
    or materially worsens source-relative exterior/hidden anatomy."""
    if any(_rest_violations(domains,positions,_joined_groups(domains,source_names)).values()):return False
    ss=_combine(retained_source.values());tt=_combine(retained_target.values())
    if ss is None or tt is None:return False
    from .native_clearance_gate import witnesses,clearance_status
    S=ss[0][ss[1]];T=tt[0][tt[1]]
    for k,v in positions.items():
        if clearance_status(witnesses(domains[k],v,S,T))=='failed':return False
    return not any(_body_rest_violations(domains,positions,S,T).values())
