"""Source-certified hidden returns within the shared native rest stage."""
import numpy as np
from .authored_signed_region import finish_hidden
from .contact_delta import new_pairs
from .local_check import _self_delta
from .seams import cross_domain_edges
from surface_distance import closest_surface,crossed_faces


def refine(domains, fitted, skinS, skinT, *, locked=(), progress=None):
    locked=set(locked);base={k:v.copy()for k,v in fitted.items()};out=dict(base);report={}
    welded={k:set()for k in domains}
    for a,i,b,j in cross_domain_edges(domains):welded[a].add(i);welded[b].add(j)
    for k,d in domains.items():
        model=k[0]
        if model not in skinS or model not in skinT or k in locked:continue
        v,f=d['V'],d['F'];q=out[k];S,T=skinS[model],skinT[model]
        ss=closest_surface(v,S)[2];source=set(crossed_faces(v[f],S).tolist())
        old=set(crossed_faces(q[f],T).tolist())-source;ids=np.asarray(sorted(old),int)
        if not len(ids)or not (ss[f[ids]]<-1e-5).all(1).any():continue
        x=finish_hidden(v,f,q,S,T)
        limit=max(.005,float(np.ptp(T[:,:,1]))*.004)
        # Keep the safe source-welded fans from the original signed return
        # proposal, rather than discard a useful local fix because a distant
        # fan crossed its neighbor. No new geometry is invented here.
        _,iv=np.unique(np.c_[v.astype('f4'),q.astype('f4')],axis=0,return_inverse=True);iv=iv.reshape(-1)
        x=x.copy();old_tri=q[f]
        def defects(x):
            after=set(crossed_faces(x[f],T).tolist())-source;delta=np.linalg.norm(x-q,axis=1);bad=set(np.flatnonzero(delta>limit).tolist())
            if after-old:bad.update(f[np.asarray(sorted(after-old),int)].ravel().tolist())
            if welded[k]:bad.update(i for i in welded[k] if delta[i]>1e-7)
            tri=x[f];a,b,c=old_tri.transpose(1,0,2);u,w,z=tri.transpose(1,0,2)
            normal=np.cross(b-a,c-a);new_normal=np.cross(w-u,z-u)
            flips=(np.linalg.norm(normal,axis=1)>1e-12)&(np.sum(normal*new_normal,axis=1)<=0)
            bad.update(f[flips].ravel().tolist());self_extra=_self_delta(q.astype(float)[f],x.astype(float)[f],f)
            if self_extra:bad.update(f[np.asarray(sorted(self_extra),int).ravel()].ravel().tolist())
            for j in domains:
                if j==k:continue
                extra=new_pairs(old_tri,out[j][domains[j]['F']],tri,out[j][domains[j]['F']])
                if extra:bad.update(f[np.asarray(sorted(extra),int)[:,0]].ravel().tolist())
            return after,delta,bad
        for _ in range(4):
            after,delta,bad=defects(x)
            if not bad:break
            mask=np.isin(iv,iv[np.asarray(sorted(bad),int)])
            ring=np.unique(f[mask[f].any(1)])
            if len(ring):mask|=np.isin(iv,iv[ring])
            if np.array_equal(x[mask],q[mask]):break
            x[mask]=q[mask]
        after,delta,bad=defects(x)
        if bad or len(after)>=len(old):continue
        out[k]=x;report[str(k)]={'initial':len(old),'selected':len(after),'max_mm':float(delta.max()*1000)}
        if progress:progress(f'Certified original hidden return: {len(old)} -> {len(after)} new body faces')
    return out,report
