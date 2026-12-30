"""Source-certified layer order as a component of the authored shape driver."""
import numpy as np
from .joint_native_layers import propose_joint_native_layers
from .seams import cross_domain_edges
from .contact_delta import new_pairs
from .local_check import _self_delta
from surface_distance import crossed_faces,closest_surface,crossings
from itertools import combinations


def refine(domains,fitted,source_support,target_support,locked=(),progress=None,*,native_source=None,native_target=None):
    """No native body is assumed visible from a contact-only reference."""
    if not domains:return fitted,{"status":"empty"}
    keys=set(k[0]for k in domains)
    src={k:source_support for k in keys} if native_source is None else native_source
    dst={k:target_support for k in keys} if native_target is None else native_target
    baseline={k:np.asarray(d["V"],dtype=np.float32)for k,d in fitted.items()}
    pairs=cross_domain_edges(domains);locks={k:set()for k in domains}
    for a,i,b,j in pairs:locks[a].add(i);locks[b].add(j)
    body_cache={};pair_cache={}
    def bad_vertices(proposal):
        bad={k:set()for k in proposal}
        for k,v in proposal.items():
            d=domains[k];f=d["F"];old=baseline[k];src_v=d["V"]
            if k[0] in src and k[0] in dst:
                S,T=src[k[0]],dst[k[0]]
                if k not in body_cache:
                    authored=set(crossed_faces(src_v[f],S).tolist())
                    previous=set(crossed_faces(old[f],T).tolist())-authored
                    body_cache[k]=(authored,previous)
                authored,previous=body_cache[k]
                current=set(crossed_faces(v[f],T).tolist())-authored
                new=current-previous
                if new:bad[k].update(f[np.asarray(sorted(new),int)].ravel().tolist())
                ids=np.flatnonzero(np.linalg.norm(v-old,axis=1)>1e-7)
                if len(ids):
                    sd=closest_surface(src_v[ids],S)[2]
                    before=closest_surface(old[ids],T)[2]
                    after=closest_surface(v[ids],T)[2]
                    violating=(sd>=-1e-5)&(after<np.minimum(before,-1e-5)-1e-6)
                    bad[k].update(ids[violating].tolist())
            a,b,c=old[f].transpose(1,0,2);x,y,z=v[f].transpose(1,0,2)
            normals=np.cross(b-a,c-a);new_normals=np.cross(y-x,z-x)
            valid=np.linalg.norm(normals,axis=1)>1e-12
            winding=valid&(np.sum(normals*new_normals,axis=1)<=0)
            bad[k].update(f[winding].ravel().tolist())
            self_extra=_self_delta(old.astype(float)[f],v.astype(float)[f],f)
            if self_extra:bad[k].update(f[np.asarray(sorted(self_extra),int).ravel()].ravel().tolist())
        for a,b in combinations(domains,2):
            if a not in proposal and b not in proposal:continue
            fa,fb=domains[a]["F"],domains[b]["F"]
            olda,oldb=baseline[a][fa],baseline[b][fb]
            newa,newb=proposal.get(a,baseline[a])[fa],proposal.get(b,baseline[b])[fb]
            extra=new_pairs(olda,oldb,newa,newb)
            if not extra:continue
            if (a,b)not in pair_cache:
                pair_cache[a,b]=set(map(tuple,crossings(domains[a]["V"][fa],domains[b]["V"][fb]).tolist()))
            new=extra-pair_cache[a,b]
            if new:
                ia,ib=np.asarray(sorted(new),int).T
                if a in bad:bad[a].update(fa[ia].ravel().tolist())
                if b in bad:bad[b].update(fb[ib].ravel().tolist())
        for a,i,b,j in pairs:
            if np.linalg.norm(proposal.get(a,baseline[a])[i]-proposal.get(b,baseline[b])[j])>max(1e-7,np.linalg.norm(baseline[a][i]-baseline[b][j])):
                if a in bad:bad[a].add(i)
                if b in bad:bad[b].add(j)
        return bad

    def accept(proposal):
        return not any(bad_vertices(proposal).values())

    def sanitize(proposal):
        # One global invalid contact must not discard an otherwise safe
        # local correction. Roll back the affected source-welded vertex
        # fans, including immediate edge neighbours to avoid a discontinuity.
        # No target positions outside the original proposal are invented.
        result={k:v.copy()for k,v in proposal.items()}
        for step in range(4):
            bad=bad_vertices(result)
            if not any(bad.values()):return result
            for k,ids in bad.items():
                if not ids:continue
                d=domains[k];f=d["F"];v=baseline[k]
                _,group=np.unique(np.c_[d["V"].astype("f4"),v.astype("f4"),d["W"].astype("f4")],axis=0,return_inverse=True);group=group.reshape(-1)
                mask=np.isin(group,group[np.asarray(sorted(ids),int)])
                ring=np.unique(f[mask[f].any(1)])
                if len(ring):mask|=np.isin(group,group[ring])
                result[k][mask]=v[mask]
            result={k:q for k,q in result.items()if not np.array_equal(q,baseline[k])}
            if not result:return {}
        # No partial proposal that fails the exact final guard is returned.
        return result if accept(result)else {}
    proposal,report=propose_joint_native_layers(domains,fitted,src,dst,locked=locked,
        locks={k:sorted(v)for k,v in locks.items()},accept=accept,sanitize=sanitize,iterations=2,progress=progress,
        occlusion_skin=np.vstack(list(dst.values())) if native_target else np.empty((0,3,3)))
    return {k:dict(d,V=proposal.get(k,d["V"]))for k,d in fitted.items()},report
