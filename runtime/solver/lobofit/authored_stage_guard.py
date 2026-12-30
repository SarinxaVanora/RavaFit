"""Quality gate for optional finishing within one fresh geometry solve.
A finishing stage cannot destroy body clearance already achieved by the
source-local objective. No additional solve, retained prior outfit, or
race/body/item-specific selector is used.
"""
from itertools import combinations
import numpy as np
from surface_distance import crossings
from .native_clearance_gate import witnesses
from .seams import cross_domain_edges


def _self_pairs(v,f):
    p=crossings(v[f],v[f]);p=p[p[:,0]<p[:,1]]
    same=(f[p[:,0],:,None]==f[p[:,1],None,:]).any(axis=(1,2))
    return set(map(tuple,p[~same].tolist()))


def choose(domains,earlier,finished,S,T,progress=None):
    report={'status':'retained_finished'}
    keys=list(domains)
    after={k:witnesses(domains[k],finished[k],S,T) for k in keys}
    if not any(x['new_crossing_faces'] or x['new_inward_vertices'] for x in after.values()):return finished,report
    before={k:witnesses(domains[k],earlier[k],S,T) for k in keys}
    if any(x['new_crossing_faces'] or x['new_inward_vertices'] for x in before.values()):return finished,report
    # Reject finishing regression only when the previous stage is a close
    # shape-preserving candidate with intact authored cross-domain joins.
    maxmove=max(float(np.linalg.norm(earlier[k]-finished[k],axis=1).max(initial=0))for k in keys)
    limit=max(.002,float(np.ptp(T[:,:,1]))*.003)
    if maxmove>limit+1e-6:return finished,report
    for a,i,b,j in cross_domain_edges(domains):
        prev=np.linalg.norm(earlier[a][i]-earlier[b][j]);now=np.linalg.norm(finished[a][i]-finished[b][j])
        if prev>max(1e-7,now+1e-7):return finished,report
    self_before=self_after=0
    for k in keys:
        d=domains[k];f=d['F'];base=_self_pairs(d['V'],f);old=_self_pairs(earlier[k],f)-base;new=_self_pairs(finished[k],f)-base
        if len(old)>len(new):return finished,report
        self_before+=len(old);self_after+=len(new)
    layers_before=layers_after=0
    for a,b in combinations(keys,2):
        u,v=domains[a],domains[b];f,g=u['F'],v['F'];authored=set(map(tuple,crossings(u['V'][f],v['V'][g]).tolist()))
        layers_before+=len(set(map(tuple,crossings(earlier[a][f],earlier[b][g]).tolist()))-authored)
        layers_after+=len(set(map(tuple,crossings(finished[a][f],finished[b][g]).tolist()))-authored)
    if layers_before>layers_after:return finished,report
    report={'status':'rejected_finishing_regression','previous_body_crossings':sum(x['new_crossing_faces']for x in before.values()),'finished_body_crossings':sum(x['new_crossing_faces']for x in after.values()),'previous_layers':layers_before,'finished_layers':layers_after,'previous_self':self_before,'finished_self':self_after,'max_shape_difference_mm':maxmove*1000}
    if progress:progress(f"Retained certified source-local shape: finishing introduced {report['finished_body_crossings']} skin and {layers_after-layers_before} layer contacts.")
    return {k:v.copy()for k,v in earlier.items()},report
