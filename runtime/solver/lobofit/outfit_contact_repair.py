"""Conservative contact restoration of an already-authored outfit.

An observed partial crossing is evidence for a local correction, not permission
to reconstruct intentionally concealed cloth or invent absent topology. Welded
chart fans move together; physical joins and unevaluated morph vertices stay
coherent. The original normals, UVs, topology and body geometry remain untouched.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface, crossed_faces
from .seams import cross_domain_edges
from itertools import combinations
from .local_check import check
from .batch_seams import _no_new_layer_contacts

MAX_DISPLACEMENT=.003
NEIGHBOURHOOD=.018
CLEARANCE=.00025


def _seams(domains):
    return cross_domain_edges({k:dict(d,W=d['WS']) for k,d in domains.items()})


def _locked(domains,immovable=(),seams=None):
    locked={k:set(d.get('fixed_rows',())) for k,d in domains.items()}
    for a,i,b,j in (_seams(domains) if seams is None else seams):
        if a[0] in immovable or b[0] in immovable or i in locked[a] or j in locked[b]:
            locked[a].add(i);locked[b].add(j)
    return locked


def _measure(v,q,f,body,locked):
    moved=np.linalg.norm(q-v,axis=1)>1e-7
    if not moved.any() or np.any(moved[list(locked)]):return None
    if np.max(np.linalg.norm(q-v,axis=1))>MAX_DISPLACEMENT+1e-7:return None
    _,first,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    if not np.array_equal(q,q[first[inv.reshape(-1)]]):return None
    old=v[f];new=q[f]
    changed=moved[f].any(1);a=old[changed];b=new[changed]
    edges=np.linalg.norm(a-np.roll(a,1,axis=1),axis=2)
    err=np.abs(np.linalg.norm(b-np.roll(b,1,axis=1),axis=2)-edges)
    if np.any(err>np.maximum(.00015,.15*edges)):return None
    # Preserve normal/tangent streams; qualify small local face rotations.
    na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);nb=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
    la=np.linalg.norm(na,axis=1);lb=np.linalg.norm(nb,axis=1);active=la>1e-12
    if np.any(np.sum(na[active]*nb[active],axis=1)<np.cos(np.deg2rad(15))*la[active]*lb[active]):return None
    if not check(v,q,f,body):return None
    before=crossed_faces(old,body);after=crossed_faces(new,body)
    if len(after)>=len(before) or len(np.setdiff1d(after,before)):return None
    return dict(crossing_faces_removed=int(len(before)-len(after)),
                changed_vertices=int(moved.sum()),
                maximum_adjustment_mm=float(np.max(np.linalg.norm(q-v,axis=1))*1000))


def _propose_one(data,body,locked):
    v=np.asarray(data['V'],dtype=np.float32);f=np.asarray(data['F'],dtype=np.int64)
    if not len(f):return None
    hit=crossed_faces(v[f],body)
    if not len(hit):return None
    if len(hit)>max(4,min(128,len(f)//20)):return None
    unique,first,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    inv=inv.reshape(-1);F=inv[f]
    _,normal,sd,dist,_=closest_surface(unique,body)
    hf=F[hit]
    exterior=(sd[hf]>.00005).any(1);inward=(sd[hf]<-.00005).any(1)
    local=(dist[hf]<.006).all(1)
    seeds=np.unique(hf[exterior&inward&local])
    seeds=seeds[(sd[seeds]<-.00005)&(sd[seeds]>-MAX_DISPLACEMENT+CLEARANCE)]
    if not len(seeds):return None
    protected=np.unique(inv[np.asarray(sorted(locked),dtype=int)])
    seeds=np.setdiff1d(seeds,protected)
    if not len(seeds):return None
    edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    if not len(edges):return None
    length=np.linalg.norm(unique[edges[:,0]]-unique[edges[:,1]],axis=1)
    graph=coo_matrix((np.r_[length,length],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(unique),len(unique))).tocsr()
    # Smooth connected skinward field, with no influence across separate shells.
    for radius in (NEIGHBOURHOOD,.025,.032):
        distance=dijkstra(graph,directed=False,indices=seeds,limit=radius)
        active=(distance.min(0)<radius)&~np.isin(np.arange(len(unique)),protected)
        if int(active.sum())>max(8,min(768,len(unique)//5)):continue
        t=np.clip(1-distance[:,active]/radius,0,1);t=t*t*(3-2*t)
        local_normal=t.T@normal[seeds]
        local_normal/=np.maximum(np.linalg.norm(local_normal,axis=1,keepdims=True),1e-12)
        for margin in (CLEARANCE,.0006,.0012,.0018):
            strength=(margin-sd[seeds])[:,None]*t
            amp=strength.max(axis=0)
            delta=np.zeros_like(unique);delta[active]=np.minimum(amp,MAX_DISPLACEMENT)[:,None]*local_normal
            q=(unique+delta).astype('f4')[inv]
            report=_measure(v,q,f,body,locked)
            if report:return q,report
    return None


def _seam_safe(domains,proposals,seams):
    for a,i,b,j in seams:
        if a not in proposals and b not in proposals:continue
        va=domains[a]['V'][i];vb=domains[b]['V'][j]
        da=proposals[a][i]-va if a in proposals else 0
        db=proposals[b][j]-vb if b in proposals else 0
        if np.linalg.norm(da-db)>1e-7:return False
    return True


def _same_surface(a,b):
    # Exact coincident visibility variants and unchanged relative surfaces.
    def canonical(d,q):
        tri=d['V'][d['F']]
        order=np.lexsort((tri[:,:,2],tri[:,:,1],tri[:,:,0]),axis=1)
        tri=np.take_along_axis(tri,order[:,:,None],axis=1).reshape(-1,9)
        out=np.take_along_axis(q[d['F']],order[:,:,None],axis=1).reshape(-1,9)
        sort=np.lexsort(tri.T[::-1]);return tri[sort],out[sort]
    k,q=a;l,p=b
    x,y=canonical(k,q);xx,yy=canonical(l,p)
    return np.array_equal(x,xx) and np.array_equal(y,yy)


def _layer_safe(domains,positions):
    baseline={k:d['V'] for k,d in domains.items()}
    for a,b in combinations(domains,2):
        if a not in positions and b not in positions:continue
        qa=positions.get(a,baseline[a]);qb=positions.get(b,baseline[b])
        if len(domains[a]['F'])==len(domains[b]['F']) and _same_surface((domains[a],qa),(domains[b],qb)):continue
        subset={k:domains[k] for k in (a,b)}
        if not _no_new_layer_contacts(subset,baseline,{k:positions[k] for k in (a,b) if k in positions}):return False
    return True


def qualify(domains,proposals,body,locked=None,seams=None):
    if not proposals:return {}
    seams=_seams(domains) if seams is None else seams
    locked=_locked(domains,seams=seams) if locked is None else locked
    if not _seam_safe(domains,proposals,seams):return {}
    report={}
    for k,q in proposals.items():
        evidence=_measure(domains[k]['V'],q,domains[k]['F'],body,locked[k])
        if evidence is None:return {}
        report[str(k)]=evidence
    if not _layer_safe(domains,proposals):return {}
    return report


def propose(domains,body,read_only=(),non_position_models=()):
    immovable=set(read_only)|set(non_position_models)
    seams=_seams(domains);lock=_locked(domains,immovable,seams);out={}
    for k,d in domains.items():
        if k[0] in immovable:continue
        candidate=_propose_one(d,body,lock[k])
        if candidate is not None:out[k]=candidate[0]
    if not out:return {}
    accepted={}
    for group in components(domains,out,seams=seams):
        trial={**accepted,**group}
        if qualify(domains,trial,body,lock,seams):accepted=trial
    return accepted


def components(domains,proposals,seams=None):
    """Atomic physical-seam and native split-chart repair components."""
    seams=_seams(domains) if seams is None else seams
    groups={k:{k} for k in proposals}
    for a,b in [*((a,b) for a,_,b,_ in seams),*((a,b) for a,b in combinations(proposals,2)
                if a[0]==b[0] and str(a[1]).rsplit('.',1)[0]==str(b[1]).rsplit('.',1)[0])]:
        if a not in groups or b not in groups:continue
        merged=groups[a]|groups[b]
        for k in merged:groups[k]=merged
    result=[];visited=set()
    for k in sorted(proposals):
        if k in visited:continue
        group=groups[k];visited.update(group)
        result.append({j:proposals[j] for j in group})
    return result
