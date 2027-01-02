"""Body-only native motion probe qualification.

Source and target native body geometry must be able to perform a probe
before cloth is expected to follow it. Different anatomical proportions can
make the same bone rotation physically impossible on the target. Reject
only demonstrable new bare-body overlaps, never a garment-specific result.
"""
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from numba import get_num_threads,set_num_threads
import numpy as np
from surface_distance import crossings
from .rig import landmarks,reduce_weights
from .reference.bone_projection import KeyBonesNames
from .motion_skin import posed_native
from .shared_motion_donor import _combine


def _area(t):
    return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2


def _prepare(parts,names,rig):
    combined=_combine(parts)
    if combined is None:return None
    V,F,W=combined
    evidence=reduce_weights(W,names,landmarks(rig).parents)
    role=evidence[F].mean(1).argmax(1)
    groups={KeyBonesNames[i]:F[role==i]for i in np.unique(role)}
    rest={k:V[f]for k,f in groups.items()}
    pairs=list(combinations(sorted(groups),2))
    before={};total={k:float(_area(t).sum())for k,t in rest.items()}
    box={k:(t.min((0,1)),t.max((0,1)))for k,t in rest.items()}
    for a,b in pairs:
        lo,hi=box[a];jl,jh=box[b]
        before[a,b]=set() if np.any(hi<jl)or np.any(jh<lo) else set(map(tuple,crossings(rest[a],rest[b],stable_order=False)))
    return V,W,groups,rest,pairs,before,total


def _severity(data,probe):
    V,W,G,rest,pairs,before,total=data
    Q=posed_native(V,W,probe);posed={k:Q[f]for k,f in G.items()}
    changed={k for k,q in posed.items()if not np.array_equal(q,rest[k])}
    result={};box={k:(t.min((0,1)),t.max((0,1)))for k,t in posed.items()}
    for a,b in pairs:
        if a not in changed and b not in changed:continue
        x,y=posed[a],posed[b]
        lo,hi=box[a];jl,jh=box[b]
        if np.any(hi<jl)or np.any(jh<lo):continue
        hit=set(map(tuple,crossings(x,y,stable_order=False)))-before[a,b]
        if not hit:continue
        i,j=np.asarray(sorted(hit),int).T
        area=float(_area(x[np.unique(i)]).sum()+_area(y[np.unique(j)]).sum())
        result[a,b]=(area/max(total[a]+total[b],1e-10),area,len(hit))
    return result


def select(poses,source_skin,target_skin,source_rig,target_rig,source_names,target_names,progress=None,*,pose_workers=None,same_body_repair=False):
    """Return only independently body-valid probe pairs and a reason report.

    On incomplete/unclassifiable native anatomy, retain the original probes;
    absence of evidence is not permission to skip a motion check.
    """
    if not source_skin or not target_skin:return poses,{'status':'missing_native_body','valid':len(poses),'excluded':[]}
    try:
        A=_prepare(source_skin.values(),source_names,source_rig)
        # Quick correction uses the very same native body on both sides.
        # The same-body gate deliberately compares target contact to zero,
        # not the original body contact. Keep the same evidence/thresholds
        # but do not construct or evaluate redundant source pose severity.
        B=A if (same_body_repair and source_skin is target_skin and
                source_names==target_names and source_rig is target_rig) else _prepare(target_skin.values(),target_names,target_rig)
    except (ValueError,KeyError,np.linalg.LinAlgError) as ex:
        return poses,{'status':'unavailable','valid':len(poses),'excluded':[],'reason':str(ex)}
    if A is None or B is None:return poses,{'status':'missing_native_body','valid':len(poses),'excluded':[]}
    out=[];excluded=[]
    if not poses:return poses,{'status':'no_independent_body_valid_pose','valid':0,'excluded':[]}
    # Native probes are independent, and the transaction's other fit workers
    # wait on the shared geometry/finalization lock. Use at most four CPU
    # workers, one Numba thread each, while retaining ordered results.
    import os
    automatic=4 if get_num_threads()>1 and (os.cpu_count() or 1)>=8 else 1
    if pose_workers is None:
        try: automatic=max(1,min(automatic,int(os.environ.get('RAVAFIT_POSE_WORKERS',automatic))))
        except ValueError: pass
        workers=min(automatic,len(poses))
    else:workers=min(max(1,pose_workers),len(poses),get_num_threads())
    def inspect(row):
        i,(a,b)=row
        if workers>1:set_num_threads(1)
        old={} if same_body_repair else _severity(A,a)
        new=_severity(B,b);bad=[]
        for pair,(ratio,area,n) in new.items():
            prior=0. if same_body_repair else old.get(pair,(0,0,0))[0]
            # Physical affected native surface, normalized by each actual
            # anatomy patch. A moderate ordinary elbow seam is not an
            # excuse to discard a pose; a major target-only body overlap is.
            if ratio>max(.035,prior*2+.015)and area>.0004:
                bad.append(dict(regions=list(pair),source_fraction=prior,target_fraction=ratio,area_m2=area,body_pairs=n))
        return dict(index=i,probe=a[0],body_overlaps=bad) if bad else None
    if workers>1:
        with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(inspect,enumerate(poses)))
    else:results=[inspect(row) for row in enumerate(poses)]
    for pose,bad in zip(poses,results):
        if bad:excluded.append(bad)
        else:out.append(pose)
    if not out:return poses,{'status':'no_independent_body_valid_pose','valid':len(poses),'excluded':[]}
    if excluded and progress:progress(f'Native body-only motion qualification: {len(out)}/{len(poses)} probes valid on both anatomical skins.')
    return out,dict(status='body_valid',valid=len(out),excluded=excluded)
