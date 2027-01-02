"""Source-visible native motion qualification for a shared weight field.

The body and layers must move correctly on the target's actual skeleton.
Triangle identities diagnose contact, but the source-visible physical
occlusion determines whether an optional anatomical weight change is a
visible regression. Keep native seam and weight-storage invariants strict.
"""
from itertools import combinations
from hashlib import blake2b
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from numba import get_num_threads,set_num_threads
import numpy as np
from scipy.spatial.transform import Rotation
from surface_distance import crossings,crossed_faces
from .motion_skin import posed_native
from .joint_native_layers import raster
from .rig import landmarks,semantic_from_rig
from .seams import cross_domain_edges
from .shared_motion_donor import _combine,attenuate_shared_regions


def domain_bounds(geometry):
    return {k:(t.min((0,1)),t.max((0,1))) if len(t) else None for k,t in geometry.items()}


def possible_crossing(bounds,a,b):
    if bounds[a] is None or bounds[b] is None:return False
    lo,hi=bounds[a];jl,jh=bounds[b]
    return not (np.any(hi<jl) or np.any(jh<lo))


def crossed_domains(geometry, skin, keys):
    """Exactly batch independent face witnesses sharing one posed skin.

    Face queries are independent. Concatenating their input triangles changes
    neither contact identity nor triangle ordering within any source domain,
    while avoiding repeated dispatch/index lookup for identical whole anatomy.
    """
    groups={};result={}
    for k in keys:
        if k[0] not in skin:continue
        tri=skin[k[0]];groups.setdefault(id(tri),(tri,[]))[1].append(k)
    for tri,owners in groups.values():
        ends=np.r_[0,np.cumsum([len(geometry[k])for k in owners])]
        hits=np.asarray(crossed_faces(np.vstack([geometry[k]for k in owners]),tri),dtype=np.int64)
        for i,k in enumerate(owners):
            lo,hi=ends[i],ends[i+1];result[k]=set((hits[(hits>=lo)&(hits<hi)]-lo).tolist())
    return result


def _usable_patch(tri):
    # The complete crossing query refuses wholly degenerate first surfaces.
    # A small selected patch can be wholly degenerate even when its original
    # complete domain was valid; in that case retain the original full query.
    return np.any(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))


def refresh_body_crossings(geometry,before,skin,keys,baseline):
    # Exact crossing IDs: unchanged posed triangles retain their witnesses.
    queries={};maps={};result={}
    for k in keys:
        if k[0] not in skin:continue
        prior=baseline.get(k)
        if prior is not None:
            changed=np.flatnonzero(np.any(geometry[k]!=before[k],axis=(1,2)))
            if not len(changed):
                result[k]=prior
                continue
            if len(changed)*2<len(geometry[k]) and _usable_patch(geometry[k][changed]):
                queries[k]=geometry[k][changed];maps[k]=changed
                result[k]=prior.difference(changed.tolist())
                continue
        queries[k]=geometry[k]
    for k,hits in crossed_domains(queries,skin,queries).items():
        if k in maps:
            result[k].update(int(maps[k][i]) for i in hits)
        else:result[k]=hits
    return result


def refresh_layer_crossings(a,b,old_a,old_b,prior):
    # Retain exact old pairs between unchanged triangles; query both moved classes.
    ca=np.any(a!=old_a,axis=(1,2));cb=np.any(b!=old_b,axis=(1,2))
    ia=np.flatnonzero(ca);ib=np.flatnonzero(cb)
    if not len(ia) and not len(ib):return prior
    # A large change or a wholly degenerate query patch is better handled
    # by the full existing predicate, preserving its validity semantics.
    if (len(ia)+len(ib))*2>=len(a)+len(b) or (len(ia) and not _usable_patch(a[ia])) or (len(ib) and not _usable_patch(b[ib])):
        return set(map(tuple,crossings(a,b,stable_order=False).tolist()))
    result={(i,j)for i,j in prior if not ca[i] and not cb[j]}
    if len(ia):result.update((int(ia[i]),int(j))for i,j in crossings(a[ia],b,stable_order=False))
    # Transverse intersection is symmetric (_cuts in either direction).
    # Query the changed second-surface triangles against full A, avoiding
    # a new BVH for an arbitrarily sliced target. Discard moved/moved pairs
    # already covered by the first query. Output remains original face IDs.
    if len(ib):result.update((int(i),int(ib[j]))for j,i in crossings(b[ib],a,stable_order=False) if not ca[i])
    return result


def _projection(t,angle,size,frame=None):
    # Keep the original matmul and all floating-point arithmetic. Reduce the
    # horizontal/vertical coordinates separately: a strided two-channel
    # axis reduction visits every vertex twice, and the old ptp repeated
    # both extrema a second time. The independent min/max values are the
    # same, but do not require building a temporary interleaved scene.
    if frame is None:
        th=np.deg2rad(angle);right=np.array([np.cos(th),0,np.sin(th)]);d=np.array([-np.sin(th),0,np.cos(th)])
        x=t@right;y=np.asarray(t[:,:,1],dtype=x.dtype)
        xmin,xmax=x.min(),x.max();ymin,ymax=y.min(),y.max()
        center=(np.array([xmin,ymin])+np.array([xmax,ymax]))/2
        scale=min(size*.93/max(xmax-xmin,1e-9),size*.93/max(ymax-ymin,1e-9))
        frame=(right,d,center,scale)
    else:
        right,d,center,scale=frame;x=t@right;y=np.asarray(t[:,:,1],dtype=x.dtype)
    # Same subtract, multiply and viewport translation as before, now
    # writing the final projection once instead of stacking and rebuilding.
    xy=np.empty(x.shape+(2,),dtype=x.dtype)
    xy[:,:,0]=(x-center[0])*scale+size/2
    xy[:,:,1]=size/2-(y-center[1])*scale
    return xy,d,frame


def _view(t,angle,size):
    xy,d,_=_projection(t,angle,size)
    return raster(xy,t@d,size,size),xy,d


def _source_visible(face,py,px,txy,sxy,src_ids,size):
    if not len(face):return np.empty(0,bool)
    tri=txy[face];x=px+.5;y=py+.5
    x0,x1,x2=tri[:,:,0].T;y0,y1,y2=tri[:,:,1].T
    den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);ok=np.abs(den)>1e-10
    u=np.divide((y1-y2)*(x-x2)+(x2-x1)*(y-y2),den,out=np.zeros_like(den),where=ok)
    v=np.divide((y2-y0)*(x-x2)+(x0-x2)*(y-y2),den,out=np.zeros_like(den),where=ok)
    ba=np.c_[u,v,1-u-v]
    pos=np.einsum('ni,nij->nj',ba,sxy[face]);ix=np.clip(np.floor(pos[:,0]).astype(int),0,size-1);iy=np.clip(np.floor(pos[:,1]).astype(int),0,size-1)
    return ok&(src_ids[iy,ix]==face)


def _pixel_barycentric(face,py,px,xy):
    tri=xy[face];x=px+.5;y=py+.5
    x0,x1,x2=tri[:,:,0].T;y0,y1,y2=tri[:,:,1].T
    den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);ok=np.abs(den)>1e-10
    u=np.divide((y1-y2)*(x-x2)+(x2-x1)*(y-y2),den,out=np.zeros_like(den),where=ok)
    v=np.divide((y2-y0)*(x-x2)+(x0-x2)*(y-y2),den,out=np.zeros_like(den),where=ok)
    return np.c_[u,v,1-u-v]


def visible_depth_witnesses(face,other,py,px,xy,scene,direction):
    """Actual source-visible occluded and occluding surface samples.

    A depth witness is a local target tangent-plane halfspace, oriented
    toward the view. Keep the three deepest samples per actual face pair.
    It is a proposed motion-weight constraint, not a collision verdict.
    """
    if not len(face):return []
    ba=_pixel_barycentric(face,py,px,xy);bb=_pixel_barycentric(other,py,px,xy)
    a=scene[face];b=scene[other];pa=np.einsum('ni,nij->nj',ba,a);pb=np.einsum('ni,nij->nj',bb,b)
    n=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
    cosine=n@direction;n*=np.sign(cosine)[:,None]
    need=np.einsum('ij,ij->i',pb-pa,n)+.00008
    ids=np.flatnonzero((need>0)&(need<.015)&(np.abs(cosine)>.12));out=[]
    if not len(ids):return out
    # Sort/group without scanning the full pixel list per unique face pair.
    order=ids[np.lexsort((-need[ids],other[ids],face[ids]))];previous=None;count=0
    for i in order:
        pair=(int(face[i]),int(other[i]))
        if pair!=previous:previous=pair;count=0
        if count<3:out.append((pair[0],pair[1],ba[i].copy(),bb[i].copy(),n[i].copy(),float(need[i])))
        count+=1
    return out


def source_region_pixel_delta(before,after,region_ids):
    """Net motion visibility in the same physical source neighbourhood."""
    net={}
    for face,n in before.items():
        key=int(region_ids[face]);net[key]=net.get(key,0)-n
    for face,n in after.items():
        key=int(region_ids[face]);net[key]=net.get(key,0)+n
    return net


def neighbouring_pixel_redistribution(region,net,region_voxels,lookup):
    """A one-sample raster shift across a source-cell edge is not a new
    physical clipping region if the same nearby patch loses a sample.
    Remote or larger new contacts are still rejected in strict mode.
    """
    if net.get(region,0)!=1:return False
    p=region_voxels[region]
    for axis in range(3):
        for sign in (-1,1):
            other=p.copy();other[axis]+=sign;j=lookup.get(tuple(other))
            if j is not None and net.get(j,0)<0:return True
    return False


def representative_probes(poses,domains,fields,target_rig):
    """Choose source-independent, relevant native articulation extremes.
    Every body-valid compound is retained; for single articulations choose
    the strongest affected direction per anatomical region, even when its
    native weight field does not change, and its opposite
    when applicable. No outfit or race labels select probes.
    """
    parents=landmarks(target_rig).parents
    scores={};coverage={};joint_coverage={};canonical={};compounds=[]
    for i,(a,b) in enumerate(poses):
        if b[0]=='compound':
            compounds.append(i);continue
        _,pivot,cols,R,offset=b
        score=0.;motion=0.
        for k,d in domains.items():
            w=fields.get(k,d['WT']);prior=d['WT'][:,cols].sum(1);current=w[:,cols].sum(1)
            if not np.any(prior) and not np.any(current):continue
            distance=np.linalg.norm((d['Q']-pivot)@R.T+pivot-d['Q']+offset,axis=1)
            score=max(score,float((np.abs(current-prior)*distance).max(initial=0)))
            motion=max(motion,float((np.maximum(current,prior)*distance).max(initial=0)))
        try:role=semantic_from_rig(b[0],parents)
        except ValueError:role=b[0]
        # Audit an anatomical role even if the weight proposal does not
        # change its current influences. The parameterized native geometry
        # itself may move a garment differently from the source.
        if motion>=1e-5:
            old=coverage.get(role)
            if old is None or motion>old[0]:coverage[role]=(motion,i)
            # Do not let the waist/hip score stand in for the knee, nor
            # the elbow for the wrist/fingers. Each actual independently
            # articulated terminal or hinge gets a representative probe.
            base=b[0].rsplit('_',1)[0]
            # Stable native body-valid reference poses must remain present
            # regardless of which weight rows happened to be selected.
            # This avoids silently validating a different knee/shoulder
            # direction after a residual correction.
            if base in ('j_asi_a','j_asi_b','j_asi_d','j_ude_a','j_ude_b','j_sako') or b[0] in ('j_sebo_b','j_sebo_c'):
                canonical.setdefault(b[0],i)
            if base in ('j_asi_a','j_asi_b','j_asi_d','j_asi_e','j_ude_a','j_ude_b','j_te','j_naka_a','j_oya_a','j_sako','j_mune','iv_c_mune','iv_kyokin_phys','iv_shiri','ya_shiri_phys','iv_daitai_phys','ya_daitai_phys'):
                item=joint_coverage.get(b[0])
                if item is None or motion>item[0]:joint_coverage[b[0]]=(motion,i)
        if score<1e-5:continue
        # Opposite native motion directions cannot excuse each other.
        if np.linalg.norm(offset)>1e-9:axis=int(np.argmax(np.abs(offset)));direction=int(np.sign(offset[axis]));kind='translation'
        elif np.isclose(np.linalg.det(R),1):
            rot=Rotation.from_matrix(R).as_rotvec();axis=int(np.argmax(np.abs(rot)));direction=int(np.sign(rot[axis]));kind='rotation'
        else:axis=0;direction=int(np.sign(np.trace(R)/3-1));kind='scale'
        # Select the strongest positive and negative example for each
        # anatomical role, not every redundant axis/leaf weight control.
        key=(role,direction,kind)
        old=scores.get(key)
        if old is None or score>old[0]:scores[key]=(score,i)
    # Keep each affected anatomical region represented before spending
    # remaining CPU on opposite directions/soft-tissue modes.
    best={}
    for (role,direction,kind),item in scores.items():
        if role not in best or item[0]>best[role][0]:best[role]=item
    selected=set(compounds)|set(canonical.values())|{x[1]for x in best.values()}
    selected.update(item[1]for role,item in coverage.items()if role not in best)
    covered_joints={poses[i][1][0]for i in selected}
    selected.update(item[1]for name,item in joint_coverage.items()if name not in covered_joints)
    for score,i in sorted(scores.values(),reverse=True):
        if len(selected)>=28:break
        selected.add(i)
    return sorted(selected)


def guard(domains,proposed,poses,source_skin,target_skin,retained_source,retained_target,
          target_rig,capacity,*,progress=None,size=256,max_rounds=5,strict=False,witness_sink=None,shared_context=None,pose_workers=None,observation_sink=None,position_proposed=None,selected_probes=None,audit_only=False,joint_weight_sink=None,source_visibility_at_rest=False,allow_neutral_motion=False,contact_raster_margin=False):
    """Qualify source-visible body and layer motion on actual native meshes.

    The full native probe set still checks physical seams. Visible checks use
    independent native body-valid representative extremes; small local source-
    relative slivers are bounded and cannot accumulate into a larger visible
    regression. A source-space rollback attenuates adjacent layers together.
    """
    geometry_mode=position_proposed is not None
    if not proposed and not geometry_mode and not audit_only:return {},{'status':'no_changed_weights','poses':len(poses)}
    keys=sorted(domains);baseline={k:domains[k]['WT']for k in keys}
    geometry={k:np.asarray(q,dtype=np.float32).copy()for k,q in (position_proposed or {}).items()
              if not np.array_equal(q,domains[k]['Q'])}
    if audit_only:
        fields=dict(baseline)
    elif geometry_mode:
        # A bounded geometry proposal can carry one source-certified native
        # donor adjustment on the proposed geometry. Compare the combined
        # positions and weights, not two independently accepted outputs.
        fields={k:np.asarray(proposed.get(k,baseline[k])).copy()for k in set(geometry)|set(proposed)
                if k in geometry or not np.array_equal(proposed[k],baseline[k])}
    else:fields={k:np.asarray(w).copy()for k,w in proposed.items()if not np.array_equal(w,baseline[k])}
    if not fields:return {},{'status':'no_changed_positions' if geometry_mode else 'no_changed_weights','poses':len(poses)}
    def position(k):
        return geometry[k] if geometry_mode and k in fields and k in geometry else domains[k]['Q']
    def accepted_field():
        if geometry_mode:
            if joint_weight_sink is not None:joint_weight_sink({k:w for k,w in fields.items()if not np.array_equal(w,baseline[k])})
            return {k:geometry[k]for k in fields if k in geometry and not np.array_equal(geometry[k],domains[k]['Q'])}
        return fields
    all_s=_combine(retained_source.values());all_t=_combine(retained_target.values())
    if all_s is None or all_t is None:return {},{'status':'missing_actual_native_skin'}
    off={};N=0
    for k in keys:off[k]=N;N+=len(domains[k]['F'])
    offsets=np.array([off[k]for k in keys]+[N])
    # Physical source anatomical neighbourhoods, independent of per-face
    # identity and garment partitions. A smaller clipping patch moving onto
    # adjacent triangles is not a new visible regression.
    source_centres=np.vstack([domains[k]['V'][domains[k]['F']].mean(1)for k in keys])
    region_voxels,region_ids=np.unique(np.round(source_centres/.027).astype(np.int64),axis=0,return_inverse=True)
    region_ids=region_ids.reshape(-1);region_lookup={tuple(x):i for i,x in enumerate(region_voxels)}
    # A second native weight pass uses the same rest geometry/real source
    # and valid pose basis. Share only exact immutable authority; candidate
    # baseline visibility is always recomputed for every new weight field.
    context=shared_context if shared_context is not None else {}
    exact_rest_repair=(source_visibility_at_rest and source_skin is target_skin and
                       retained_source is retained_target)
    source_identity=(tuple((k,id(domains[k]['V']),id(domains[k]['F']),id(domains[k]['WS']),tuple(domains[k]['joint_names'])) for k in keys),
                     tuple(id(p)for p in poses),tuple(id(part)for part in retained_source.values()),size,source_visibility_at_rest)
    identity=(source_identity,tuple((k,id(domains[k]['Q']))for k in keys),
              tuple((m,id(source_skin[m]),id(target_skin[m]))for m in source_skin if m in target_skin),
              tuple(id(part)for part in retained_target.values()),contact_raster_margin)
    if context.get('source_identity')!=source_identity:
        context.clear();context['source_identity']=source_identity
    if context.get('identity')!=identity:
        for cache_name in ('target_frames','authority_cache'):context.pop(cache_name,None)
        context['identity']=identity
    if 'source_seams' in context:
        source_seams=context['source_seams']
    else:
        source_seams=cross_domain_edges({k:dict(d,W=d['WS'],joint_names=d['joint_names'])for k,d in domains.items()})
        context['source_seams']=source_seams
    # A microscopic rest contact can grow into visible clipping in motion.
    # Excluding every face that touched at rest hides precisely that fault.
    # The actual posed source face/pair and source visibility are authority;
    # the independent rest geometry gate still certifies the rest fit.
    body_domains={k for k in keys if k[0] in source_skin and k[0] in target_skin}
    selected=representative_probes(poses,domains,fields,target_rig) if selected_probes is None else sorted(set(selected_probes))
    if not selected:return {},{'status':'no_supported_visible_motion_probe','poses':len(poses)}
    angles=range(0,360,60);collect_witness=witness_sink is not None or observation_sink is not None or contact_raster_margin
    # Cache only immutable source visibility IDs (int32), projection
    # parameters and baseline witness summaries. No posed triangle arrays
    # are retained across passes; the bounded source ID cache is ~44 MiB
    # for 28 probes at 256 pixels and six directions.
    source_frames=context.setdefault('source_frames',{});source_frame_bytes=context.get('source_frame_bytes',0);baseline_cache={};authority_cache=context.setdefault('authority_cache',{});frame_lock=Lock()
    rest_frames=None;repair_baselines={};combined_skin_owner=None
    if exact_rest_repair:
        # The reference is the full, unchanged REST scene for every pose.
        # Project and rasterize its six views once, retaining their exact
        # barycentric lookup coordinates instead of 44 copies of the same
        # pixels. The arrays are read-only throughout this repair.
        rest_frames=context.get('repair_rest_frames')
        if rest_frames is None:
            sv,sf,_=all_s
            rest_scene=np.vstack([*(domains[k]['V'][domains[k]['F']]for k in keys),sv[sf]])
            rest_frames={}
            for ang in angles:
                xy,d,_=_projection(rest_scene,float(ang),size)
                ids=raster(xy,rest_scene@d,size,size).astype(np.int32)
                rest_frames[ang]=(ids,xy,d)
            if sum(sum(a.nbytes for a in view) for view in rest_frames.values())<=64*1024**2:
                context['repair_rest_frames']=rest_frames
        # All retry stages still compare against the same original worn
        # model. Candidate results must never overwrite the baseline. A
        # fixed-camera repair uses the *baseline's own* projection, so its
        # before image is identical to the ordinary camera before image.
        if context.get('repair_baseline_identity')!=identity[:-1]:
            context['repair_baseline_identity']=identity[:-1]
            context['repair_baselines']={}
            context['repair_baseline_estimates']={}
        repair_baselines=context.setdefault('repair_baselines',{})
        repair_baseline_estimates=context.setdefault('repair_baseline_estimates',{})
        # The per-slot target anatomy is normally the same combined skin
        # already assembled for the picture. Prove exact array equality
        # once, then avoid posing this identical anatomy twice per probe.
        for m in source_skin:
            ta=target_skin.get(m)
            if ta is not None and all(np.array_equal(a,b) for a,b in zip(ta,all_t)):
                combined_skin_owner=m
                break
    # The preceding accepted motion stage already measured this exact
    # target field. Reuse its immutable result only when all posed vertex
    # bytes and the whole-scene authority match, with the same witness mode.
    # Keep only one compact result per selected pose (no triangle arrays).
    target_frames=context.setdefault('target_frames',{})
    # Native probes are independent, and the transaction's other fit workers
    # wait on the shared geometry/finalization lock. Use at most four CPU
    # workers, one Numba thread each, while retaining ordered results.
    import os
    automatic=4 if get_num_threads()>1 and (os.cpu_count() or 1)>=8 else 1
    if pose_workers is None:
        try: automatic=max(1,min(automatic,int(os.environ.get('RAVAFIT_POSE_WORKERS',automatic))))
        except ValueError: pass
        workers=min(automatic,len(selected))
    else:workers=min(max(1,pose_workers),len(selected),get_num_threads())
    # A source-region rollback changes only some native domains. Exact
    # witness identities for unaffected pose/domain pairs remain immutable.
    body_before_cache={};layer_before_cache={};body_after_cache={};layer_after_cache={};after_visibility_cache={};versions={k:0 for k in fields}
    def add_count(counter,faces):
        if len(faces):
            u,c=np.unique(faces,return_counts=True)
            for f,n in zip(u,c):counter[int(f)]=counter.get(int(f),0)+int(n)
    def visible(scene,body_ids,layer_faces,pairsets,frames,collect=False,fixed_camera=None):
        result={'body':{},'layer':{},'layer_partners':{},'garment':0,'depth_witnesses':[]}
        for angle,(sid,sxy,_) in frames.items():
            if fixed_camera is None:tid,txy,d=_view(scene,float(angle),size)
            else:
                txy,d,_=_projection(scene,float(angle),size,frame=fixed_camera[angle])
                tid=raster(txy,scene@d,size,size)
            result['garment']+=int(np.count_nonzero((tid>=0)&(tid<N)))
            if len(body_ids):
                cur=raster(txy[body_ids],scene[body_ids]@d,size,size)
                py,px=np.where((cur>=0)&(tid>=N));face=body_ids[cur[py,px]]
                seen=_source_visible(face,py,px,txy,sxy,sid,size);add_count(result['body'],face[seen])
                if collect:result['depth_witnesses'].extend(visible_depth_witnesses(face[seen],tid[py[seen],px[seen]],py[seen],px[seen],txy,scene,d))
            for k,fs in layer_faces.items():
                ids=np.asarray(sorted(fs),int)
                if not len(ids):continue
                cur=raster(txy[ids],scene[ids]@d,size,size)
                py,px=np.where((cur>=0)&(tid>=0)&(tid<N));face=ids[cur[py,px]];other=tid[py,px]
                take=np.isin(face*N+other,np.fromiter(pairsets[k],dtype=np.int64))
                face=face[take];other=other[take];py=py[take];px=px[take]
                seen=_source_visible(face,py,px,txy,sxy,sid,size)
                add_count(result['layer'],face[seen])
                if collect:result['depth_witnesses'].extend(visible_depth_witnesses(face[seen],other[seen],py[seen],px[seen],txy,scene,d))
                for f,o in set(zip(face[seen].tolist(),other[seen].tolist())):
                    result['layer_partners'].setdefault(f,set()).add(o)
        return result
    def pose_measure(index,a,b,fields):
        nonlocal source_frame_bytes
        sourceV=None if exact_rest_repair else {k:posed_native(domains[k]['V'],domains[k]['WS'],a)for k in keys}
        oldV={k:posed_native(domains[k]['Q'],baseline[k],b)for k in keys}
        newV={k:posed_native(position(k),fields[k],b)if k in fields else oldV[k]for k in keys}
        source=None if sourceV is None else {k:v[domains[k]['F']]for k,v in sourceV.items()}
        before={k:v[domains[k]['F']]for k,v in oldV.items()}
        after={k:v[domains[k]['F']]for k,v in newV.items()}
        changed={k for k in fields if not np.array_equal(before[k],after[k])}
        # Whole-outfit visibility is also checked for native probes in which
        # every changed weight happens to have identical articulated motion.
        # Rollback may change a native weight row without changing its
        # deformation in a particular pose (same descendant mass). Key the
        # expensive posed-surface witnesses on the actual vertex values,
        # not merely a global weight-version counter. Use a compact exact
        # content fingerprint to avoid retaining every posed native mesh.
        signatures={k:blake2b(np.ascontiguousarray(newV[k]).view(np.uint8),digest_size=16).digest()for k in changed}
        # The baseline comparison remains fixed even as a candidate region
        # is rolled back. An unchanged garment can become newly uncovered
        # by movement of another layer: audit its visibility as well.
        if index in authority_cache:
            relevant,body_auth,auth=authority_cache[index]
            if not changed.issubset(relevant):
                relevant=relevant|changed;body_auth=None;auth=None
                baseline_cache.pop(index,None);after_visibility_cache.pop(index,None)
        else:
            relevant=set(keys);body_auth=None;auth=None
        ts={};tpose_cache={}
        for m in source_skin:
            if m not in target_skin:continue
            ta=target_skin[m]
            # All slots normally share an identical actual whole-body mesh.
            # Pose that exact array once; never approximate its geometry.
            if id(ta) not in tpose_cache:
                q,g,y=ta;tpose_cache[id(ta)]=posed_native(q,y,b)[g]
            ts[m]=tpose_cache[id(ta)]
        sv,sf,sw=all_s;tv,tf,tw=all_t
        source_scene=(None if exact_rest_repair else
                      np.vstack([*(domains[k]['V'][domains[k]['F']]for k in keys),sv[sf]])
                      if source_visibility_at_rest else
                      np.vstack([np.vstack(list(source.values())),posed_native(sv,sw,a)[sf]]))
        skin=ts[combined_skin_owner] if combined_skin_owner is not None else posed_native(tv,tw,b)[tf]
        if body_auth is None:
            # A source face crossing skin somewhere is not permission for
            # its *originally visible* part to disappear into target skin.
            # Source contact pairs are likewise not a blanket exemption for
            # layer clipping. Per-pixel barycentric source visibility below
            # is the authority. Only target crossings are needed to locate
            # potentially occluded samples; the actual posed source raster
            # decides whether that very authored patch was visible.
            body_auth={k:set() for k in relevant if k in body_domains}
            auth={(k,j):set() for k,j in combinations(keys,2) if k in relevant or j in relevant}
            authority_cache[index]=(relevant,body_auth,auth)
        frames=rest_frames
        if frames is None:
            frames={}
            for ang in angles:
                ck=(index,ang);cached=source_frames.get(ck)
                if cached is None:
                    xy,d,frame=_projection(source_scene,float(ang),size);ids=raster(xy,source_scene@d,size,size).astype(np.int32)
                    with frame_lock:
                        if source_frame_bytes+ids.nbytes<=64*1024**2:
                            source_frames[ck]=(ids,frame);source_frame_bytes+=ids.nbytes;context['source_frame_bytes']=source_frame_bytes
                else:
                    ids,frame=cached;xy,d,_=_projection(source_scene,float(ang),size,frame=frame)
                frames[ang]=(ids,xy,d)
        values={};signature=tuple((k,signatures[k])for k in sorted(signatures))
        # The preceding stage's final candidate becomes this stage's
        # baseline. Exact posed bytes, not a weight-version heuristic,
        # identify it (including changes in geometry).
        def scene_key(vertices):
            h=blake2b(digest_size=32)
            for k in keys:h.update(np.ascontiguousarray(vertices[k]).view(np.uint8))
            return h.digest()
        prior=repair_baselines.get(index) if exact_rest_repair else None
        if prior is None:prior=target_frames.get(index)
        if index not in baseline_cache and prior is not None and prior[0]==scene_key(oldV):
            if not (collect_witness and not changed and not prior[1]):
                baseline_cache[index]=prior[2]
                for k,v in prior[3].items():body_before_cache[index,k]=v
                for (k,j),v in prior[4].items():layer_before_cache[index,k,j]=v
        def prove_remote_unchanged(values):
            """Certify physical identity before tolerating a remote raster sample."""
            if (not contact_raster_margin or not changed or source_skin is not target_skin
                    or retained_source is not retained_target):return values
            old_counts=values['before']['body'];new_counts=values['after']['body']
            candidates=[f for f,n in new_counts.items() if n>old_counts.get(f,0)]
            if not candidates:return values
            lo=[];hi=[]
            for k in changed:
                moved=np.any(before[k]!=after[k],axis=(1,2))
                if moved.any():
                    lo.append(np.minimum(before[k][moved].min(1),after[k][moved].min(1)))
                    hi.append(np.maximum(before[k][moved].max(1),after[k][moved].max(1)))
            if not lo:return values
            lo=np.vstack(lo);hi=np.vstack(hi);proof={}
            for face in candidates:
                owner=int(np.searchsorted(offsets,face,side='right')-1)
                if not 0<=owner<len(keys):continue
                k=keys[owner];fi=face-off[k]
                triangle=before[k][fi]
                if not np.array_equal(triangle,after[k][fi]):continue
                delta=np.maximum(np.maximum(lo-triangle.max(0),triangle.min(0)-hi),0)
                distance=float(np.linalg.norm(delta,axis=1).min())
                # The same posed face meets the exact same posed target skin.
                # No changed triangle even approaches its 50mm neighbourhood,
                # hence no newly introduced local physical penetration.
                if distance>.05:proof[int(face)]=distance
            values['remote_unchanged_skin']=proof
            return values
        if not changed:
            # Exactly identical posed vertices cannot change occlusion.
            # Still account for the entire scene's existing contacts; a
            # single full raster is sufficient for both sides.
            cached=baseline_cache.get(index)
            if cached is not None and (not collect_witness or cached['depth_witnesses']):
                return {'before':cached,'after':cached}
            modes=[("before",before)]
        elif index in baseline_cache:
            values["before"]=baseline_cache[index]
            previous=after_visibility_cache.get(index)
            if previous is not None and previous[0]==signature:
                values["after"]=previous[1];return prove_remote_unchanged(values)
            modes=[("after",after)]
        else:modes=[("before",before),("after",after)]
        # In local contact-only repair the geometry moves by at most 3mm,
        # so the original camera's existing 7% border is sufficient. Keep
        # the same original projection for both scenes: recomputing a
        # viewport scale from a changed hip extent can otherwise shift a
        # raster sample half a metre away on a byte-identical chest mesh.
        fixed_camera=None
        if contact_raster_margin:
            original_scene=np.vstack([np.vstack(list(before.values())),skin])
            fixed_camera={angle:_projection(original_scene,float(angle),size)[2] for angle in frames}
        for mode,geometry in modes:
            scene=np.vstack([np.vstack(list(geometry.values())),skin])
            body=[];pairs={};faces={};box=domain_bounds(geometry);raw_body={};raw_layers={}
            if mode=='before':
                for k,raw in crossed_domains(geometry,ts,body_auth).items():
                    body_before_cache[index,k]=raw-body_auth[k]
            else:
                missing=[]
                for k in body_auth:
                    version=signatures[k] if k in changed else -1
                    if version==-1 and (index,k) in body_before_cache:continue
                    hit=body_after_cache.get((index,k))
                    if hit is None or hit[0]!=version:missing.append(k)
                if exact_rest_repair:
                    hits=refresh_body_crossings(geometry,before,ts,missing,
                        {k:body_before_cache[index,k] for k in missing if (index,k) in body_before_cache})
                else:hits=crossed_domains(geometry,ts,missing)
                for k,raw in hits.items():
                    version=signatures[k] if k in changed else -1
                    body_after_cache[index,k]=(version,raw-body_auth[k])
            for k in body_auth:
                if mode=='before' or (k not in changed and (index,k) in body_before_cache):
                    hit=body_before_cache[index,k]
                else:hit=body_after_cache[index,k][1]
                raw_body[k]=hit
                body.extend(off[k]+x for x in hit)
            for (k,j),source_hits in auth.items():
                key=(index,k,j)
                if mode=='before':
                    hits=(set(map(tuple,crossings(geometry[k],geometry[j],stable_order=False).tolist()))-source_hits) if possible_crossing(box,k,j) else set()
                    layer_before_cache[key]=hits
                elif k not in changed and j not in changed and key in layer_before_cache:
                    hits=layer_before_cache[key]
                else:
                    version=(signatures[k] if k in changed else -1,signatures[j] if j in changed else -1)
                    cached=layer_after_cache.get(key)
                    if cached is not None and cached[0]==version:hits=cached[1]
                    else:
                        if not possible_crossing(box,k,j):hits=set()
                        elif exact_rest_repair and key in layer_before_cache:
                            hits=refresh_layer_crossings(geometry[k],geometry[j],before[k],before[j],layer_before_cache[key])-source_hits
                        else:hits=set(map(tuple,crossings(geometry[k],geometry[j],stable_order=False).tolist()))-source_hits
                        layer_after_cache[key]=(version,hits)
                raw_layers[k,j]=hits
                if not hits:continue
                i,l=np.asarray(sorted(hits),int).T+np.array([[off[k]],[off[j]]])
                pairs.setdefault(k,set()).update((i*N+l).tolist());pairs.setdefault(j,set()).update((l*N+i).tolist())
                faces.setdefault(k,set()).update(i.tolist());faces.setdefault(j,set()).update(l.tolist())
            with_witness=collect_witness and (mode=="after" or not changed)
            values[mode]=visible(scene,np.asarray(sorted(body),int),faces,pairs,frames,collect=with_witness,fixed_camera=fixed_camera)
            if mode=="after" or not changed or exact_rest_repair:
                # Dictionaries own only exact face identities and compact
                # visibility summaries, not each pose's vertex/triangle arrays.
                result=values[mode]
                estimate=(sum(map(len,raw_body.values()))*80+sum(map(len,raw_layers.values()))*160+
                          (len(result['body'])+len(result['layer']))*128+len(result['depth_witnesses'])*768)
                if mode=="before" and exact_rest_repair:
                    if estimate<=64*1024**2/max(1,len(selected)):
                        key_digest=scene_key(oldV)
                        with frame_lock:
                            cached=repair_baselines.get(index)
                            if (cached is None or key_digest!=cached[0] or with_witness or not cached[1]) and (
                                sum(repair_baseline_estimates.values())-repair_baseline_estimates.get(index,0)+estimate<=64*1024**2):
                                repair_baselines[index]=(key_digest,with_witness,result,raw_body,raw_layers)
                                repair_baseline_estimates[index]=estimate
                if mode=="after" or not changed:
                    if estimate<=64*1024**2/max(1,len(selected)):
                        target_frames[index]=(scene_key(newV if changed else oldV),with_witness,result,raw_body,raw_layers)
                    else:target_frames.pop(index,None)
            if mode=="before":baseline_cache[index]=values[mode]
            else:after_visibility_cache[index]=(signature,values[mode])
        if not changed:values["after"]=values["before"]
        return prove_remote_unchanged(values)
    def inspect(fields):
        bad={k:set()for k in fields};history=[];body_gain=layer_gain=0;seam_count=0;depth_witnesses=[];contact_tolerance_used=False
        # The rest coordinates are immutable. If a physical join's weight
        # rows are exactly the baseline rows, no native pose can open a new
        # seam there. Only actually changed joins require posing; batch
        # their endpoints by domain pair for the exact same witness test.
        seam_groups={}
        for k,i,j,l in source_seams:
            wk=fields.get(k,baseline[k]);wj=fields.get(j,baseline[j])
            if np.array_equal(wk[i],baseline[k][i]) and np.array_equal(wj[l],baseline[j][l]) and np.array_equal(position(k)[i],domains[k]['Q'][i]) and np.array_equal(position(j)[l],domains[j]['Q'][l]):continue
            seam_groups.setdefault((k,j),[]).append((i,l))
        for a,b in poses:
            if not seam_groups:break
            for (k,j),pairs in seam_groups.items():
                i,l=np.asarray(pairs,dtype=int).T;x=domains[k];y=domains[j]
                old=posed_native(x['Q'][i],baseline[k][i],b)-posed_native(y['Q'][l],baseline[j][l],b)
                new=posed_native(position(k)[i],fields.get(k,baseline[k])[i],b)-posed_native(position(j)[l],fields.get(j,baseline[j])[l],b)
                violated=np.linalg.norm(new,axis=1)>np.maximum(.00005,np.linalg.norm(old,axis=1)+.00005)
                seam_count+=int(violated.sum())
                if k in bad:bad[k].update(i[violated].tolist())
                if j in bad:bad[j].update(l[violated].tolist())
        # Pose scenes are independent, and all candidate fields are immutable
        # until this audit completes. Use one Numba thread per worker; keep
        # ordered results so the exact witness and rollback order is unchanged.
        def measure(i):
            if workers>1:set_num_threads(1)
            return pose_measure(i,*poses[i],fields)
        if workers>1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                measured=list(pool.map(measure,selected))
        else:measured=[measure(i)for i in selected]
        for i,values in zip(selected,measured):
            if values is None:continue
            old=values['before'];new=values['after']
            if collect_witness:depth_witnesses.extend((i,*p)for p in new['depth_witnesses'])
            rec={'index':i,'probe':str(poses[i][0][0]),'before':{},'after':{},'remaining_visible_samples':{}}
            for typ,margin in [('body',0. if strict else .00009),('layer',0. if strict else .00015)]:
                bef=sum(old[typ].values());aft=sum(new[typ].values())
                before_frac=bef/max(old['garment'],1);after_frac=aft/max(new['garment'],1)
                rec['before'][typ]=before_frac;rec['after'][typ]=after_frac
                rec['remaining_visible_samples'][typ]=aft
                if typ=='body':body_gain+=bef-aft
                else:layer_gain+=bef-aft
                increased={face:n-old[typ].get(face,0)for face,n in new[typ].items()if n>old[typ].get(face,0)}
                # Compare NET visible coverage in physical source regions.
                # This preserves a genuine local improvement even if its
                # remaining small contact moves to different face IDs.
                net=source_region_pixel_delta(old[typ],new[typ],region_ids)
                total_bad=after_frac>before_frac+margin and aft-bef>(0 if strict else 3)
                threshold=0. if strict else max(3.,margin*max(new['garment'],1))
                for face,n in increased.items():
                    region=int(region_ids[face]);gain=net.get(region,0)
                    if strict and aft<=bef and neighbouring_pixel_redistribution(region,net,region_voxels,region_lookup):continue
                    if gain<=threshold and not(total_bad and gain>=2):continue
                    owner=int(np.searchsorted(offsets,face,side='right')-1)
                    # Optional strictly bounded raster redistribution ONLY for
                    # a local position repair on untouched native weights.
                    # Source-space evidence, depth and aggregate pose counts
                    # must all support one microscopic shifted skin sample.
                    if (contact_raster_margin and geometry_mode and strict and not contact_tolerance_used
                        and typ=='body' and n==1 and gain==1
                        and all(np.array_equal(w,baseline[k]) for k,w in fields.items())
                        and all(sum(new[t].values())<=sum(old[t].values()) and
                                sum(new[t].values())/max(new['garment'],1)<=sum(old[t].values())/max(old['garment'],1)
                                for t in ('body','layer'))):
                        losses=[f for f,c in old[typ].items() if c>new[typ].get(f,0)]
                        distances=np.linalg.norm(source_centres[losses]-source_centres[face],axis=1) if losses else np.empty(0)
                        depth=[w[-1] for w in new['depth_witnesses'] if w[0]==face and w[1]>=N]
                        remote=values.get('remote_unchanged_skin',{}).get(face)
                        if remote is not None:
                            contact_tolerance_used=True
                            rec['tolerated_contact_redistribution']=dict(samples=1,
                                maximum_penetration_change_mm=0.0,nearest_moved_triangle_mm=remote*1000,
                                proof='exact_unchanged_posed_face_and_skin')
                            continue
                        if depth and distances.size and min(distances)<=.027 and max(depth)<=.00108:
                            contact_tolerance_used=True
                            rec['tolerated_contact_redistribution']=dict(samples=1,
                                maximum_penetration_mm=max(0,float(max(depth)-.00008))*1000,
                                nearest_lost_sample_mm=float(min(distances))*1000)
                            continue
                    if contact_raster_margin:
                        depth=[w[-1] for w in new['depth_witnesses'] if w[0]==face and w[1]>=N]
                        losses=[f for f,c in old[typ].items() if c>new[typ].get(f,0)]
                        distance=min(np.linalg.norm(source_centres[losses]-source_centres[face],axis=1)) if losses else None
                        rec.setdefault('rejected_contact_samples',[]).append(dict(face=int(face),domain=str(keys[owner]) if 0<=owner<len(keys) else None,
                            type=typ,samples=int(n),region_gain=int(gain),depth_mm=max(depth)*1000 if depth else None,
                            nearest_lost_sample_mm=float(distance)*1000 if distance is not None else None))
                    if 0<=owner<len(keys):
                        k=keys[owner]
                        bad.setdefault(k,set()).update(domains[k]['F'][face-off[k]].tolist())
                    if typ=='layer':
                        # A changed outer layer may obscure a source-visible
                        # unchanged layer. Roll back the actual occluder too.
                        for other in new['layer_partners'].get(face,()):
                            owner=int(np.searchsorted(offsets,other,side='right')-1)
                            if 0<=owner<len(keys):
                                p=keys[owner];bad.setdefault(p,set()).update(domains[p]['F'][other-off[p]].tolist())
            history.append(rec)
        return bad,history,body_gain,layer_gain,seam_count,depth_witnesses
    records=[]
    limit=max_rounds if strict or geometry_mode or audit_only else max_rounds+4
    for epoch in range(limit):
        if epoch>=max_rounds:
            recent=records[-3:]
            if len(recent)<3 or recent[-1]['skin_sample_improvement']<=0 or recent[-1]['visible_regression_vertices']>=recent[0]['visible_regression_vertices']:break
        bad,metrics,body_gain,layer_gain,seams,depth_witnesses=inspect(fields)
        nbad=sum(len(v)for v in bad.values())
        if epoch==0 and observation_sink is not None:observation_sink(keys,offsets,depth_witnesses,metrics)
        records.append(dict(epoch=epoch,visible_regression_vertices=nbad,skin_sample_improvement=body_gain,layer_sample_improvement=layer_gain,seam_witnesses=seams,poses=metrics))
        if progress:progress(f'Source-visible native motion guard {epoch}: {nbad} affected vertices, {body_gain} fewer skin samples, {layer_gain} fewer layer samples, {seams} seam witnesses.')
        if audit_only:
            if witness_sink is not None:witness_sink(keys,offsets,depth_witnesses)
            return {},dict(status='native_motion_inspected',poses=len(selected),native_seam_poses=len(poses),history=records,
                visible_skin_improvement=0,visible_layer_improvement=0,final_seam_witnesses=seams,
                remaining_visible_skin_samples=sum(p['remaining_visible_samples']['body'] for p in metrics),
                remaining_visible_layer_samples=sum(p['remaining_visible_samples']['layer'] for p in metrics),scope='whole_native_outfit')
        if not nbad:
            if (contact_raster_margin and any(p.get('tolerated_contact_redistribution') for p in metrics) and body_gain<=0):
                return {},dict(status='no_visible_motion_gain',poses=len(selected),history=records)
            if ((not strict and (body_gain<=0 or (geometry_mode and layer_gain<0))) or
                (strict and (body_gain<0 or layer_gain<0 or (body_gain==0 and layer_gain==0 and not allow_neutral_motion)))):
                return {},dict(status='no_visible_motion_gain',poses=len(selected),history=records)
            if witness_sink is not None:witness_sink(keys,offsets,depth_witnesses)
            return accepted_field(),dict(status='accepted',poses=len(selected),native_seam_poses=len(poses),history=records,
                               visible_skin_improvement=body_gain,visible_layer_improvement=layer_gain,final_seam_witnesses=seams,
                               remaining_visible_skin_samples=sum(p['remaining_visible_samples']['body'] for p in metrics),
                               remaining_visible_layer_samples=sum(p['remaining_visible_samples']['layer'] for p in metrics),
                               scope='whole_native_outfit')
        # Start with a gentle regional attenuation, then restore only the
        # still visibly affected source patches. Preserve all other useful
        # weight changes rather than rejecting this entire outfit proposal.
        if geometry_mode:
            from scipy.spatial import cKDTree
            from .seams import seam_groups
            seeds=[domains[k]['V'][np.asarray(sorted(ids),int)]for k,ids in bad.items()if ids]
            moved=set()
            if seeds:
                tree=cKDTree(np.vstack(seeds));radius=.008+.003*min(epoch,3)
                deltas={}
                for k in fields:
                    if k not in geometry:continue
                    d=domains[k];p=np.clip(tree.query(d['V'])[0]/radius,0,1);p=p*p*(3-2*p)
                    deltas[k]=(geometry[k]-d['Q'])*p[:,None]
                for group in seam_groups(source_seams,domains):
                    dx=np.mean([deltas[k][i] if k in deltas else np.zeros(3)for k,i in group],axis=0)
                    # A join involving a non-moving chart stays locked.
                    if any(k not in deltas for k,i in group):dx=np.zeros(3)
                    for k,i in group:
                        if k in deltas:deltas[k][i]=dx
                for k,v in deltas.items():
                    q=(domains[k]['Q']+v).astype(np.float32)
                    if not np.array_equal(q,geometry[k]):moved.add(k);geometry[k]=q
                moved.update(attenuate_shared_regions(domains,fields,baseline,bad,capacity,hard=True,radius=radius))
            fields={k:w for k,w in fields.items()if (k in geometry and not np.array_equal(geometry[k],domains[k]['Q'])) or not np.array_equal(w,baseline[k])}
            if not moved:break
        else:
            moved=attenuate_shared_regions(domains,fields,baseline,bad,capacity,
                                          hard=epoch>0,radius=.015+.004*min(epoch,3))
            for k in moved:versions[k]+=1
            if not moved:
                fields={k:w for k,w in fields.items()if not bad[k]}
                if not fields:break
                continue
            fields={k:w for k,w in fields.items()if not np.array_equal(w,baseline[k])}
        if not fields:break
    if strict and fields:
        # A bounded local rollback can leave one region unresolved. Retain
        # independent clean weight domains only if a final exact audit of
        # the surviving combined field proves there is no new visible harm.
        # This is not an alternate fit; all geometry and original native
        # weights remain available as the authoritative fallback.
        for _ in range(2):
            bad,metrics,body_gain,layer_gain,seams,_=inspect(fields)
            nbad=sum(len(v)for v in bad.values())
            records.append(dict(epoch=len(records),visible_regression_vertices=nbad,
                skin_sample_improvement=body_gain,layer_sample_improvement=layer_gain,
                seam_witnesses=seams,poses=metrics))
            if not nbad and min(body_gain,layer_gain)>=0 and (body_gain+layer_gain>0 or allow_neutral_motion) and not (contact_raster_margin and any(p.get('tolerated_contact_redistribution') for p in metrics) and body_gain<=0):
                return accepted_field(),dict(status='accepted',poses=len(selected),native_seam_poses=len(poses),history=records,
                    visible_skin_improvement=body_gain,visible_layer_improvement=layer_gain,final_seam_witnesses=seams,
                    remaining_visible_skin_samples=sum(p['remaining_visible_samples']['body']for p in metrics),
                    remaining_visible_layer_samples=sum(p['remaining_visible_samples']['layer']for p in metrics),scope='whole_native_outfit')
            remove=[k for k in fields if bad.get(k)]
            if not remove:break
            fields={k:w for k,w in fields.items()if k not in remove}
            if not fields:break
    return {},dict(status='visible_regression_not_qualified',poses=len(selected),history=records)
