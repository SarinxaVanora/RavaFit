"""Body-supported native donor weights on independent source and target rigs.

Uses the existing motion skin candidate; the only change is the donor basis and
the source-relative gate. Never poses a source with target pivots or drops its
source-native influences. Existing equal-rig fitting retains its prior path.
"""
import numpy as np
from itertools import combinations
from .rig import landmarks
from .race_proxy import plan
from .motion_skin import (candidate,native_donor_weights,pose_probes,posed,surface)
from .seams import boundary_edges,cross_domain_edges
from .contact_delta import new_pairs
from surface_distance import crossed_faces


def transfer(original,target,positions,skinning,source_body_names,target_body_names,capacity,body_suppression=None):
    sn=list(landmarks(original));tn=list(landmarks(target))
    if set(sn)==set(tn):return {},{"status":"same_native_joint_set"}
    src=surface(original,source_body_names,sn);dst=surface(target,target_body_names,tn,body_suppression) if body_suppression else surface(target,target_body_names,tn)
    if src is None or dst is None:return {},{"status":"missing_actual_native_body"}
    sv,sf,sw=src;tv,tf,tw=dst
    data={n:original.data(n)for n in positions}
    source_body_joints={n for i,n in enumerate(sn)if np.any(sw[:,i]>1e-8)}
    active=set(source_body_joints)
    for d in data.values():
        active.update(n for i,n in enumerate(d["joint_names"])if np.any(d["W"][:,i]>1e-8))
    mapping=plan(original,target,active-set(tn),source_body_joints)
    remapped_body=native_donor_weights(sw,sn,tn,mapping)
    donor_source=(sv,sf,remapped_body)
    source_weights={n:native_donor_weights(d["W"],d["joint_names"],sn)for n,d in data.items()}
    baseline={n:native_donor_weights(skinning[n]["weights"],skinning[n]["joint_names"],tn)for n in positions}
    # Every source join and repeated authored UV/chart position is protected.
    locks={n:set(np.unique(boundary_edges(d)).tolist())for n,d in data.items()}
    for a,i,b,j in cross_domain_edges(data):locks[a].add(i);locks[b].add(j)
    proposals={}
    for n,d in data.items():
        proposal=candidate(d["V"],positions[n],baseline[n],donor_source,dst,capacity(n))
        _,raw,cnt=np.unique(d["V"].astype(np.float32),axis=0,return_inverse=True,return_counts=True)
        locked=(cnt[raw]>1)|np.isin(raw,raw[list(locks[n])]) if locks[n] else (cnt[raw]>1)
        proposal[locked]=baseline[n][locked]
        if not np.array_equal(proposal,baseline[n]):proposals[n]=proposal
    if not proposals:return {},{"status":"no_supported_donor"}
    def key(pr):return pr[0],pr[3].tobytes(),pr[4].tobytes()
    sp={key(pr):pr for pr in pose_probes(original,sn)}
    tp={key(pr):pr for pr in pose_probes(target,tn)}
    if not set(sp)&set(tp):return {},{"status":"missing_common_native_poses"}
    records={};safe={};pose_cache={}
    # Native source proof + target actual skin, keep only fields that improve
    # an existing witness without creating a new source-relative face.
    for n,proposal in proposals.items():
        d=data[n];f=d["F"];q=positions[n];W=baseline[n];before=after=0;poses=[]
        base_body=tv[tf];base_old=set(crossed_faces(q[f],base_body).tolist())
        source_rest=set(crossed_faces(d["V"][f],sv[sf]).tolist())
        for k,b in tp.items():
            if not np.any(np.abs((proposal-W)[:,b[2]].sum(1))>1e-8):continue
            a=sp.get(k);tb=posed(tv,tw,*b[1:])[tf]
            orig_tri=d["V"][f] if a is None else posed(d["V"],source_weights[n],*a[1:])[f]
            source_body=sv[sf] if a is None else posed(sv,sw,*a[1:])[sf]
            authored=set(crossed_faces(orig_tri,source_body).tolist())
            old=posed(q,W,*b[1:])[f];old_rel=(set(crossed_faces(old,tb).tolist())-base_old)-(authored-source_rest)
            poses.append((b,tb,old_rel,authored))
        if not poses:continue
        # Revert local charts involved in new native source-relative contacts,
        # preserving original weights elsewhere. Up to four bounded passes.
        final=proposal.copy();bad=set()
        for attempt in range(4):
            before=after=0;bad=set()
            for b,tb,old_rel,authored in poses:
                hit=set(crossed_faces(posed(q,final,*b[1:])[f],tb).tolist());new_rel=(hit-base_old)-(authored-source_rest)
                before+=len(old_rel);after+=len(new_rel);bad.update(new_rel-old_rel)
            if not bad:break
            final[np.unique(f[list(bad)])]=W[np.unique(f[list(bad)])]
        records[n]=dict(before=before,after=after,new_faces=len(bad),poses=len(poses))
        if not bad and after<before:safe[n]=final;pose_cache[n]=(poses,base_old,source_rest)
    # Preserve the good parts of a weight field when a localized motion
    # contact appears. Restore the original source-connected vertex fan at
    # that exact witness rather than throwing away the entire mesh's fit.
    # Positions, topology, UVs and source chart/seam weights remain fixed.
    if not safe:
        return {},dict(status="no_safe_body_motion_weight",native_source_joints=len(sn),native_target_joints=len(tn),meshes=records,adjusted=[])
    weld={n:np.unique(d["V"].astype("f4"),axis=0,return_inverse=True)[1].reshape(-1)for n,d in data.items()}
    def restore_bad(fields,bad):
        changed=False
        for n,ids in bad.items():
            if n not in fields or not ids:continue
            f=data[n]["F"];w=fields[n];base=baseline[n];iv=weld[n]
            mask=np.isin(iv,iv[np.asarray(sorted(ids),int)])
            # Restore whole source-welded fan and one incident edge ring.
            ring=np.unique(f[mask[f].any(1)])
            if len(ring):mask|=np.isin(iv,iv[ring])
            changed|=not np.array_equal(w[mask],base[mask]);w[mask]=base[mask]
        return changed
    def body_violations(n,w):
        poses,base_old,source_rest=pose_cache[n];q=positions[n];f=data[n]["F"]
        before=after=0;new_faces=set()
        for b,tb,old_rel,authored in poses:
            hit=set(crossed_faces(posed(q,w,*b[1:])[f],tb).tolist());now=(hit-base_old)-(authored-source_rest)
            before+=len(old_rel);after+=len(now);new_faces.update(now-old_rel)
        return before,after,new_faces
    def layer_violations(fields):
        bad={n:set()for n in fields}
        if not fields:return bad
        for b in tp.values():
            old={n:posed(positions[n],baseline[n],*b[1:])[d["F"]]for n,d in data.items()}
            new={n:posed(positions[n],w,*b[1:])[data[n]["F"]]for n,w in fields.items()}
            for a,c in combinations(old,2):
                if a not in new and c not in new:continue
                extra=new_pairs(old[a],old[c],new.get(a,old[a]),new.get(c,old[c]))
                if not extra:continue
                fa,fc=np.asarray(sorted(extra),int).T
                if a in bad:bad[a].update(data[a]["F"][fa].ravel().tolist())
                if c in bad:bad[c].update(data[c]["F"][fc].ravel().tolist())
        return bad
    for _ in range(4):
        if not safe:break
        bad=layer_violations(safe)
        for n,w in safe.items():
            _,_,faces=body_violations(n,w)
            if faces:bad[n].update(data[n]["F"][np.asarray(sorted(faces),int)].ravel().tolist())
        if not any(bad.values()):break
        if not restore_bad(safe,bad):break
        safe={n:w for n,w in safe.items()if not np.array_equal(w,baseline[n])}
    # Verify actual survivors against peers that have been rolled back.
    # Never accept a count improvement that introduces a new identity.
    for _ in range(len(safe)+1):
        remove=set()
        for n,w in safe.items():
            before,after,bad=body_violations(n,w)
            records[n].update(after_layer_rollback=after,remaining_body_faces=len(bad))
            if bad or after>=before or np.array_equal(w,baseline[n]):remove.add(n)
        for n,ids in layer_violations(safe).items():
            if ids:remove.add(n)
        if not remove:break
        safe={n:w for n,w in safe.items()if n not in remove}
    # Ensure serialized joint order is unchanged from the actual target-native
    # garment skin payload, regardless of target global name ordering.
    accepted={}
    for n,w in safe.items():
        names=skinning[n]["joint_names"]
        accepted[n]=native_donor_weights(w,tn,names)
    return accepted,dict(status="accepted" if accepted else "strict_motion_layer_guard_rejected",
                         native_source_joints=len(sn),native_target_joints=len(tn),meshes=records,adjusted=sorted(accepted))
