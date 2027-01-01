"""Whole-outfit source-authorized motion weight qualification.
The rest geometry is immutable; only target-native skin weight rows can be
rolled back. Independent source and target pose bases are supplied by caller.
"""
import numpy as np
from itertools import combinations
from surface_distance import crossings,crossed_faces
from .motion_skin import posed_native
from .contact_delta import new_pairs
from .seams import cross_domain_edges


def guard(domains, proposed, poses, skinS=None, skinT=None, *, progress=None):
    if not proposed:return {},{'status':'no_changed_weights','poses':len(poses)}
    S=skinS or {};T=skinT or {};baseline={};src_rest={};tgt_rest={};groups={}
    for k,d in domains.items():
        baseline[k]=np.asarray(d['WT']);iv=np.unique(d['V'].astype('f4'),axis=0,return_inverse=True)[1];groups[k]=iv.reshape(-1)
        if k[0] in S and k[0] in T:
            sv,sf,sw=S[k[0]];tv,tf,tw=T[k[0]]
            src_rest[k]=set(crossed_faces(d['V'][d['F']],sv[sf]).tolist());tgt_rest[k]=set(crossed_faces(d['Q'][d['F']],tv[tf]).tolist())
    fields={k:np.asarray(w).copy()for k,w in proposed.items()if not np.array_equal(w,baseline[k])}
    # Sparse immutable witness IDs are reused across weight rollback rounds.
    # Keep memory bounded by actual contact sets, not all posed triangle arrays.
    body_witness_cache={};layer_witness_cache={}
    # Cache at most one exact candidate result per pose/domain or pair.
    # A rollback increments that domain's version; unaffected witnesses
    # are immutable across the following rollback passes.
    body_result_cache={};layer_result_cache={};versions={k:0 for k in fields}
    seam_edges=cross_domain_edges({k:dict(d,W=d['WS'],joint_names=d.get('joint_names',[str(i)for i in range(d['WS'].shape[1])]))for k,d in domains.items()});seam_last=0
    def violations(fields):
        nonlocal seam_last
        bad={k:set()for k in fields};body_count=layer_count=0;before=after=0;seam_last=0;raw_body_last=raw_layer_last=0
        if not fields:return bad,body_count,layer_count,before,after
        for pose_index,(a,b) in enumerate(poses):
            # A single-joint probe's entire deformation depends only on
            # the exact total mass in its descendant columns. When that
            # mass is byte-identical, no vertex or contact can change.
            # Prove this before posing every domain or building any BVH.
            # Compound probes are intentionally not approximated.
            if b[0]=='compound':
                active=fields
            else:
                cols=b[2]
                active={k:w for k,w in fields.items() if not np.array_equal(w[:,cols].sum(1),baseline[k][:,cols].sum(1))}
            if not active:continue
            old_vertices={k:posed_native(d['Q'],baseline[k],b)for k,d in domains.items()}
            new_vertices={k:posed_native(domains[k]['Q'],w,b)for k,w in active.items()}
            old={k:x[domains[k]['F']]for k,x in old_vertices.items()}
            new={k:x[domains[k]['F']]for k,x in new_vertices.items()}
            changed={k for k,x in new.items()if not np.array_equal(x,old[k])}
            if not changed:continue
            # A source-authored physical join remains coincident in motion.
            # Optional weight transfer cannot open a larger gap than the
            # verified native baseline, even when no triangles cross.
            for k,i,j,l in seam_edges:
                if k not in changed and j not in changed:continue
                prev=np.linalg.norm(old_vertices[k][i]-old_vertices[j][l]);curr=np.linalg.norm(new_vertices.get(k,old_vertices[k])[i]-new_vertices.get(j,old_vertices[j])[l])
                if curr>max(.00005,prev+.00005):
                    seam_last+=1
                    if k in bad:bad[k].add(i)
                    if j in bad:bad[j].add(l)
            source_body={};target_body={}
            for k in changed:
                if k not in src_rest:continue
                model=k[0];d=domains[k];f=d['F']
                if model not in source_body:
                    sv,sf,sw=S[model];tv,tf,tw=T[model];source_body[model]=posed_native(sv,sw,a)[sf];target_body[model]=posed_native(tv,tw,b)[tf]
                wkey=(pose_index,k)
                if wkey not in body_witness_cache:
                    author=set(crossed_faces(posed_native(d['V'],d['WS'],a)[f],source_body[model]).tolist())-src_rest[k]
                    previous=(set(crossed_faces(old[k],target_body[model]).tolist())-tgt_rest[k])-author
                    body_witness_cache[wkey]=(author,previous)
                author,previous=body_witness_cache[wkey]
                cached=body_result_cache.get(wkey);version=versions[k]
                if cached is not None and cached[0]==version:
                    current=cached[1]
                else:
                    current=(set(crossed_faces(new[k],target_body[model]).tolist())-tgt_rest[k])-author
                    body_result_cache[wkey]=(version,current)
                before+=len(previous);after+=len(current);extra=current-previous
                body_count+=len(extra)
                if extra:bad[k].update(f[np.asarray(sorted(extra),int)].ravel().tolist())
            for k,j in combinations(domains,2):
                if k not in changed and j not in changed:continue
                x,y=domains[k],domains[j];wkey=(pose_index,k,j)
                version=(versions[k] if k in changed else -1,versions[j] if j in changed else -1)
                cached=layer_result_cache.get(wkey)
                if cached is not None and cached[0]==version:
                    extra=cached[1]
                else:
                    extra=new_pairs(old[k],old[j],new.get(k,old[k]),new.get(j,old[j]))
                    if extra:
                        if wkey not in layer_witness_cache:
                            sv=posed_native(x['V'],x['WS'],a)[x['F']];tv=posed_native(y['V'],y['WS'],a)[y['F']]
                            layer_witness_cache[wkey]=set(map(tuple,crossings(sv,tv,stable_order=False).tolist()))
                        extra=extra-layer_witness_cache[wkey]
                    layer_result_cache[wkey]=(version,extra)
                if not extra:continue
                if not extra:continue
                layer_count+=len(extra);i,jj=np.asarray(sorted(extra),int).T
                if k in bad:bad[k].update(x['F'][i].ravel().tolist())
                if j in bad:bad[j].update(y['F'][jj].ravel().tolist())
        return bad,body_count,layer_count,before,after
    history=[];certified=False
    for epoch in range(4):
        bad,body,layer,before,after=violations(fields);history.append(dict(body_witnesses=body,layer_witnesses=layer,seam_witnesses=seam_last,body_before=before,body_after=after))
        if progress:progress(f'Native whole-outfit motion guard {epoch}: {body} skin, {layer} layer, {seam_last} seam witnesses')
        if not any(bad.values()):certified=True;break
        for k,ids in bad.items():
            if not ids:continue
            iv=groups[k];f=domains[k]['F'];mask=np.isin(iv,iv[np.asarray(sorted(ids),int)])
            ring=np.unique(f[mask[f].any(1)])
            if len(ring):mask|=np.isin(iv,iv[ring])
            if not np.array_equal(fields[k][mask],baseline[k][mask]):
                fields[k][mask]=baseline[k][mask];versions[k]+=1
        fields={k:w for k,w in fields.items()if not np.array_equal(w,baseline[k])}
    if not certified:
        for _ in range(len(fields)+1):
            bad,body,layer,before,after=violations(fields)
            if not any(bad.values()):break
            fields={k:w for k,w in fields.items()if not bad[k]}
    # A whole-outfit proposal that does not improve any native body witness
    # may not introduce visual risk merely to change weights.
    if after>before:fields={}
    report=dict(status='accepted' if fields else 'no_safe_motion_weights',poses=len(poses),history=history,final_body_witnesses=body,final_layer_witnesses=layer,final_seam_witnesses=seam_last,body_before=before,body_after=after,adjusted=[str(k)for k in fields])
    return fields,report
