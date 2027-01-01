"""Shared native weight utilities and whole-anatomy motion qualification."""
import numpy as np
from scipy.spatial import cKDTree


def _combine(parts):
    v=[];f=[];w=[];offset=0;seen=set()
    for a,b,c in parts:
        identity=(id(a),id(b),id(c))
        if identity in seen:continue
        seen.add(identity);v.append(a);f.append(b+offset);w.append(c);offset+=len(a)
    return (np.vstack(v),np.vstack(f),np.vstack(w))if v else None


def max_residual(v,a,b,probes):
    """Largest native skin-relative displacement over independent probes."""
    out=np.zeros(len(v));diff=a-b;groups={}
    # The same descendant mass governs every direction/scale/translation
    # probe of a native control. Reuse the exact original sum for identical
    # column tuples; no probe or actual maximum displacement is skipped.
    for _,pivot,cols,R,offset in probes:
        groups.setdefault(tuple(cols),[]).append((pivot,R,offset))
    for cols,transforms in groups.items():
        mass=np.abs(diff[:,cols].sum(1))
        if not mass.any():continue
        maximum=np.zeros(len(v))
        for pivot,R,offset in transforms:
            delta=np.linalg.norm((v-pivot)@R.T+pivot-v+offset,axis=1)
            maximum=np.maximum(maximum,delta)
        out=np.maximum(out,mass*maximum)
    return out


def quantized_row(goal,fixed,base,capacity):
    """Maintain exact native weight mass and preserve garment-only controls."""
    row=np.maximum(goal,0);row[fixed]=base[fixed]
    free=np.flatnonzero(~fixed)
    keep=free[np.argsort(-row[free],kind='stable')[:max(0,capacity-int(fixed.sum()))]]
    if not len(keep) or row[keep].sum()<1e-12:return base
    q=np.zeros_like(row);q[fixed]=base[fixed]
    q[keep]=row[keep]*(1-q[fixed].sum())/row[keep].sum()
    iv=np.floor(q*255).astype(int);n=255-int(iv.sum());frac=q*255-iv
    if n>0:iv[np.argsort(-frac,kind='stable')[:n]]+=1
    q=iv/255.
    if np.any(np.abs(q[fixed]-base[fixed])>1e-8):return base
    return q


def attenuate_shared_regions(domains,fields,baseline,bad,capacity,*,hard=False,radius=.018):
    """Reduce a motion proposal coherently in source space, across layers.

    A rollback at one coat/lining/skin-supported region cannot independently
    freeze only one layer's weights. Respect exact source influence overlap
    and use a compact physical neighbourhood. Native rows remain quantized
    and within their original joint budget.
    """
    points=[];weights=[]
    for k,ids in bad.items():
        if not ids:continue
        ix=np.asarray(sorted(ids),int);points.append(domains[k]['V'][ix]);weights.append(domains[k]['WS'][ix])
    if not points:return set()
    X=np.vstack(points);W=np.vstack(weights);tree=cKDTree(X);changed=set()
    for k,q in fields.items():
        v=domains[k]['V'];ws=domains[k]['WS'];base=baseline[k]
        dist,idx=tree.query(v,k=min(4,len(X)))
        if dist.ndim==1:dist=dist[:,None];idx=idx[:,None]
        overlap=np.minimum(ws[:,None,:],W[idx]).sum(2)
        dd=np.min(np.where(overlap>.50,dist,np.inf),axis=1)
        if bad.get(k):dd[np.asarray(sorted(bad[k]),int)]=0
        # Move the whole source-welded chart fan together.
        _,iv=np.unique(v.astype(np.float32),axis=0,return_inverse=True);iv=iv.reshape(-1)
        local=np.full(iv.max()+1,np.inf);np.minimum.at(local,iv,dd);dd=local[iv]
        t=np.clip(dd/radius,0,1);t=t*t*(3-2*t)
        factor=t if hard else .5+.5*t
        active=np.flatnonzero((factor<1-1e-8)&np.any(q!=base,axis=1))
        if not len(active):continue
        old=q[active].copy();budget=capacity(k)
        for i in active:
            if hard and factor[i]<1e-8:q[i]=base[i];continue
            desired=base[i]+factor[i]*(q[i]-base[i])
            # Preserve influences that the source body donor did not alter.
            fixed=(base[i]>1e-8)&np.isclose(q[i],base[i],atol=1e-8,rtol=0)
            q[i]=quantized_row(desired,fixed,base[i],budget)
        if not np.array_equal(old,q[active]):changed.add(k)
    return changed


def qualify(domains,current,source_skin,target_skin,retained_source,retained_target,
            source_rig,target_rig,source_names,target_names,poses,capacity,progress=None,*,combined=False,geometry_sink=None):
    """One full-anatomy native weight refinement on locked rest geometry.

    Source-certified body followers inherit the actual native target body
    motion, not the source's absolute weight paint. Neighbouring equipment
    domains use the same full body reference. Audit the combined field rather
    than discarding a companion layer merely because it has no skin hit.
    """
    from .native_pose_validity import select
    from .native_motion_visibility import guard
    from .native_whole_body_follower import propose
    proposal,report=propose(domains,current,retained_source,retained_target,
                            source_rig,target_rig,source_names,target_names,capacity)
    if combined:
        # Qualify the source-certified per-model weights and full-anatomy
        # follower together against the original native baseline. A rejected
        # or absent combined proposal still leaves that baseline untouched.
        proposal={k:proposal.get(k,current.get(k,d['WT']))for k,d in domains.items()}
        proposal={k:w for k,w in proposal.items()if not np.array_equal(w,domains[k]['WT'])}
    # Audit the original weights even when no proposed correction exists.
    # The production caller must leave geometry_sink unset.
    if progress:progress(f'Whole anatomical motion field: {sum(int(np.any(w!=domains[k]["WT"],axis=1).sum())for k,w in proposal.items())} native weight rows in {len(proposal)} domains.')
    valid,validity=select(poses,retained_source,retained_target,source_rig,target_rig,
                          source_names,target_names,progress=progress)
    if not valid:return {},dict(report,body_pose_validity=validity,status='no_valid_native_motion')
    stage=domains if combined else {k:dict(d,WT=current.get(k,d['WT']))for k,d in domains.items()}
    # Skin contact and layer verification must see the same whole retained
    # body used to generate the field. No invented hidden anatomy is used.
    sa=_combine(retained_source.values());ta=_combine(retained_target.values())
    whole_s={k[0]:sa for k in stage};whole_t={k[0]:ta for k in stage}
    witness={};visibility_context={}
    def capture(keys,offsets,rows):
        witness.update(keys=keys,offsets=offsets,rows=rows)
    accepted,motion=guard(stage,proposal,valid,whole_s,whole_t,retained_source,retained_target,
                          target_rig,capacity,progress=progress,witness_sink=capture,shared_context=visibility_context,audit_only=not proposal)
    residual={'status':'no_source_visible_depth_witness'}
    final_witness=dict(witness);last_motion=motion;envelope={'status':'not_required'}
    selected={p['index']for p in (motion.get('history')or [{}])[-1].get('poses',[])}
    if (accepted or motion.get('status')=='native_motion_inspected') and witness.get('rows'):
        from .native_visible_weight_refine import refine
        now={k:accepted.get(k,d['WT'])for k,d in stage.items()}
        correction,residual=refine(domains,now,retained_source,retained_target,source_rig,target_rig,
            source_names,target_names,valid,capacity,witness['keys'],witness['offsets'],witness['rows'],progress=progress)
        if correction:
            # A local clearance pass is supplementary, not a second geometry
            # solver. Never accept a new visible region or layer regression
            # just because a linearized contact objective improved.
            corrected={k:dict(d,WT=now[k])for k,d in domains.items()}
            residual_witness={}
            def capture_residual(keys,offsets,rows):
                residual_witness.update(keys=keys,offsets=offsets,rows=rows)
            safe,check=guard(corrected,correction,valid,whole_s,whole_t,retained_source,retained_target,
                             target_rig,capacity,progress=progress,max_rounds=5,strict=True,shared_context=visibility_context,
                             witness_sink=capture_residual if geometry_sink is not None else None,selected_probes=selected or None)
            residual=dict(residual,qualification=check,status='accepted' if safe else 'no_safe_residual_visible_change')
            if safe:
                accepted.update(safe)
                if residual_witness:final_witness=residual_witness
                last_motion=check
    geometry_accepted=False
    # Physical source-relative clearances with insufficient permitted native
    # weight displacement need a *bounded* rest pressure correction. Use
    # the already measured whole-body witnesses, not another full solve.
    if (geometry_sink is not None and (accepted or motion.get('status')=='native_motion_inspected')
        and final_witness.get('rows') and residual.get('individually_infeasible',0)>=3
        and last_motion.get('remaining_visible_skin_samples',0)>0):
        from .native_motion_envelope import propose as envelope_propose,guard_rest,verify_rest
        final_weights={k:accepted.get(k,d['WT'])for k,d in stage.items()}
        try:
            G,envelope=envelope_propose(domains,final_weights,retained_source,retained_target,source_names,
                valid,final_witness['keys'],final_witness['offsets'],final_witness['rows'],progress=progress)
            if G:
                G=guard_rest(domains,G,source_names,retained_source=retained_source,
                             retained_target=retained_target,progress=progress)
            if G and verify_rest(domains,G,source_names,retained_source,retained_target):
                geo_stage={k:dict(d,WT=final_weights[k])for k,d in domains.items()}
                selected.update(p['index']for p in (last_motion.get('history')or [{}])[-1].get('poses',[]))
                # A moved source-certified clearance patch changes the
                # target body-weight correspondence. Recompute the donor on
                # that position field and qualify both together, avoiding
                # a separate second native motion pass.
                candidate_stage={k:dict(d,Q=G.get(k,d['Q']))for k,d in domains.items()}
                donor,donor_report=propose(candidate_stage,final_weights,retained_source,retained_target,
                    source_rig,target_rig,source_names,target_names,capacity,expanded=True)
                joint_weights={}
                safe_G,validated=guard(geo_stage,donor,valid,whole_s,whole_t,retained_source,retained_target,
                    target_rig,capacity,position_proposed=G,selected_probes=selected or None,max_rounds=3,
                    progress=progress,shared_context=visibility_context,joint_weight_sink=joint_weights.update)
                envelope=dict(envelope,qualification=validated,post_clearance_native_donor=donor_report)
                if (safe_G or joint_weights) and validated.get('status')=='accepted' and verify_rest(domains,safe_G,source_names,retained_source,retained_target):
                    if safe_G:geometry_sink(safe_G);geometry_accepted=True
                    accepted.update(joint_weights);envelope['status']='accepted'
                    envelope['max_mm']=float(max((np.linalg.norm(v-domains[k]['Q'],axis=1).max()*1000 for k,v in safe_G.items()),default=0))
                else:envelope['status']='motion_or_rest_clearance_not_qualified'
            else:envelope['status']='rest_clearance_not_qualified'
        except (ValueError,KeyError,IndexError,np.linalg.LinAlgError)as ex:
            envelope=dict(status='unavailable',reason=str(ex))
    clear_inspection=motion.get('status')=='native_motion_inspected' and not(motion.get('remaining_visible_skin_samples')or motion.get('remaining_visible_layer_samples'))
    status='accepted' if accepted or geometry_accepted or clear_inspection else 'native_motion_inspected' if motion.get('status')=='native_motion_inspected' else 'no_safe_shared_motion'
    return accepted,dict(report,body_pose_validity=validity,qualification=motion,
                         residual_visible_motion=residual,bounded_motion_clearance=envelope,status=status)
