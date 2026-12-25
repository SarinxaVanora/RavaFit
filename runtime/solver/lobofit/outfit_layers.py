"""Source-authorized clearance between independently fitted outfit models."""
from itertools import combinations
import numpy as np
from surface_distance import crossings, closest_surface, crossed_faces
from .contact_delta import new_pairs
from .motion_clearance import _chart_graph, _connectivity, changed_pairs
from .motion_skin import _remap, pose_probes, posed, sample, surface
from .local_check import check as static_safe
from .seams import cross_domain_edges


def _source_order(outer,inner,face_ids):
    ids=np.unique(outer["F"][face_ids])
    _,_,s,d,_=closest_surface(outer["V"][ids],inner["V"][inner["F"]])
    return float(np.mean((s>.00015)&(d<.006)))


def _eligible(outer,inner,fit,locked):
    _,_,s,d,_=closest_surface(outer["V"],inner["V"][inner["F"]])
    first,raw=_chart_graph(outer["V"],fit["V"],fit["W"])
    near=(s>.00015)&(d<.006)
    near[np.isin(raw,raw[locked])]=False
    near[np.isin(raw,np.unique(raw[~near]))]=False
    return near,first,raw


def _push_outer(outer,inner,fit_outer,fit_inner,locked,posed_refs,goal):
    """Pressure only vertices with an authored outside relationship."""
    P=fit_outer["V"].astype(float);F=outer["F"];G=inner["F"]
    it=fit_inner["V"][G];near,first,raw=_eligible(outer,inner,fit_outer,locked)
    ids=np.flatnonzero(near)
    if not len(ids):return P.astype(np.float32)
    normals=closest_surface(P,it)[1]
    Q=P.copy()
    for _ in range(4):
        sd=closest_surface(Q[ids],it)[2]
        depth=np.maximum(goal-sd,0)
        for transform,body in posed_refs:
            sd=closest_surface(transform(Q)[ids],body)[2]
            depth=np.maximum(depth,goal-sd)
        push=np.zeros_like(P)
        push[ids]=normals[ids]*np.clip(depth,0,.001)[:,None]
        Q+=push[first][raw]
    # A convex inner triangle may cut the middle of a coarse outer face
    # even when all three vertices have positive signed clearance.
    for _ in range(3):
        hits=crossings(Q[F],it)
        if not len(hits):break
        ids=np.unique(F[hits[:,0]])
        ids=ids[near[ids]]
        if not len(ids):break
        push=np.zeros_like(Q);push[ids]=closest_surface(Q[ids],it)[1]*.00025
        # All coordinate/weight-identical chart copies receive the same delta.
        group=np.zeros((len(first),3));group[raw[ids]]=push[ids]
        Q+=group[raw]
    return Q.astype(np.float32)


def _follow_layers(sources,fitted,baseline,proposal,locks,primary):
    """Carry close, authored outer trim with its displaced supporting cloth."""
    moved={k for k,q in proposal.items() if np.any(q!=baseline[k])}
    for _ in range(len(sources)):
        added=False
        for support in tuple(sorted(moved)):
            S=sources[support];old=baseline[support];new=proposal[support]
            for outer,D in sources.items():
                if outer in moved or outer==primary:continue
                d=fitted[outer];f=D["F"];g=S["F"]
                delta=new_pairs(old[g],baseline[outer][f],new[g],baseline[outer][f])
                if not delta:continue
                i,j=np.array(sorted(delta)).T
                if crossings(S["V"][g],D["V"][f],first=True).size:continue
                if _source_order(D,S,j)<.8 or _source_order(S,D,i)>.2:continue
                near,first,raw=_eligible(D,S,d,locks[outer])
                push,distance=sample(d["V"],(old,g,new-old))
                push[~near|(distance>=.008)]=0
                q=(d["V"]+push[first][raw]).astype(np.float32)
                if np.any(q!=baseline[outer]):
                    proposal[outer]=q;moved.add(outer);added=True
        if not added:break
    return proposal


def _poses(rows,fitted):
    names=sorted({n for d in fitted.values()for n in d["joint_names"]})
    weights={k:_remap(d,names)for k,d in fitted.items()}
    probes={p:{(a,R.tobytes(),o.tobytes()):(a,pi,c,R,o)
                for a,pi,c,R,o in pose_probes(row[3],names)}for p,row in rows.items()}
    source_probes={p:{(a,R.tobytes(),o.tobytes()):(a,pi,c,R,o)
                for a,pi,c,R,o in pose_probes(row[2],names)}for p,row in rows.items()}
    return names,weights,probes,source_probes


def _anatomy(rows,batch,export,names,model):
    row=rows[model];dst=row[3];r=row[4]
    body=surface(dst,[i["name"]for i in r.get("transplant",{}).get("inserted",[])],names)
    if body is not None:return body
    parts=[];offset=0
    for path in (batch[model].get("target_body_glbs")or{}).values():
        from pathlib import Path
        p=Path(path)
        if not p.is_file():continue
        g=export.GLB(p);data=surface(g,g.mesh_names(),names)
        if data is None:continue
        v,f,w=data;parts.append((v,f+offset,w));offset+=len(v)
    return tuple(np.vstack([p[i]for p in parts])for i in range(3))if parts else None


def _motion_safe(rows,batch,export,sources,fitted,baseline,proposal,pair,context,qualified_keys=()):
    names,weights,probes,source_probes=context
    anatomy={k:_anatomy(rows,batch,export,names,k[0])for k in proposal}
    if any(v is None for v in anatomy.values()):return False,0,0
    keys=sorted(set().union(*(set(p)for p in probes.values())))
    total_before=total_after=0
    a,b=pair
    for key in keys:
        old={};new={}
        for k,d in fitted.items():
            pr=probes[k[0]].get(key)
            fn=lambda v:posed(v,weights[k],*pr[1:]) if pr is not None else v
            f=sources[k]["F"];old[k]=fn(baseline[k])[f]
            new[k]=fn(proposal[k])[f]if k in proposal else old[k]
            if k not in proposal or pr is None:continue
            ids=np.flatnonzero(np.any(old[k]!=new[k],axis=(1,2)))
            if not len(ids):continue
            v,bf,w=anatomy[k];body=posed(v,w,*pr[1:])[bf]
            hits=crossed_faces(new[k][ids],body)
            if len(hits)and len(np.setdiff1d(hits,crossed_faces(old[k][ids],body))):return False,0,0
        for i,j in combinations(fitted,2):
            if i not in proposal and j not in proposal:continue
            if {i,j}!=set(pair) or key in qualified_keys:
                if new_pairs(old[i],old[j],new[i],new[j]):return False,0,0
                continue
            # For the repaired pair preserve original posed contacts, but
            # permit removal of source-relative collision witnesses.
            source_i=sources[i];source_j=sources[j]
            spi=source_probes[i[0]].get(key);spj=source_probes[j[0]].get(key)
            vi=posed(source_i["V"],_remap(source_i,names),*spi[1:])if spi else source_i["V"]
            vj=posed(source_j["V"],_remap(source_j,names),*spj[1:])if spj else source_j["V"]
            authored=set(map(tuple,crossings(vi[source_i["F"]],vj[source_j["F"]]).tolist()))
            before=set(map(tuple,crossings(old[i],old[j]).tolist()))-authored
            after=set(map(tuple,crossings(new[i],new[j]).tolist()))-authored
            if after:return False,0,0
            total_before+=len(before);total_after+=len(after)
    return True,len(keys),total_before-total_after


def _hip_stress_context(context):
    """Extend proximal leg articulation without changing ordinary pose witnesses."""
    from scipy.spatial.transform import Rotation
    names,weights,probes,source_probes=context
    def extended(mapping):
        result={model:dict(pr) for model,pr in mapping.items()}
        for model,pr in result.items():
            for k,p in list(pr.items()):
                bone,pivot,cols,R,o=p
                if not bone.startswith("j_asi_a_"):continue
                for factor in (1.5,2.):
                    rot=Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec()*factor).as_matrix()
                    pr[(bone,rot.tobytes(),o.tobytes())]=(bone,pivot,cols,rot,o)
        return result
    return names,weights,extended(probes),extended(source_probes)


def _stress_margin(rows,batch,export,sources,fitted,baseline,outer,inner,locks,context):
    """Repair small residual contacts under deeper hip motion, only at witnessed charts."""
    from scipy.sparse.csgraph import dijkstra
    stress=_hip_stress_context(context)
    names,weights,probes,source_probes=stress
    source_outer,source_inner=sources[outer],sources[inner]
    F,G=source_outer["F"],source_inner["F"]
    current={k:dict(d,V=baseline[k])for k,d in fitted.items()}
    W0,W1=(_remap(sources[k],names)for k in (outer,inner))
    refs=[];seeds=[];count=0
    qualified_keys=set().union(*(set(p)for p in context[2].values()))
    keys=(set(probes[outer[0]])&set(probes[inner[0]]))-qualified_keys
    for key in sorted(keys):
        op=probes[outer[0]][key];ip=probes[inner[0]][key]
        sp=source_probes[outer[0]].get(key);si=source_probes[inner[0]].get(key)
        if sp is None or si is None:continue
        transform=lambda v,p=op:posed(v,weights[outer],*p[1:])
        body=posed(baseline[inner],weights[inner],*ip[1:])[G]
        observed=set(map(tuple,crossings(transform(baseline[outer])[F],body).tolist()))
        if not observed:continue
        authored=set(map(tuple,crossings(posed(source_outer["V"],W0,*sp[1:])[F],
                                          posed(source_inner["V"],W1,*si[1:])[G]).tolist()))
        novel=observed-authored
        if not novel:continue
        i,j=np.array(sorted(novel)).T
        if _source_order(source_outer,source_inner,i)<.8 or _source_order(source_inner,source_outer,j)>.2:continue
        seeds.extend(F[i].ravel());count+=len(novel)
        refs.append((transform,body,authored))
    if not seeds:return {},{}
    near,first,raw=_eligible(source_outer,source_inner,current[outer],locks[outer])
    seeds=np.unique(seeds)
    if not np.all(near[seeds]):return {},{}
    P=baseline[outer];graph=_connectivity(F,raw,P,first)
    normal=closest_surface(P,baseline[inner][G])[1]
    for radius,mm in ((.008,.25),(.008,.5),(.015,.5),(.015,.75),(.025,1.),(.025,1.5)):
        dist=dijkstra(graph,directed=False,indices=np.unique(raw[seeds]),min_only=True,limit=radius)[raw]
        strength=np.maximum(1-dist/radius,0)**2;strength[~near]=0
        q=(P+(strength*mm/1000)[:,None]*normal).astype(np.float32)[first][raw]
        if any(set(map(tuple,crossings(transform(q)[F],body).tolist()))-authored for transform,body,authored in refs):continue
        proposal=_follow_layers(sources,current,baseline,{outer:q},locks,inner)
        if any(not static_safe(baseline[k],v,sources[k]["F"],rows[k[0]][-1])for k,v in proposal.items()):continue
        if any(new_pairs(baseline[i][sources[i]["F"]],baseline[j][sources[j]["F"]],
            proposal.get(i,baseline[i])[sources[i]["F"]],proposal.get(j,baseline[j])[sources[j]["F"]])
            for i,j in combinations(sources,2)if i in proposal or j in proposal):continue
        ok,poses,removed=_motion_safe(rows,batch,export,sources,current,baseline,proposal,(outer,inner),stress,qualified_keys)
        if not ok:continue
        return proposal,{"stress_pose_crossings_removed":removed,"stress_sampled_poses":poses,
            "stress_maximum_adjustment_mm":max(float(np.linalg.norm(v-baseline[k],axis=1).max()*1000)for k,v in proposal.items())}
    return {},{"stress_pose_crossings_remaining":count}


def repair(rows,batch,export,sources,fitted):
    baseline={k:d["V"] for k,d in fitted.items()};initial=baseline.copy()
    context=None;reports=[]
    locks={k:set()for k in sources}
    for a,i,b,j in cross_domain_edges(sources):
        locks[a].add(i);locks[b].add(j)
    locks={k:np.array(sorted(v),dtype=int)for k,v in locks.items()}
    for a,b in combinations(sources,2):
        if a[0]==b[0]:continue
        A,B=sources[a],sources[b];fa,fb=A["F"],B["F"]
        hits=crossings(baseline[a][fa],baseline[b][fb])
        if not len(hits):continue
        # Never interpret an authored interpenetrating/contact layer as an
        # ordered, separated one: the original topology is the authority.
        if crossings(A["V"][fa],B["V"][fb],first=True).size:continue
        i,j=hits.T
        oa=_source_order(A,B,i);ob=_source_order(B,A,j)
        if oa>=.8 and ob<=.2:outer,inner=a,b
        elif ob>=.8 and oa<=.2:outer,inner=b,a
        else:continue
        if context is None:context=_poses(rows,fitted)
        names,weights,probes,source_probes=context
        current={k:dict(d,V=baseline[k])for k,d in fitted.items()}
        posed_refs=[]
        for key in sorted(set(probes[outer[0]])&set(probes[inner[0]])):
            op=probes[outer[0]][key];ip=probes[inner[0]][key]
            transform=lambda v,p=op:posed(v,weights[outer],*p[1:])
            posed_refs.append((transform,posed(baseline[inner],weights[inner],*ip[1:])[sources[inner]["F"]]))
        for goal in (.001,.0005,.0015,.002):
            q=_push_outer(sources[outer],sources[inner],current[outer],current[inner],locks[outer],posed_refs,goal)
            if np.linalg.norm(q-baseline[outer],axis=1).max()>.003:continue
            if crossings(q[sources[outer]["F"]],baseline[inner][sources[inner]["F"]],first=True).size:continue
            proposal=_follow_layers(sources,current,baseline,{outer:q},locks,inner)
            if any(np.linalg.norm(v-baseline[k],axis=1).max()>.003 or
                   not static_safe(baseline[k],v,sources[k]["F"],rows[k[0]][-1])for k,v in proposal.items()):continue
            if any(new_pairs(baseline[i][sources[i]["F"]],baseline[j][sources[j]["F"]],
                             proposal.get(i,baseline[i])[sources[i]["F"]],proposal.get(j,baseline[j])[sources[j]["F"]])
                   for i,j in combinations(sources,2)if (i in proposal or j in proposal)and {i,j}!={outer,inner}):continue
            ok,poses,removed=_motion_safe(rows,batch,export,sources,current,baseline,proposal,(outer,inner),context)
            if not ok:continue
            baseline.update(proposal)
            margin,stress_report=_stress_margin(rows,batch,export,sources,fitted,baseline,outer,inner,locks,context)
            baseline.update(margin)
            reports.append({**stress_report,"outer_slot":batch[outer[0]].get("model_slot"),"outer":outer[1],
                            "inner_slot":batch[inner[0]].get("model_slot"),"inner":inner[1],"rest_crossings_removed":len(hits),
                            "sampled_poses":poses,"pose_crossings_removed":removed,
                            "maximum_adjustment_mm":max(float(np.linalg.norm(v-initial[k],axis=1).max()*1000)for k,v in {**proposal,**margin}.items())})
            break
    # A source-separated pair can be clean at rest yet clip only under its
    # own cloth controls. This pass is deliberately independent of the rest
    # contact entry gate, and preserves a source-authorized inner standoff.
    from .layer_gap import repair as repair_gap
    for outer,inner in ((a,b)for a in sources for b in sources if a[0]!=b[0]):
        data=sources[outer];other=sources[inner]
        if not any(n.startswith("j_sk_") and np.any(data["W"][:,i]>.01) for i,n in enumerate(data["joint_names"])):continue
        if np.any(data["V"].max(0)+.008<other["V"].min(0))or np.any(other["V"].max(0)+.008<data["V"].min(0)):continue
        if context is None:context=_poses(rows,fitted)
        changes,detail=repair_gap(rows,batch,export,sources,fitted,baseline,outer,inner,locks,context)
        if not changes:continue
        baseline.update(changes)
        report=next((r for r in reports if r.get("outer_slot")==batch[outer[0]].get("model_slot")and r.get("outer")==outer[1] and r.get("inner_slot")==batch[inner[0]].get("model_slot")and r.get("inner")==inner[1]),None)
        if report is None:
            report={"outer_slot":batch[outer[0]].get("model_slot"),"outer":outer[1],"inner_slot":batch[inner[0]].get("model_slot"),"inner":inner[1],"rest_crossings_removed":0}
            reports.append(report)
        report["cloth_control_clearance"]=detail
        report["maximum_adjustment_mm"]=max(report.get("maximum_adjustment_mm",0.),max(float(np.linalg.norm(v-initial[k],axis=1).max()*1000)for k,v in changes.items()))
    return {k:v for k,v in baseline.items()if not np.array_equal(v,initial[k])},reports
