"""Source-authorized clearance between independently fitted outfit models."""
from itertools import combinations
import numpy as np
from surface_distance import crossings, closest_surface, crossed_faces
from .contact_delta import new_pairs
from .motion_clearance import _chart_graph, changed_pairs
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


def _motion_safe(rows,batch,export,sources,fitted,baseline,proposal,pair,context):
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
            if {i,j}!=set(pair):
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
            reports.append({"outer_slot":batch[outer[0]].get("model_slot"),"outer":outer[1],
                            "inner_slot":batch[inner[0]].get("model_slot"),"inner":inner[1],"rest_crossings_removed":len(hits),
                            "sampled_poses":poses,"pose_crossings_removed":removed,
                            "maximum_adjustment_mm":max(float(np.linalg.norm(v-initial[k],axis=1).max()*1000)for k,v in proposal.items())})
            break
    return {k:v for k,v in baseline.items()if not np.array_equal(v,initial[k])},reports
