"""Restore source-proven space between ordered layers during cloth articulation.

The ordinary solver's body-clearance floor must not consume the original gap
between garments. Only a demonstrated source-clear contact triggers a local
correction. Roll back every chart that introduces skin or remote layer contact.
"""
from itertools import combinations
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation
from surface_distance import crossings,crossed_faces,closest_surface
from .motion_clearance import _chart_graph,_connectivity,_contact_safe
from .motion_skin import pose_probes,posed,surface,_remap
from .contact_delta import new_pairs
from .local_check import check


def _rig_probe(glb,names,joint):
    sk=glb.js['skins'][0];nodes=glb.js['nodes'];jn=[nodes[i]['name']for i in sk['joints']]
    if joint not in jn:return None
    i=jn.index(joint);m=np.linalg.inv(glb.accessor(sk['inverseBindMatrices']).astype(float).reshape(-1,4,4).transpose(0,2,1))[i]
    def children(k):
        out={k}
        for child in nodes[k].get('children',[]):out.update(children(child))
        return out
    subtree={nodes[k].get('name')for k in children(sk['joints'][i])}
    return m[:3,3],[i for i,n in enumerate(names)if n in subtree]


def cloth_context(rows,context,active):
    names,weights,probes,source_probes=context
    probe={p:dict(x)for p,x in probes.items()};source={p:dict(x)for p,x in source_probes.items()}
    for model,row in rows.items():
        for n in active:
            for i,table in ((2,source[model]),(3,probe[model])):
                found=_rig_probe(row[i],names,n)
                if found is None:continue
                pivot,cols=found
                for axis in range(3):
                    for deg in (-15,-10,-5,5,10,15):
                        vector=np.zeros(3);vector[axis]=np.deg2rad(deg);R=Rotation.from_rotvec(vector).as_matrix();o=np.zeros(3)
                        table[n,R.tobytes(),o.tobytes()]=(n,pivot,cols,R,o)
    return names,weights,probe,source


def _ring(ids,faces):
    if not ids:return set()
    verts=np.unique(faces[np.array(sorted(ids),int)])
    return set(np.flatnonzero(np.isin(faces,verts).any(1)).tolist())


def _remote(old_a,old_b,new_a,new_b,source_a,source_b,fa,fb):
    before=set(map(tuple,crossings(old_a,old_b).tolist()));after=set(map(tuple,crossings(new_a,new_b).tolist()));authored=set(map(tuple,crossings(source_a,source_b).tolist()))
    known=before|authored;ra=_ring({i for i,j in known},fa);rb=_ring({j for i,j in known},fb)
    return {(i,j)for i,j in after-before if i not in ra or j not in rb} if authored else set()


def _skin_rollback(B,Q,delta,F,weights,body,probes,graph,first,raw):
    """Revert changed charts involved in any new actual posed skin contact."""
    v,bf,w=body;locked=set()
    for _ in range(4):
        bad=[]
        for p in probes.values():
            if not np.any(weights[:,p[2]]) and not np.any(w[:,p[2]]):continue
            old=posed(B,weights,*p[1:])[F];new=posed(Q,weights,*p[1:])[F]
            ids=np.flatnonzero(np.any(old!=new,axis=(1,2)))
            if not len(ids):continue
            anatomy=posed(v,w,*p[1:])[bf]
            extra=np.setdiff1d(crossed_faces(new[ids],anatomy),crossed_faces(old[ids],anatomy))
            bad.extend(F[ids[extra]].ravel())
        if not bad:return Q
        locked.update(bad)
        dist=dijkstra(graph,directed=False,indices=np.unique(raw[list(locked)]),min_only=True,limit=.008)[raw]
        Q=(B+delta*np.minimum(dist/.008,1.)[:,None]**2).astype(np.float32)[first][raw]
    return None


def repair(rows,batch,export,sources,fitted,baseline,outer,inner,locks,context):
    from .outfit_layers import _eligible,_anatomy,_hip_stress_context
    D,E=sources[outer],sources[inner];F,G=D['F'],E['F'];P=baseline[outer];B=baseline[inner]
    # The source pair must independently establish separated layer order.
    if crossings(D['V'][F],E['V'][G],first=True).size:return {},{}
    current={k:dict(d,V=baseline[k])for k,d in fitted.items()}
    near,first,raw=_eligible(D,E,current[outer],locks[outer]);
    if not np.any(near):return {},{}
    names,weights,_,_=context;active=[n for i,n in enumerate(names)if n.startswith('j_sk_') and np.any(weights[outer][near,i]>.01)]
    if not active:return {},{}
    names,W,pr,spr=cloth_context(rows,_hip_stress_context(context),active)
    SW={k:_remap(d,names)for k,d in sources.items()};source_body=surface(rows[inner[0]][2],rows[inner[0]][4]['transplant'].get('source_body_meshes',[]),names)
    target_body=_anatomy(rows,batch,export,names,inner[0])
    if source_body is None or target_body is None:return {},{}
    sv,sf,sw=source_body;tv,tf,tw=target_body;A=E['V'];sg=closest_surface(A,sv[sf])[2];_,innorm,tg,_,_=closest_surface(B,tv[tf]);
    first2,raw2=_chart_graph(A,B,fitted[inner]['W']);graph2=_connectivity(G,raw2,B,first2)
    eligible=(sg>.00015)&(tg>sg+.00015)&(sg<.006)&(tg<.008)
    eligible[np.isin(raw2,raw2[locks[inner]])]=False;eligible[np.isin(raw2,np.unique(raw2[~eligible]))]=False
    _,_,inside,distance,_=closest_surface(A,D['V'][F]);cover=(inside<-.00015)&(distance<.008)&eligible
    if not np.any(cover):return {},{}
    # Record only active pair poses; source-authored contacts may shift
    # within the established patch but cannot grow or move remotely.
    audits=[];witness_count=0
    keys=sorted(set(pr[outer[0]])&set(pr[inner[0]]),key=lambda k:(not k[0].startswith('j_sk_'),k))
    for key in keys:
        if not key[0].startswith('j_sk_') and not witness_count:return {},{}
        pa,pb=pr[outer[0]][key],pr[inner[0]][key];sa,sb=spr[outer[0]].get(key),spr[inner[0]].get(key)
        if sa is None or sb is None:continue
        a=posed(P,W[outer],*pa[1:])[F];b=posed(B,W[inner],*pb[1:])[G];old=crossings(a,b)
        if not len(old):continue
        x=posed(D['V'],SW[outer],*sa[1:])[F];y=posed(E['V'],SW[inner],*sb[1:])[G];authored=crossings(x,y)
        if key[0].startswith('j_sk_') and not len(authored):witness_count+=len(old)
        audits.append((key,pa,pb,a,b,x,y,authored))
    if not witness_count:return {},{}
    dist=dijkstra(graph2,directed=False,indices=np.unique(raw2[cover]),min_only=True,limit=.008)[raw2]
    strength=np.maximum(1-dist/.008,0)**2;strength[~eligible]=0
    delta=-np.clip(tg-sg,0,.0015)[:,None]*.6*strength[:,None]*innorm
    Q=(B+delta).astype(np.float32)[first2][raw2]
    if not check(B,Q,G,rows[inner[0]][-1]):return {},{}
    Q=_skin_rollback(B,Q,Q-B,G,W[inner],target_body,pr[inner[0]],graph2,first2,raw2)
    if Q is None:return {},{}
    # Revert inner charts causing a moved, remote authored contact.
    delta=Q-B;revert=set()
    for _ in range(4):
        bad=[]
        for key,pa,pb,a,b,x,y,authored in audits:
            if not len(authored):continue
            nb=posed(Q,W[inner],*pb[1:])[G];remote=_remote(a,b,a,nb,x,y,F,G)
            if remote:bad.extend(G[np.array(sorted({j for i,j in remote}),int)].ravel())
        if not bad:break
        revert.update(bad);dist=dijkstra(graph2,directed=False,indices=np.unique(raw2[list(revert)]),min_only=True,limit=.004)[raw2]
        Q=(B+delta*np.minimum(dist/.004,1.)[:,None]**2).astype(np.float32)[first2][raw2]
    # Clear the residual source-separated contacts with a minimal outer
    # pressure, never inflating unaffected cloth or changing its skinning.
    seeds=[]
    for key,pa,pb,a,b,x,y,authored in audits:
        if not len(authored):
            h=crossings(a,posed(Q,W[inner],*pb[1:])[G]);seeds.extend(F[h[:,0]].ravel())
    graph=_connectivity(F,raw,P,first);normal=closest_surface(P,B[G])[1]
    if seeds:
        dist=dijkstra(graph,directed=False,indices=np.unique(raw[seeds]),min_only=True,limit=.02)[raw]
        alternatives=((.004,.1),(.004,.2),(.008,.25),(.008,.5),(.012,.75))
    else:
        dist=np.full(len(P),np.inf);alternatives=((.004,0.),)
    for radius,mm in alternatives:
        strength=np.maximum(1-dist/radius,0)**2;strength[~near]=0;O=(P+strength[:,None]*normal*(mm/1000)).astype(np.float32)[first][raw]
        valid=True
        for key,pa,pb,a,b,x,y,authored in audits:
            na=posed(O,W[outer],*pa[1:])[F];nb=posed(Q,W[inner],*pb[1:])[G]
            if (not len(authored)and len(crossings(na,nb)))or (len(authored)and not _contact_safe(x,y,a,b,na,nb,F,G)):valid=False;break
        if not valid:continue
        proposal={k:v for k,v in ((outer,O),(inner,Q))if not np.array_equal(v,baseline[k])}
        if any(not check(baseline[k],v,sources[k]['F'],rows[k[0]][-1])for k,v in proposal.items()):continue
        if any(new_pairs(baseline[i][sources[i]['F']],baseline[j][sources[j]['F']],proposal.get(i,baseline[i])[sources[i]['F']],proposal.get(j,baseline[j])[sources[j]['F']])for i,j in combinations(sources,2)if i in proposal or j in proposal):continue
        # Full pose/body/other-layer gate. Use changed faces for anatomy and
        # exact local pair differences elsewhere, not a distance heuristic.
        anatomy={k:_anatomy(rows,batch,export,names,k[0])for k in proposal}
        if any(v is None for v in anatomy.values()):continue
        all_keys=sorted(set().union(*(set(p)for p in pr.values())))
        for key in all_keys:
            old={};new={}
            for k,d in fitted.items():
                p=pr[k[0]].get(key);fn=lambda v:posed(v,W[k],*p[1:])if p else v;f=sources[k]['F'];old[k]=fn(baseline[k])[f];new[k]=fn(proposal[k])[f]if k in proposal else old[k]
                if k not in proposal or p is None:continue
                ids=np.flatnonzero(np.any(old[k]!=new[k],axis=(1,2)));v,bf,w=anatomy[k];body=posed(v,w,*p[1:])[bf]
                if len(np.setdiff1d(crossed_faces(new[k][ids],body),crossed_faces(old[k][ids],body))):valid=False;break
            if not valid:break
            for i,j in combinations(fitted,2):
                if i not in proposal and j not in proposal:continue
                if {i,j}=={outer,inner} and key[0].startswith('j_sk_'):
                    spi=spr[i[0]].get(key);spj=spr[j[0]].get(key);fi=sources[i]['F'];fj=sources[j]['F'];si=posed(sources[i]['V'],SW[i],*spi[1:])[fi]if spi else sources[i]['V'][fi];sj=posed(sources[j]['V'],SW[j],*spj[1:])[fj]if spj else sources[j]['V'][fj]
                    if not _contact_safe(si,sj,old[i],old[j],new[i],new[j],fi,fj):valid=False;break
                elif new_pairs(old[i],old[j],new[i],new[j]):valid=False;break
            if not valid:break
        if valid:return proposal,{'cloth_control_contacts_removed':witness_count,'sampled_poses':len(all_keys),'maximum_adjustment_mm':max(float(np.linalg.norm(v-baseline[k],axis=1).max()*1000)for k,v in proposal.items())}
    return {},{}
