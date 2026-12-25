"""Source-clear micro-contact refinement for stronger compound upper-body poses."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation
from surface_distance import closest_surface,crossed_faces
from .motion_skin import pose_probes,_remap
from .stress_refit import blend_pose,cases
from .motion_clearance import _chart_graph,_connectivity,protected_vertices,changed_hits
from .local_check import check
from .contact_delta import new_pairs


def probes(source,target,names,target_weights):
    """Additional diagnostics using actual rig pivots, not guessed body geometry."""
    a={p[0]:p for p in pose_probes(source,names)};b={p[0]:p for p in pose_probes(target,names)}
    joints=set(a)&set(b);out=[]
    def with_transform(p,R,o):return p[0],p[1],p[2],R,o
    def recipe(label,transforms):
        if any(n not in joints for n,_,_ in transforms):return
        out.append((label,[with_transform(a[n],R,o)for n,R,o in transforms],[with_transform(b[n],R,o)for n,R,o in transforms]))
    def rotation(n,axis,angle):
        v=np.zeros(3);v[axis]=np.deg2rad(angle);return n,Rotation.from_rotvec(v).as_matrix(),np.zeros(3)
    for n in sorted(joints):
        if not n.startswith(("j_mune_","iv_kyokin_phys_")) or not np.any(target_weights[:,b[n][2]]>1e-7):continue
        for axis in range(3):
            for mm in (-.018,.018):
                o=np.zeros(3);o[axis]=mm;recipe(n+" stronger displacement",[(n,np.eye(3),o)])
            for factor in (.85,1.15,1.25):
                d=np.ones(3);d[axis]=factor;recipe(n+" directional scale",[(n,np.diag(d),np.zeros(3))])
        if n.startswith("j_mune_"):
            side=n[-1]
            for axis,angle in ((0,-30),(0,30),(2,-45),(2,45)):
                for mm in (-.012,.012):
                    o=np.array([mm,0.,0.]);recipe(n+" compound shoulder",[(n,np.eye(3),o),rotation("j_ude_a_"+side,axis,angle),rotation("j_sako_"+side,2,angle/3)])
    return out


def refine(original,positions,skinning,target,source_body,target_body,external):
    if not positions:return {},{}
    names=next(iter(skinning.values()))['joint_names']
    if any(d['joint_names']!=names for d in skinning.values()):return {},{}
    sv,sf,sw=source_body;tv,tf,tw=target_body
    extra=probes(original,target,names,tw)
    if not extra:return {},{}
    ordinary,extended=cases(original,target,names,tw)
    D={n:original.data(n)for n in positions};P={n:np.asarray(v,dtype=float)for n,v in positions.items()};W={n:skinning[n]['weights']for n in positions}
    locks=protected_vertices(original,P,external);out={};reports={}
    active=np.unique(np.concatenate([np.asarray(p[2],int)for _,_,ps in extra for p in ps if p[0].startswith(('j_mune_','iv_kyokin_phys_'))]))
    body_ids=np.flatnonzero(np.any(tw[:,active]>1e-5,axis=1))
    if not len(body_ids):return {},{}
    lo=tv[body_ids].min(0)-.045;hi=tv[body_ids].max(0)+.045
    for n,d in D.items():
        v=P[n];w=W[n];f=d['F'];source_w=_remap(d,names)
        if np.any(v.max(0)<lo)or np.any(hi<v.min(0)):continue
        seed=[];novel_count=0;audits=[]
        def witness(sp,tp):
            source=blend_pose(d['V'],source_w,sp)[f];old=blend_pose(v,w,tp)[f]
            hs=crossed_faces(source,blend_pose(sv,sw,sp)[sf]);ht=crossed_faces(old,blend_pose(tv,tw,tp)[tf]);novel=np.setdiff1d(ht,hs)
            return sp,tp,hs,ht,novel
        for _,sp,tp in extra:
            row=witness(sp,tp);audits.append(row)
            if not len(row[2])and len(row[4]):seed.extend(f[row[4]].ravel());novel_count+=len(row[4])
        if not seed:continue
        audits.extend(witness(sp,tp)for _,sp,tp in ordinary+extended)
        first,raw=_chart_graph(d['V'],v,w);graph=_connectivity(f,raw,v,first)
        gap=closest_surface(v,tv[tf])[3];norm=closest_surface(v,tv[tf])[1]
        for radius,mm in ((.008,.25),(.008,.5),(.015,.5),(.015,.75),(.02,1.)):
            dist=dijkstra(graph,directed=False,indices=np.unique(raw[seed]),min_only=True,limit=radius)[raw]
            strength=np.maximum(1-dist/radius,0)**2;strength[(gap>.008)|np.isin(raw,raw[locks[n]])]=0
            q=(v+strength[:,None]*norm*mm/1000).astype(np.float32)[first][raw]
            if not check(v,q,f,tv[tf]):continue
            if any(new_pairs(v[f],P[m][D[m]['F']],q[f],P[m][D[m]['F']])for m in P if m!=n):continue
            valid=True
            # Check the source-clear novel witnesses first. Preserve every
            # original/ordinary and authored-contact pose without adding faces.
            for sp,tp,hs,ht,novel in sorted(audits,key=lambda r:not(len(r[4])and not len(r[2]))):
                old=blend_pose(v,w,tp)[f];new=blend_pose(q,w,tp)[f];body=blend_pose(tv,tw,tp)[tf]
                h=changed_hits(old,new,body,ht);rel=np.setdiff1d(h,hs)
                if (not len(hs) and len(rel))or len(np.setdiff1d(rel,novel)):valid=False;break
                for m in P:
                    if m==n:continue
                    other=blend_pose(P[m],W[m],tp)[D[m]['F']]
                    if new_pairs(old,other,new,other):valid=False;break
                if not valid:break
            if not valid:continue
            out[n]={'positions':q,'weights':w};reports[n]={'source_clear_contacts_removed':novel_count,'sampled_poses':len(audits),'maximum_adjustment_mm':float(np.linalg.norm(q-v,axis=1).max()*1000)};P[n]=q;break
    return out,reports
