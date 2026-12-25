"""Source-relative refitting without asset-specific decisions."""
import itertools
import numpy as np
from .motion_skin import pose_probes,posed
from .motion_clearance import _chart_graph,protected_vertices,_contact_safe,changed_pairs
from .local_check import check as _check
from surface_distance import crossings
from .prepared_pose import PoseSurface,crossed_faces,changed_hits
from .weight_geometry import optimize_weights
from .greedy_pose import improve
from .contact_delta import new_pairs
def quality_refit(original,positions,skinning,target_glb,source_body,target_body,capacity,external,uv):
    names=list(positions)
    if uv is None or not names:return {},{}
    D={n:original.data(n)for n in names};j=skinning[names[0]]['joint_names']
    if any(D[n]['joint_names']!=j or skinning[n]['joint_names']!=j for n in names):return {},{}
    P={n:np.asarray(positions[n],dtype=float).copy()for n in names}
    W={n:skinning[n]['weights'].copy()for n in names}
    if set(uv.names)!=set(names):return {},{}
    sv,sf,sw=source_body;tv,tf,tw=target_body;rest=tv[tf]
    lock=protected_vertices(original,P,external);chart={n:_chart_graph(D[n]['V'],P[n],W[n])for n in names}
    key=lambda p:(p[0],p[3].tobytes(),p[4].tobytes())
    sp={key(x):x for x in pose_probes(original,j)}
    poses=[]
    for pr in pose_probes(target_glb,j):
        if key(pr) not in sp or not np.any(tw[:,pr[2]]>1e-7):continue
        sr=sp[key(pr)]
        poses.append((pr,sr,posed(sv,sw,*sr[1:])[sf],PoseSurface(posed(tv,tw,*pr[1:])[tf])))
    if not poses:return {},{}
    source_tri={};source_hits={}
    for k,(pr,sr,sb,tb) in enumerate(poses):
        for n,d in D.items():
            source_tri[k,n]=posed(d['V'],d['W'],*sr[1:])[d['F']]
            source_hits[k,n]=crossed_faces(source_tri[k,n],sb)
    def baseline(previous_tri=None,previous_hits=None,changed=None):
        tri={} if previous_tri is None else previous_tri.copy()
        hits={} if previous_hits is None else previous_hits.copy()
        for k,(pr,sr,sb,tb) in enumerate(poses):
            for n,d in D.items():
                if changed is not None and n not in changed:continue
                new=posed(P[n],W[n],*pr[1:])[d['F']]
                if (k,n) in tri:hits[k,n]=changed_hits(tri[k,n],new,tb,hits[k,n])
                else:hits[k,n]=crossed_faces(new,tb)
                tri[k,n]=new
        return tri,hits
    def edge_strain(n,Q):
        d=D[n];F=d['F'];e=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
        l=np.linalg.norm(d['V'][e[:,0]]-d['V'][e[:,1]],axis=1);keep=l>1e-6
        if not keep.any():return np.zeros(2)
        return np.percentile(np.abs(np.linalg.norm(Q[e[:,0]]-Q[e[:,1]],axis=1)[keep]/l[keep]-1),[95,99])
    def rel(h,k,n):return np.setdiff1d(h,source_hits[k,n])
    def safe_patch(n,prior,now,remote_only):
        novel=np.setdiff1d(now,prior)
        if not len(novel):return novel
        if not remote_only or len(now)>len(prior) or not len(prior):return novel
        F=D[n]['F'];vertices=np.unique(F[prior]);ring=np.flatnonzero(np.isin(F,vertices).any(1))
        return np.setdiff1d(novel,ring)
    def rollback(proposals,base_tri,base_hits,remote_only):
        Q={n:proposals.get(n,(P[n],W[n]))[0].copy()for n in names}
        QW={n:proposals.get(n,(P[n],W[n]))[1].copy()for n in names}
        pairs=[(n,m)for n,m in itertools.combinations(names,2) if n in proposals or m in proposals]
        layer_base={};layer_source={}
        for iteration in range(6):
            bad={n:[]for n in proposals};viol=0
            for n in proposals:
                if not _check(P[n],Q[n],D[n]['F'],rest):
                    bad[n].extend(np.flatnonzero(np.any(Q[n]!=P[n],axis=1)));viol+=1
            for n,m in pairs:
                fa,fb=D[n]['F'],D[m]['F'];bt=P[n][fa];ct=P[m][fb];nt=Q[n][fa];mt=Q[m][fb]
                if np.array_equal(bt,nt)and np.array_equal(ct,mt):continue
                if _contact_safe(D[n]['V'][fa],D[m]['V'][fb],bt,ct,nt,mt,fa,fb):continue
                before=set(map(tuple,crossings(bt,ct).tolist()));after=changed_pairs(bt,ct,nt,mt,before);delta=after-before
                if delta:
                    vi,vj=np.array(list(delta)).T
                    if n in proposals:bad[n].extend(fa[vi].ravel())
                    if m in proposals:bad[m].extend(fb[vj].ravel())
                    viol+=1
            for k,(pr,sr,sb,tb) in enumerate(poses):
                tri={n:posed(Q[n],QW[n],*pr[1:])[D[n]['F']]for n in names}
                for n in proposals:
                    prior=rel(base_hits[k,n],k,n);now=rel(changed_hits(base_tri[k,n],tri[n],tb,base_hits[k,n]),k,n)
                    invalid=safe_patch(n,prior,now,remote_only)
                    if len(invalid):bad[n].extend(D[n]['F'][invalid].ravel());viol+=1
                for n,m in pairs:
                    bt,ct=base_tri[k,n],base_tri[k,m];nt,mt=tri[n],tri[m];fa,fb=D[n]['F'],D[m]['F']
                    if np.array_equal(bt,nt)and np.array_equal(ct,mt):continue
                    delta=new_pairs(bt,ct,nt,mt)
                    if not delta:continue
                    if (k,n,m) not in layer_base:layer_base[k,n,m]=set(map(tuple,crossings(bt,ct).tolist()))
                    before=layer_base[k,n,m];after=changed_pairs(bt,ct,nt,mt,before)
                    if (k,n,m) not in layer_source:
                        layer_source[k,n,m]=set(map(tuple,crossings(source_tri[k,n],source_tri[k,m]).tolist()))
                    authored=layer_source[k,n,m]
                    if authored and len(after)<=max(len(before),len(authored)):
                        known=before|authored
                        va=np.unique(fa[np.asarray([i for i,j in known],dtype=int)])
                        vb=np.unique(fb[np.asarray([j for i,j in known],dtype=int)])
                        ra=set(np.flatnonzero(np.isin(fa,va).any(1)));rb=set(np.flatnonzero(np.isin(fb,vb).any(1)))
                        if all(i in ra and j in rb for i,j in delta):continue
                    vi,vj=np.array(list(delta)).T
                    if n in proposals:bad[n].extend(fa[vi].ravel())
                    if m in proposals:bad[m].extend(fb[vj].ravel())
                    viol+=1
            if not viol:
                total_before=total_after=0
                for n in proposals:
                    for k,(pr,sr,sb,tb) in enumerate(poses):
                        prior=rel(base_hits[k,n],k,n)
                        now=rel(changed_hits(base_tri[k,n],posed(Q[n],QW[n],*pr[1:])[D[n]['F']],tb,base_hits[k,n]),k,n)
                        if len(now)>len(prior):return {},{}
                        total_before+=len(prior);total_after+=len(now)
                if total_after>=total_before:return {},{}
                return Q,QW
            moved=False
            for n,ids in bad.items():
                if not ids:continue
                first,groups=chart[n];take=np.isin(groups,np.unique(groups[ids]))
                if not np.array_equal(Q[n][take],P[n][take])or not np.array_equal(QW[n][take],W[n][take]):moved=True
                Q[n][take]=P[n][take];QW[n][take]=W[n][take]
            if not moved:break
        return {},{}
    startP={n:x.copy()for n,x in P.items()};startW={n:x.copy()for n,x in W.items()}
    base_tri,base_hits=baseline()
    for n in names:
        active=[k for k,(pr,sr,sb,tb) in enumerate(poses) if np.any(W[n][:,pr[2]]>1e-7)]
        if not active or not any(len(rel(base_hits[k,n],k,n))for k in active):continue
        q,qw,report=optimize_weights(D[n],P[n],W[n],source_body,target_body,[(poses[k][0],poses[k][3])for k in active],[source_hits[k,n]for k in active],lock[n],capacity(n),uv)
        if report is None:continue
        Q,QW=rollback({n:(q,qw)},base_tri,base_hits,False)
        if Q:P,W=Q,QW;base_tri,base_hits=baseline(base_tri,base_hits,{n})
    proposals={}
    for n in names:
        d=D[n];pred,normal,strength,srcW,tgtW=uv.predict(d['V']);first,groups=chart[n]
        strength[np.isin(groups,groups[lock[n]])]=0
        prior=[len(rel(base_hits[k,n],k,n))for k in range(len(poses))]
        if not sum(prior)or not np.any(strength):continue
        old=edge_strain(n,P[n]);best=sum(prior)
        for alpha in (.25,.5,.75,1.):
            Q=P[n]+alpha*strength[:,None]*(pred-P[n]);Q=Q[first][groups]
            new=edge_strain(n,Q)
            if np.any(new>old+[.015,.03])or not _check(P[n],Q,d['F'],rest):continue
            qw=W[n];counts=[]
            for k,(pr,sr,sb,tb) in enumerate(poses):
                now=rel(changed_hits(base_tri[k,n],posed(Q,qw,*pr[1:])[d['F']],tb,base_hits[k,n]),k,n)
                prev=rel(base_hits[k,n],k,n)
                if len(now)>len(prev)or len(safe_patch(n,prev,now,True)):break
                counts.append(len(now))
            if len(counts)==len(poses)and sum(counts)<best:
                best=sum(counts);proposals[n]=(Q.copy(),qw.copy())
    if proposals:
        Q,QW=rollback(proposals,base_tri,base_hits,True)
        if Q:P,W=Q,QW;base_tri,base_hits=baseline(base_tri,base_hits,set(proposals))
    for n in names:
        active=[k for k,(pr,sr,sb,tb) in enumerate(poses) if np.any(W[n][:,pr[2]]>1e-7)]
        if not active:continue
        q,qw=improve(D[n],P[n],W[n],source_body,target_body,[(poses[k][0],poses[k][3])for k in active],[source_hits[k,n]for k in active],lock[n])
        if np.array_equal(q,P[n])and np.array_equal(qw,W[n]):continue
        Q,QW=rollback({n:(q,qw)},base_tri,base_hits,False)
        if Q:P,W=Q,QW;base_tri,base_hits=baseline(base_tri,base_hits,{n})
    results={};reports={}
    for n in names:
        if np.array_equal(P[n],startP[n])and np.array_equal(W[n],startW[n]):continue
        results[n]={'positions':P[n].astype(np.float32),'weights':W[n]}
        reports[n]={'max_displacement_mm':float(np.linalg.norm(P[n]-startP[n],axis=1).max()*1000),'changed_weights':int(np.count_nonzero(np.any(W[n]!=startW[n],axis=1)))}
    return results,reports
