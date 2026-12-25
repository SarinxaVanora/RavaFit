import numpy as np
from scipy.sparse.csgraph import dijkstra
from surface_distance import crossings,closest_surface
from .prepared_pose import crossed_faces,changed_hits
from .motion_skin import posed
from .motion_clearance import _chart_graph,_connectivity
from .local_check import check as _check
def improve(source,P,W,src,dst,poses,source_hits,locked):
    F=source['F'];sv,sf,sw=src;tv,tf,tw=dst
    first,chart=_chart_graph(source['V'],P,W);graph=_connectivity(F,chart,P,first)
    near=(closest_surface(source['V'],sv[sf])[3]<.02)&(closest_surface(P,tv[tf])[3]<.015)
    near[np.isin(chart,chart[locked])]=False
    near[np.isin(chart,np.unique(chart[~near]))]=False
    def own(tri,h,s,body,pr):
        ids=np.setdiff1d(h,s)
        if not len(ids):return np.empty(0,int)
        pairs=crossings(tri[ids],body)
        if not len(pairs):return np.empty(0,int)
        face=ids[pairs[:,0]];cw=W[F[face]].mean(1);bw=tw[tf[pairs[:,1]]].mean(1)
        mask=(np.minimum(cw,bw).sum(1)>.5)&(np.abs(cw[:,pr[2]].sum(1)-bw[:,pr[2]].sum(1))<.35)
        return np.unique(face[mask])
    Q=P.copy()
    for sweep in range(4):
        base=[posed(Q,W,*pr[1:])[F]for pr,b in poses]
        hits=[crossed_faces(t,b)for t,(_,b)in zip(base,poses)]
        owns=[own(t,h,s,b,pr)for t,h,s,(pr,b)in zip(base,hits,source_hits,poses)]
        priors=[np.setdiff1d(h,s)for h,s in zip(hits,source_hits)]
        if not sum(map(len,owns)):break
        improved=False
        for k,ids in enumerate(owns):
            if not len(ids):continue
            pr,b=poses[k]
            for face in ids:
                v=F[face]
                if not near[v].all():continue
                pair=crossings(base[k][face:face+1],b)
                if not len(pair):continue
                bn=b[pair[:,1]]
                n=np.cross(bn[:,1]-bn[:,0],bn[:,2]-bn[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
                mass=W[v][:,pr[2]].sum(1).mean();R=pr[3]
                gn=(1-mass)*n+mass*(n@R)
                gn=np.concatenate([gn.mean(0)[None],gn,closest_surface(Q[v],tv[tf])[1].mean(0)[None],np.eye(3),-np.eye(3)])
                gn/=np.maximum(np.linalg.norm(gn,axis=1,keepdims=True),1e-12)
                gn=np.unique(np.round(gn,4),axis=0)
                dist=dijkstra(graph,directed=False,indices=np.unique(chart[v]),min_only=True,limit=.012)
                best=None;best_score=sum(map(len,owns))
                for radius in (.004,.008,.012):
                    strength=np.maximum(1-dist/radius,0)**2;strength=strength[chart];strength[~near]=0
                    for direction in gn:
                        for mm in (.5,1.,1.5,2.,3.):
                            cand=Q+strength[:,None]*direction[None]*mm/1000
                            if np.linalg.norm(cand-P,axis=1).max()>.003:continue
                            tri=posed(cand,W,*pr[1:])[F];h=changed_hits(base[k],tri,b,hits[k]);rel=np.setdiff1d(h,source_hits[k])
                            if face in h or len(np.setdiff1d(rel,priors[k])):continue
                            if not _check(Q,cand,F,tv[tf]):continue
                            score=0;valid=True
                            for l,(p,body) in enumerate(poses):
                                t=posed(cand,W,*p[1:])[F];hh=changed_hits(base[l],t,body,hits[l]);r=np.setdiff1d(hh,source_hits[l])
                                if len(np.setdiff1d(r,priors[l])):valid=False;break
                                o=own(t,hh,source_hits[l],body,p)
                                if len(o)>len(owns[l]):valid=False;break
                                score+=len(o)
                            if valid and score<best_score:
                                best_score=score;best=cand
                                if score==0:break
                        if best is not None:break
                    if best is not None:break
                if best is not None:Q=best;improved=True;break
            if improved:break
        if not improved:break
    return Q,W
