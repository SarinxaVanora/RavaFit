"""Coherent target-space recovery for source-certified native body contacts.
All adjacent garment domains receive the same compact spatial displacement.
Unlike independent per-garment pushes, coincident target seams and nearby
layers follow one field. Only exact contact improvements with no new body,
layer, self or winding witness are accepted.
"""
import numpy as np
from itertools import combinations
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from surface_distance import crossed_faces,closest_surface
from .local_check import _self_delta
from .contact_delta import new_pairs
from .seams import cross_domain_edges


def refine(domains,positions,skinS,skinT,*,locked=(),progress=None,rounds=2):
    q={k:np.asarray(v,dtype=np.float32).copy()for k,v in positions.items()};report=[];locked=set(locked)
    S={k:skinS[k[0]]for k in domains if k[0]in skinS and k[0]in skinT};T={k:skinT[k[0]]for k in S}
    source={k:set(crossed_faces(domains[k]['V'][domains[k]['F']],S[k]).tolist())for k in S}
    def bad(k,x):return set(crossed_faces(x[domains[k]['F']],T[k]).tolist())-source[k]
    now={k:bad(k,q[k])for k in S};seams=cross_domain_edges(domains)
    # Respect actual source-certified locked construction. A spatial field
    # touching any locked shell must not move it or its shared boundary.
    lock_points=np.vstack([q[k]for k in locked])if locked else None
    locktree=cKDTree(lock_points)if lock_points is not None and len(lock_points)else None
    sample=np.array([(i,j,5-i-j)for i in range(6)for j in range(6-i)],float)/5
    for epoch in range(rounds):
        improved=False
        for k in sorted(S,key=str):
            if k in locked or not now[k] or len(now[k])>100:continue
            d=domains[k];v,f=d['V'],d['F'];faces=np.array(sorted(now[k]),int);local=f[faces]
            # Recover connected source patches, not disconnected directions
            # (e.g. opposite sides of a limb) in one averaged push.
            rr=np.repeat(np.arange(len(faces)),3);_,col=np.unique(local,return_inverse=True);col=col.reshape(-1)
            graph=coo_matrix((np.ones(len(rr),dtype=np.int32),(rr,col)),shape=(len(faces),col.max()+1)).tocsr();_,groups=connected_components(graph@graph.T,directed=False)
            for gid in range(groups.max()+1):
                ids=faces[groups==gid];ids=np.array([i for i in ids if i in now[k]],int)
                if not len(ids):continue
                X=np.einsum('bi,fij->fbj',sample,v[f[ids]]).reshape(-1,3);Y=np.einsum('bi,fij->fbj',sample,q[k][f[ids]]).reshape(-1,3)
                ss=closest_surface(X,S[k]);ts=closest_surface(Y,T[k]);ext=(ss[2]>=.00005)&(ss[3]<.014)&(ts[2]<0);inn=(ss[2]<=-.00005)&(ss[3]<.014)&(ts[2]>0);use=ext|inn
                # Existing hidden-return stage handles enclosed source construction.
                # Spend this bounded corrective pass on actual exterior skin
                # penetration, not every mathematically hidden contact.
                if not ext.any():continue
                goal=np.where(ext,.00025,-.00025);seed=Y[use];shift=ts[1][use]*(goal[use]-ts[2][use])[:,None];tree=cKDTree(seed)
                tri=q[k][f[ids]];edges=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2);unit=float(np.clip(np.median(edges)*1.5,.003,.012));best=None;best_count=len(now[k]);best_ids=None
                for radius in (unit,unit*2,unit*3):
                    fields={}
                    for a,x in q.items():
                        if a in locked:continue
                        dist,ix=tree.query(x,k=min(10,len(seed)));dist=np.asarray(dist).reshape(len(x),-1);ix=np.asarray(ix).reshape(len(x),-1);w=np.maximum(0,1-dist/radius)**4*(1+4*np.minimum(dist/radius,1));delta=(shift[ix]*w[:,:,None]).sum(1)/np.maximum(w.sum(1)[:,None],1.)
                        if locktree is not None:
                            fade=np.clip(locktree.query(x)[0]/.002,0,1);delta*=((fade*fade)*(3-2*fade))[:,None]
                        if np.any(delta):fields[a]=delta
                    for factor in (.5,1.,1.5,2.):
                        trial={a:(q[a]+field*factor).astype(np.float32)for a,field in fields.items()}
                        maxmove=max((np.linalg.norm(x-q[a],axis=1).max(initial=0)for a,x in trial.items()),default=0.)
                        if maxmove>max(.002,unit*.8):continue
                        post=bad(k,trial.get(k,q[k]));
                        if post-now[k] or len(post)>=best_count:continue
                        new_counts={};safe=True
                        for a,x in trial.items():
                            ff=domains[a]['F'];old=q[a][ff];new=x[ff]
                            if a in S:
                                new_counts[a]=bad(a,x)
                                if new_counts[a]-now[a]:safe=False;break
                                m=np.flatnonzero(np.linalg.norm(x-q[a],axis=1)>1e-7)
                                sd=closest_surface(domains[a]['V'][m],S[a]);before=closest_surface(q[a][m],T[a]);after=closest_surface(x[m],T[a]);valid=(sd[2]>=-.00005)&(sd[3]<.014)&(after[3]<.035)
                                if np.any(valid&(after[2]<np.minimum(before[2],-.00008)-1e-6)):safe=False;break
                            na=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0]);nb=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0]);nz=np.linalg.norm(na,axis=1)>1e-12
                            if np.any(nz&(np.sum(na*nb,axis=1)<=0)) or _self_delta(old.astype(float),new.astype(float),ff):safe=False;break
                        if not safe:continue
                        for a,b in combinations(q,2):
                            if a not in trial and b not in trial:continue
                            fa,fb=domains[a]['F'],domains[b]['F']
                            if new_pairs(q[a][fa],q[b][fb],trial.get(a,q[a])[fa],trial.get(b,q[b])[fb]):safe=False;break
                        if not safe:continue
                        if any(np.linalg.norm(trial.get(a,q[a])[i]-trial.get(b,q[b])[j])>max(1e-7,np.linalg.norm(q[a][i]-q[b][j])+1e-7)for a,i,b,j in seams):continue
                        best=trial;best_ids=new_counts;best_count=len(post);best_move=maxmove
                    if best_count==0:break
                if best is not None:
                    report.append({'domain':str(k),'before':len(now[k]),'after':best_count,'max_mm':float(best_move*1000)});q.update(best);now.update(best_ids);improved=True
                    if progress:progress(f'Coherent native target patch {report[-1]["before"]} -> {best_count} contact faces ({best_move*1000:.2f} mm)')
        if not improved:break
    return q,report
