"""Body-only reverse angular envelope registration. Garment query points never affect constraints."""
import numpy as np
import open3d as o3d
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from .volumetric_registration import grid
# Helpers for exact native body ray queries.
def scene(tri):
    s=o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(tri.reshape(-1,3).astype('f4')),o3d.core.Tensor(np.arange(tri.size//3,dtype='u4').reshape(-1,3)));return s
def closest(s,p):
    r=s.compute_closest_points(o3d.core.Tensor(np.asarray(p,dtype='f4')))
    q=r['points'].numpy();n=r['primitive_normals'].numpy();d=p-q
    return np.einsum('ij,ij->i',d,n),np.linalg.norm(d,axis=1)
def ray(s,ori,d):
    r=s.cast_rays(o3d.core.Tensor(np.c_[ori,d].astype('f4')))
    t=r['t_hit'].numpy().astype(float);n=r['primitive_normals'].numpy()
    return t,np.einsum('ij,ij->i',d,n)
def deform(source,target,segments,controls,query,steps=12,emit=print):
    R=source.copy();T=target;ctl=controls.copy();Q=query.copy()
    ts=scene(T);P=T.mean(1);area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
    A,B=segments.transpose(1,0,2);E=B-A;a=P[:,None,:]-A[None,:,:];w=np.sum(a*E[None,:,:],axis=2)/np.sum(E*E,axis=1)[None,:]
    origins=A[None,:,:]+np.clip(w,0,1)[:,:,None]*E[None,:,:]
    vec=P[:,None,:]-origins;rad=np.linalg.norm(vec,axis=2);nearest=np.argsort(rad,axis=1)[:,:6]
    # Fix chart directions in the actual native target. Recompute proxy
    # exit after deformation; this is not nearest point pressure.
    chart=[]
    for j in range(nearest.shape[1]):
        i=nearest[:,j];o=origins[np.arange(len(P)),i];r=rad[np.arange(len(P)),i]
        d=(P-o)/np.maximum(r[:,None],1e-10)
        tt,tn=ray(ts,o,d);valid=(np.abs(tt-r)<.0005)&(tn>.1)&(r>.005)
        chart.append((o,r,d,tn,valid))
    def measure(rs):
        s,g=closest(rs,P)
        # Signed target protrusion on actual target body, area-weighted.
        excess=np.maximum(s-.002,0.);valid=(g<.075)
        return s,g,float(np.sum(area[valid]*excess[valid]**2)),float(area[(s>.005)&(g<.05)].sum())
    rs=scene(R);_,_,last,base=measure(rs);history=[dict(excess_m2=base,squared_excess=last)]
    for it in range(steps):
        s,g,_,_=measure(rs);protrude=(s>.002)&(g<.075)
        best=np.zeros(len(P));points=np.zeros_like(P);delta=np.zeros_like(P)
        for o,r,d,tn,valid in chart:
            rt,rn=ray(rs,o,d)
            take=valid&(rn>.1)&np.isfinite(rt)&(rt>.005)&(r-rt>.001)&(r-rt<.10)&protrude
            score=np.clip(rn,0,1)*np.clip(tn,0,1)*np.exp(-(r-rad.min(1))/.06);score[~take]=0
            upd=score>best;points[upd]=o[upd]+d[upd]*rt[upd,None];delta[upd]=P[upd]-points[upd];best[upd]=score[upd]
        u=best>0
        if not np.any(u):break
        pos=points[u];dy=delta[u];wu=area[u]*np.maximum(best[u],.2)
        # Protect already agreeing actual source-reference surface and
        # controls. Relative data mass per local support volume avoids
        # ignoring a small protrusion simply because arms cover more area.
        rp=R.mean(1);ra=np.linalg.norm(np.cross(R[:,1]-R[:,0],R[:,2]-R[:,0]),axis=1)/2
        d0,g0=closest(ts,rp);dq,gq=closest(ts,ctl)
        near=cKDTree(pos).query(rp)[0];near_c=cKDTree(pos).query(ctl)[0]
        keep=(g0<.003)&(near<.13);ck=(gq<.004)&(near_c<.13)
        fixed=rp[keep];fw=ra[keep]*.65
        cp=ctl[ck];cw=np.full(len(cp),.2*wu.sum()/max(len(cp),1))
        # Make all observations scale independent; smoothness per active
        # control mass. Use local B-spline field with Lipschitz line search.
        n=len(pos);nf=len(fixed);nc=len(cp);nr=R.size//3
        P0=np.vstack([pos,fixed,cp,R.reshape(-1,3),ctl])
        Bm,D,D2,bound,evaluate=grid(P0,.032,return_evaluator=True)
        obs=Bm[:n+nf+nc];ws=np.r_[wu,fw,cw];ws/=ws.sum()
        desired=np.vstack([dy,np.zeros((nf+nc,3))])
        mass=ws.sum()/Bm.shape[1]
        reg=mass*(.01*sparse.eye(Bm.shape[1])+.12*(D.T@D)+.45*(D2.T@D2))
        coeff=spsolve((obs.T@obs.multiply(ws[:,None])+reg).tocsc(),obs.T@(desired*ws[:,None]))
        lip=bound(coeff);scale=min(1,.65/max(lip,1e-12));disp=Bm@coeff
        k=n+nf+nc
        qdisp=evaluate(Q,coeff)
        accepted=False
        for _ in range(5):
            v=P0+disp*scale
            rc=v[k:k+nr].reshape(R.shape);cc=v[k+nr:k+nr+len(ctl)];qc=Q+qdisp*scale
            rsc=scene(rc);_,_,m,ars=measure(rsc)
            if m<last*(1-1e-4):
                R,ctl,Q,rs,last=rc,cc,qc,rsc,m
                history.append(dict(excess_m2=ars,squared_excess=m,chart_observations=n,max_displacement_mm=float(np.linalg.norm(disp*scale,axis=1).max()*1000),lip=float(lip*scale)))
                emit(str(history[-1]));accepted=True;break
            scale*=.5
        if not accepted:break
        # Convergence is measured on the entire native body, never a race,
        # item or body name. Keep the verified minimum registration, then
        # spend additional steps only when gross body volume still differs.
        if it>=4 and ars<=.01*area.sum() and np.sqrt(last/max(area.sum(),1e-12))<=.0015:
            break
    return R,ctl,Q,history
