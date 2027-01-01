"""Bilateral anatomy evidence for the shared body correspondence.

Mirror only selected native surfaces that actually support the reflected
point and surface normal. This augments anatomical controls, not garment
vertices, and retains original asymmetric anatomy where not certified.
"""
import numpy as np
from surface_distance import closest_surface

def rig_plane(points):
    pairs=[(np.asarray(v,float),np.asarray(points[k[:-2]+'_r'],float)) for k,v in points.items() if k.endswith('_l') and k[:-2]+'_r' in points]
    if len(pairs)<4:return None
    a,b=np.asarray(pairs).transpose(1,0,2)
    d=a-b;len0=np.linalg.norm(d,axis=1);good=len0>.02
    if good.sum()<4:return None
    a,b,d,len0=a[good],b[good],d[good],len0[good]
    normal=np.median(d/len0[:,None],axis=0)
    if np.linalg.norm(normal)<.7:return None
    normal/=np.linalg.norm(normal)
    midpoint=(a+b)/2;offset=float(np.median(midpoint@normal))
    # A meaningful shared rig mirror plane must agree with the real
    # bilateral joint positions, not assume world X or caller's race.
    if np.quantile(abs(midpoint@normal-offset),.9)>.006:return None
    return normal,offset

def reflect(x,plane):
    n,d=plane
    return x-2*(x@n-d)[:,None]*n

def project(x,plane):
    n,d=plane
    return x-(x@n-d)[:,None]*n

def is_symmetric_surface(points,tri,plane,tol):
    cp,n,_,dd,_=closest_surface(points,tri)
    reflected=reflect(cp,plane);rp,rn,_,dist,_=closest_surface(reflected,tri)
    mn=n-2*(n@plane[0])[:,None]*plane[0]
    agree=(mn*rn).sum(1)
    return (dist<tol)&(agree>.8)&(dd<.018)

def symmetric_controls(p,q,S,T,source_points,target_points,emit):
    sp,tp=rig_plane(source_points),rig_plane(target_points)
    if sp is None or tp is None:
        emit('No verified bilateral anatomy plane; original controls retained')
        return p,q
    sscale=np.ptp(np.asarray(S).reshape(-1,3),axis=0).max()
    tscale=np.ptp(np.asarray(T).reshape(-1,3),axis=0).max()
    st=getattr(sscale,'item',lambda:sscale)();tt=getattr(tscale,'item',lambda:tscale)()
    cert=is_symmetric_surface(p,S,sp,max(.0005,.0006*st))&is_symmetric_surface(q,T,tp,max(.0005,.0006*tt))
    pp=[p,reflect(p[cert],sp)];qq=[q,reflect(q[cert],tp)]
    # Exact plane controls from actual near-midline skin surfaces. Midline
    # correspondence cannot drift sideways on a truly symmetric body.
    central=cert&(np.abs(p@sp[0]-sp[1])<.002)
    ps=project(p[central],sp);qt=project(q[central],tp)
    keep=np.empty(0,dtype=bool)
    if len(ps):
        a,_,_,da,_=closest_surface(ps,S);b,_,_,db,_=closest_surface(qt,T)
        keep=(da<.003)&(db<.008)&(np.abs(a@sp[0]-sp[1])<.001)&(np.abs(b@tp[0]-tp[1])<.001)
        pp.append(project(a[keep],sp));qq.append(project(b[keep],tp))
    emit(f'Native bilateral correspondence: {cert.sum()}/{len(p)} reflected controls, {keep.sum()} actual central surface anchors')
    return np.vstack(pp).astype('f4'),np.vstack(qq).astype('f4')
