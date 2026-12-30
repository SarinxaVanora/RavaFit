"""Source-local restoration of the pre-curvature fit in proven layer inversions.

Port of the accepted local_quality_restore diagnostic: only source-certified
inner/outer relations with a strictly better earlier contact witness are
eligible. The surrounding correction is continuous in source coordinates.
"""
import numpy as np
from scipy.spatial import cKDTree
from surface_distance import crossings, closest_surface


def _audit(v,q,f,S,T):
    ss=closest_surface(v,S)[2];tt=closest_surface(q,T)[2]
    s=np.unique(crossings(v[f],S)[:,0]);t=np.unique(crossings(q[f],T)[:,0])
    return len(np.setdiff1d(t,s)),int(((ss>=-1e-5)&(tt<-1e-5)).sum())


def restore(domains, pre_curvature, curved, S,T, radius=.025):
    keys=list(domains);V=[domains[k]['V']for k in keys];F=[domains[k]['F']for k in keys]
    Q=[curved[k]for k in keys];R=[pre_curvature[k]for k in keys]
    inner=set();witness=[];report=[]
    for i in range(len(keys)):
        for j in range(i):
            if np.any(np.minimum(Q[i].max(0),Q[j].max(0))<np.maximum(Q[i].min(0),Q[j].min(0))):continue
            src=set(map(tuple,crossings(V[i][F[i]],V[j][F[j]])))
            now=set(map(tuple,crossings(Q[i][F[i]],Q[j][F[j]])))
            added=np.asarray(sorted(now-src),int).reshape(-1,2)
            if len(added)<max(12,len(src)*1.2):continue
            a=np.unique(F[i][added[:,0]]);b=np.unique(F[j][added[:,1]])
            sd=np.median(closest_surface(V[i][a],S)[2])-np.median(closest_surface(V[j][b],S)[2])
            if abs(sd)<.0015:continue
            prior=set(map(tuple,crossings(R[i][F[i]],R[j][F[j]])))
            if len(prior-src)>=len(now-src):continue
            inside=j if sd>0 else i
            old=_audit(V[inside],Q[inside],F[inside],S,T);new=_audit(V[inside],R[inside],F[inside],S,T)
            if new>old:continue
            inner.add(inside);witness.extend([V[i][a],V[j][b]])
            report.append({'inner':str(keys[inside]),'previous_new_pairs':len(now-src),'restored_new_pairs':len(prior-src),'body_before':old,'body_after':new})
    if not witness:return curved,report
    tree=cKDTree(np.vstack(witness));out={}
    for i,k in enumerate(keys):
        if i in inner:out[k]=R[i].copy();continue
        d=tree.query(V[i],k=1)[0];t=np.clip((2*radius-d)/radius,0,1);t=t*t*(3-2*t)
        out[k]=(Q[i]+t[:,None]*(R[i]-Q[i])).astype(np.float32)
    return out,report
