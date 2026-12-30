"""Restore source-authored compact structure from the accepted local-shape stage.

Geometry-only source component classification. Broad carriers retain their
fitted frame; compact details retain source similarities. No model labels.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from surface_distance import closest_surface
def comp(v,f):
 _,weld=np.unique(np.rint(v/1e-6),axis=0,return_inverse=True)
 ff=weld[f];edges=np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);edges.sort(1);g=sparse.coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(weld.max()+1,weld.max()+1)).tocsr()
 _,lab=connected_components(g);label=lab[weld];result=[]
 for i in np.unique(label):
  ix=np.flatnonzero(label==i);face=np.flatnonzero(label[f[:,0]]==i);e=edges[lab[edges[:,0]]==i];e,c=np.unique(e,axis=0,return_counts=True);boundary=(c==1).sum();result.append((ix,face,boundary,len(e)))
 return result
def sim(v,q):
 x=v-v.mean(0);y=q-q.mean(0);u,s,vt=np.linalg.svd(x.T@y);R=u@vt
 if np.linalg.det(R)<0:u[:,-1]*=-1;s[-1]*=-1;R=u@vt
 scale=s.sum()/max(np.sum(x*x),1e-20);pred=x@R*scale+q.mean(0);r=np.linalg.norm(pred-q,axis=1)
 return pred,scale,np.sqrt(np.mean(r*r))

def classify(V,F):
    cs=comp(V,F);rows=[]
    for ix,fi,be,ee in cs:
        x=V[ix];extent=np.linalg.norm(np.ptp(x,axis=0));ev=np.linalg.svd(x-x.mean(0),compute_uv=False)/np.sqrt(len(x));ratio=be/max(1,ee)
        rows.append(dict(ix=ix,fi=fi,boundary=ratio,extent=extent,ev=ev,center=x.mean(0)))
    # Compact predominantly closed structural assembly. Large connected
    # fabric shells, footwear construction, and body-supported sleeves do
    # not meet this source geometry criterion.
    structural=sum(len(r['ix'])for r in rows if r['extent']<.19 and r['boundary']<.07)>=.60*len(V) and max(r['extent']for r in rows)<.23
    return structural,rows
def robust_affine(X,Y,W):
    X=np.asarray(X,float);Y=np.asarray(Y,float);W=np.asarray(W,float);center=(X*W[:,None]).sum(0)/W.sum();yc=(Y*W[:,None]).sum(0)/W.sum();x=X-center;y=Y-yc
    weight=W.copy();A=np.eye(3)
    for k in range(6):
        A=np.linalg.solve(x.T@(x*weight[:,None])+np.eye(3)*1e-7,x.T@(y*weight[:,None]))
        u,s,vt=np.linalg.svd(A);s=np.clip(s,.40,3.5)
        if np.linalg.det(u@vt)<0:u[:,-1]*=-1
        A=(u*s)@vt
        t=yc-center@A;err=np.linalg.norm(X@A+t-Y,axis=1);cutoff=max(.0015,2.2*np.median(err));weight=W*np.minimum(1,cutoff/np.maximum(err,1e-9))
        yc=(Y*weight[:,None]).sum(0)/weight.sum();center=(X*weight[:,None]).sum(0)/weight.sum();x=X-center;y=Y-yc
    t=yc-center@A;err=np.linalg.norm(X@A+t-Y,axis=1)
    return A,t,float(np.median(err)),s
def propose(data,fitted,source_body,target_body):
    v,f=data["V"],data["F"];q=np.asarray(fitted)
    ok,cs=classify(v,f)
    if not ok:return q
    # A broad carrier is required for the accepted local structural rule.
    # Compact standalone assemblies will be seated by the shared host stage,
    # not by extrapolating an unrelated carrier.
    carrier=max(cs,key=lambda c:c["extent"])
    if carrier["extent"]<.055:return q
    ci=carrier["ix"];A,t,_,_=robust_affine(v[ci],q[ci],np.ones(len(ci)))
    candidate=q.copy()
    for c in cs:
        ix=c["ix"];x=v[ix];y=q[ix]
        broad=c["extent"]>.065 and c["ev"][-1]/max(c["ev"][0],1e-8)<.6
        if broad:
            pred=x@A+t;pred=pred-pred.mean(0)+y.mean(0)
        else:
            pred,_,_=sim(x,y);pc=x.mean(0)@A+t;cm=y.mean(0)
            diff=pc-cm;d=np.linalg.norm(diff);pred+=diff*np.clip(1-d/.018,0,1)
        ss=closest_surface(x,source_body)[2];before=closest_surface(y,target_body)[2]
        source_ext=ss>=-1e-5;prev=np.count_nonzero(source_ext&(before<-1e-5))
        for blend in (1,.75,.5,.25):
            z=y+(pred-y)*blend;td=closest_surface(z,target_body)[2]
            if np.count_nonzero(source_ext&(td<-1e-5))<=prev:
                candidate[ix]=z
                break
    return candidate.astype(np.float32)
