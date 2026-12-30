"""Continuous source-support anatomical influence field."""
import numpy as np
from surface_distance import closest_surface

def source_region_weights(vertices, body):
    tris=body.vertices[body.faces]
    q,_,_,_,idx=closest_surface(vertices,tris)
    a,b,c=tris[idx].transpose(1,0,2)
    u=b-a; w=c-a; p=q-a
    uu=(u*u).sum(1); uw=(u*w).sum(1); ww=(w*w).sum(1)
    pu=(p*u).sum(1); pw=(p*w).sum(1)
    det=uu*ww-uw*uw
    j=np.divide(ww*pu-uw*pw,det,out=np.zeros_like(det),where=det>1e-20)
    k=np.divide(uu*pw-uw*pu,det,out=np.zeros_like(det),where=det>1e-20)
    bc=np.clip(np.stack([1-j-k,j,k],1),0,1);bc/=bc.sum(1,keepdims=True)
    weights=np.einsum('ni,nij->nj',bc,body.LBS_weight[body.faces[idx]])
    weights=np.maximum(weights,0)
    return weights/np.maximum(weights.sum(1,keepdims=True),1e-12)
