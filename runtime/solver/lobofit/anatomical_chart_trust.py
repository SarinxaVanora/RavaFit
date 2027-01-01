"""Preserve physically verified source-material chart coordinates in the fit.
A source-visible near-skin facet which begins in the correct native target
region should not drift into another region to satisfy an unrelated term.
No garment identity, race, or named anatomy participates.
"""
import numpy as np
from scipy import sparse
from surface_distance import closest_surface

def build(V,F,PV,PQ,source_probe,seed_probe,sample_face,sample_bary,registered_body_tri,SN,TN):
    scale=float(np.clip(np.ptp(TN.reshape(-1,3),axis=0)[1]/1.65,.45,1.8))
    eligible=np.flatnonzero((source_probe[2]>=-.00005)&(source_probe[3]<.012)&(seed_probe[2]>=-.00005)&(seed_probe[3]<.016*scale))
    if not len(eligible):return sparse.csr_matrix((0,len(V))),np.empty((0,3)),np.empty(0),4*scale,8*scale
    reg=closest_surface(PQ[eligible],registered_body_tri)
    agree=np.einsum('ij,ij->i',seed_probe[1][eligible],reg[1])
    valid=(reg[2]>=-.001*scale)&(reg[3]<.016*scale)&(agree>.25)
    idx=eligible[valid]
    if not len(idx):return sparse.csr_matrix((0,len(V))),np.empty((0,3)),np.empty(0),4*scale,8*scale
    # Smooth confidence from physical skin agreement; prefer closest
    # source-supported fabric. Use one most confident quadrature row per
    # source facet, so tessellation sampling doesn't multiply authority.
    weight=np.clip((agree[valid]-.25)/.5,0,1)*np.clip((.012-source_probe[3][idx])/.006,0,1)
    rank=np.lexsort((-weight,sample_face[idx]));idx=idx[rank];weight=weight[rank]
    _,first=np.unique(sample_face[idx],return_index=True);idx=idx[first];weight=weight[first]
    tri=F[sample_face[idx]];bar=sample_bary[idx]
    area=np.linalg.norm(np.cross(V[tri[:,1]]-V[tri[:,0]],V[tri[:,2]]-V[tri[:,0]]),axis=1)/2
    weight*=np.clip(area/max(np.median(area),1e-12),.2,3)
    P=sparse.csr_matrix((bar.ravel(),(np.repeat(np.arange(len(idx)),3),tri.ravel())),shape=(len(idx),len(V)))
    return P,seed_probe[1][idx].astype(float),weight*6,4*scale,8*scale

def loss(d,n,w,rt,rn):
    normal=np.einsum('ij,ij->i',d,n);t=d-normal[:,None]*n
    length=np.linalg.norm(t,axis=1)
    texcess=np.maximum(length-rt,0);nexcess=np.maximum(np.abs(normal)-rn,0)
    val=np.sum(w*(texcess**2+nexcess**2))
    grad=2*w[:,None]*(texcess[:,None]*t/np.maximum(length[:,None],1e-12)+nexcess[:,None]*np.sign(normal[:,None])*n)
    return val,grad
