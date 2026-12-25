"""Immutable target pose surface; reuse broad bounds."""
import numpy as np
import surface_distance as sd
class PoseSurface:
    def __init__(self,tri):
        self.packed=np.ascontiguousarray(tri,dtype=np.float64).tobytes()
        a=np.frombuffer(self.packed,dtype=np.float64).reshape(-1,3,3)
        self.tri=a
        self.low=a.reshape(-1,3).min(0);self.high=a.reshape(-1,3).max(0)
        self.face_low=a.min(1)-1e-9;self.face_high=a.max(1)+1e-9
    def __array__(self,dtype=None,copy=None):
        a=np.asarray(self.tri,dtype=dtype)
        return a.copy() if copy else a
    def __getitem__(self,key):return self.tri[key]
    def __len__(self):return len(self.tri)
def crossed_faces(a,b):
    if not isinstance(b,PoseSurface):return sd.crossed_faces(a,b)
    a=np.asarray(a,dtype=np.float64)
    if not len(a) or (a.reshape(-1,3).max(0)<b.low).any() or (b.high<a.reshape(-1,3).min(0)).any():return np.empty(0,dtype=np.int64)
    normals=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    length=np.linalg.norm(normals,axis=1)
    if not length.any():raise ValueError("Surface contains no usable triangles.")
    normals/=np.where(length>0,length,1)[:,None]
    return sd._crossed_faces(a,normals,*sd._refit_index(b.packed),b.face_low,b.face_high)
def changed_hits(before,after,body,known):
    changed=np.any(before!=after,axis=(1,2));ids=np.flatnonzero(changed)
    known=np.asarray(known,dtype=int)
    if not len(ids):return known
    hit=crossed_faces(after[ids],body)
    return np.unique(np.r_[known[~changed[known]],ids[hit]]).astype(int)
