import numpy as np
from surface_distance import crossings,closest_surface
from .contact_delta import new_pairs
def _self_delta(old,new,faces):
    changed=np.flatnonzero(np.any(old!=new,axis=(1,2)))
    if not len(changed):return set()
    def changed_pairs(tri):
        pairs=crossings(tri[changed],tri)
        if not len(pairs):return set()
        pairs[:,0]=changed[pairs[:,0]]
        pairs=np.sort(pairs,axis=1)
        common=(faces[pairs[:,0],:,None]==faces[pairs[:,1],None,:]).any(axis=(1,2))
        return set(map(tuple,pairs[~common].tolist()))
    after=changed_pairs(new)
    return after-changed_pairs(old) if after else set()
def check(before,after,faces,body):
    old=before[faces];new=after[faces]
    if new_pairs(old,body,new,body):return False
    moved=np.linalg.norm(after-before,axis=1)>1e-7
    if moved.any():
        old_s=closest_surface(before[moved],body)[2]
        new_s=closest_surface(after[moved],body)[2]
        if np.any(new_s<np.minimum(old_s,-1e-5)-1e-6):return False
    a,b,c=old.transpose(1,0,2);x,y,z=new.transpose(1,0,2)
    normals=np.cross(b-a,c-a);updated=np.cross(y-x,z-x)
    valid=np.linalg.norm(normals,axis=1)>1e-12
    if np.any(np.sum(normals[valid]*updated[valid],axis=1)<=0):return False
    return not _self_delta(before.astype(float)[faces],after.astype(float)[faces],faces)
