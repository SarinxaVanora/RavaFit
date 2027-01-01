"""Physical source skin visibility evidence for the signed native gate.

Nearest orientation on a disconnected/open skin rim is not proof that the
original material was underneath skin. Check a real outward material ray.
Return visible, hidden, or uncertain without inventing a closed body volume.
"""
import numpy as np
import open3d as o3d

class SourceRetainedVisibility:
    def __init__(self,skin):
        tri=np.asarray(skin,dtype='f4').reshape(-1,3)
        self.scene=o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(tri),o3d.core.Tensor(np.arange(len(tri),dtype='u4').reshape(-1,3)))
    def classify(self,points,face_normals,skin_normals):
        n=np.asarray(face_normals,float)
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
        dot=np.einsum('ij,ij->i',n,skin_normals)
        outward=n*np.where(dot<0,-1.,1.)[:,None]
        ray=o3d.core.Tensor(np.c_[points+outward*.00002,outward].astype('f4'))
        hit=self.scene.cast_rays(ray)['t_hit'].numpy()
        aligned=np.abs(dot)>.2
        visible=aligned&~np.isfinite(hit)
        hidden=aligned&np.isfinite(hit)&(hit>.00002)&(hit<.025)
        return visible,hidden
