"""Visibility certificate on the actual retained source anatomy.

A cutaway creates an open surface, so nearest oriented distance to the
skin rim does not establish whether exterior fabric is behind the body.
For source-near target contact, certify the actual source outward ray
against retained source skin, independent of body/race/item labels.
"""
import numpy as np
import open3d as o3d
from surface_distance import closest_surface

def source_visibility(points,face_normals,reference,retained,max_ray=.025):
    """An exterior ray must face outward relative to native reference skin.
    A front-facing ray unobstructed by actual retained skin certifies
    source-visible fabric even when the nearest open-surface rim is signed
    negative. Hidden/authored body overlap remains unprotected by this rule.
    """
    _,refnorm,_,_,_=closest_surface(points,reference)
    signs=np.where(np.einsum('ij,ij->i',face_normals,refnorm)<0,-1.,1.)
    outward=face_normals*signs[:,None]
    agree=np.abs(np.einsum('ij,ij->i',outward,refnorm))
    scene=o3d.t.geometry.RaycastingScene()
    tris=np.asarray(retained,dtype='f4').reshape(-1,3)
    scene.add_triangles(o3d.core.Tensor(tris),o3d.core.Tensor(np.arange(len(tris),dtype='u4').reshape(-1,3)))
    ray=o3d.core.Tensor(np.c_[points+outward*.0001,outward].astype('f4'))
    hit=scene.cast_rays(ray)['t_hit'].numpy()
    return (agree>.2)&(hit>max_ray)
