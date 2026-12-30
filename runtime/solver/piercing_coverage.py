"""Suppress only proven-covered components of optional native jewellery.

Geometry is never reshaped. The GLB import placeholder remains complete so
native graft can restore authored weights and part attributes. A separate plan
identifies the exact native triangles to suppress after the MDL round trip.
"""
import hashlib
import re
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from surface_distance import closest_surface


def is_body_hair_material(material):
    """Known native body-hair material roles, never garment _h materials."""
    name=str(material or "").replace(chr(92),"/").rsplit("/",1)[-1].casefold()
    return re.fullmatch(r"mt_c[0-9]{4}b(?:0001_(?:betterpube|bibopube)|[0-9]{4}_h)\.mtrl",name) is not None


def attached_body_hair(vertices, faces, skin):
    """Prove the named decorative surface has actual independent skin backing."""
    points=np.unique(np.asarray(vertices)[np.asarray(faces).ravel()],axis=0)
    if not len(points) or not len(skin):return False
    _,_,signed,distance,_=closest_surface(points,skin)
    return bool(np.min(distance)<=.003 and np.mean(distance<=.012)>=.75 and np.mean(signed>=-.003)>=.8)


def triangle_key(triangle):
    """Exact float32 position identity, independent of winding and corner order."""
    v=np.asarray(triangle,dtype='<f4').copy()
    v[v==0]=0  # Treat positive and negative zero as the same position.
    order=np.lexsort((v[:,2],v[:,1],v[:,0]))
    return hashlib.sha256(v[order].tobytes()).hexdigest()


def triangle_keys(triangles):
    return [triangle_key(tri) for tri in triangles]


def covered_components(vertices, faces, skin, garment_triangles, *, max_gap=.08):
    """Return fully covered connected jewellery components and diagnostics.

    The nearest skin points of an attachment provide outward ray origins.
    Require a strong majority of the locally closest attachment samples to
    encounter actual garment triangles in front of the skin. Separate welded
    components allow asymmetric clothing to retain an exposed counterpart.
    Ambiguous/no-hit sites are preserved. This is rest-pose geometric coverage,
    not texture-alpha or animated visibility.
    """
    import open3d as o3d
    v=np.asarray(vertices,dtype=np.float32); f=np.asarray(faces,dtype=np.int64)
    _,weld=np.unique(v,axis=0,return_inverse=True)
    welded=weld[f]
    edges=np.vstack([welded[:,:2],welded[:,1:]])
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(int(weld.max())+1,)*2)
    labels=connected_components(graph,directed=False)[1]
    face_labels=labels[welded[:,0]]
    cloth=np.ascontiguousarray(garment_triangles,dtype=np.float32)
    if not len(cloth):return [],[]
    scene=o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(cloth.reshape(-1,3)),o3d.core.Tensor(np.arange(len(cloth)*3,dtype=np.uint32).reshape(-1,3)))
    covered=[]; reports=[]
    for label in np.unique(face_labels):
        ids=np.flatnonzero(face_labels==label)
        points=np.unique(v[np.unique(f[ids])],axis=0)
        cp,n,_,distance,_=closest_surface(points,skin)
        # Work locally at the attachment, not the tip of a projecting charm.
        # A near-skin component can be flat; distant or ambiguous jewellery
        # is left alone rather than deleted by a long-range body ray.
        nearest=float(distance.min())
        anchor=distance<=min(.012,nearest+.0025)
        if not np.any(anchor):
            reports.append(dict(faces=len(ids),covered=False,reason='no local skin attachment'))
            continue
        origins=cp[anchor]+n[anchor]*.00005
        normals=n[anchor]
        rays=np.ascontiguousarray(np.column_stack((origins,normals)),dtype=np.float32)
        hit=scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        visible=np.isfinite(hit)&(hit>=0)&(hit<=max_gap)
        ratio=float(np.mean(visible))
        remove=ratio>=.8
        reports.append(dict(faces=len(ids),covered=bool(remove),attachment_samples=int(len(hit)),covered_fraction=ratio,
                            nearest_skin_mm=nearest*1000))
        if remove:covered.extend(ids.tolist())
    return sorted(covered),reports
