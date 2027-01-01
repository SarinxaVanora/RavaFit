"""Use a ray's proven actual anatomical chart, never conflicting proxies."""
import numpy as np
from surface_distance import closest_surface

def ray_authority(V,Q,F,fi,bary,sp,sn,tp,tn,ri,dist,
                  S,T,body_anchor,body_normal,body_weight,ratio,emit):
    # Native true surface chart attached to an actual source sample.
    pos=np.einsum('bi,bij->bj',bary,V[F[fi]])
    mapped=np.einsum('bi,bij->bj',bary,Q[F[fi]])
    anchor=np.einsum('bi,bij->bj',bary,body_anchor[F[fi]])
    local_normal=np.einsum('bi,bij->bj',bary,body_normal[F[fi]])
    local_normal/=np.maximum(np.linalg.norm(local_normal,axis=1,keepdims=True),1e-12)
    confidence=np.einsum('bi,bi->b',bary,body_weight[F[fi]])
    origin=tp[ri].copy();normal=tn[ri].copy()
    # Strong original material correspondence is required. This excludes
    # arbitrary nearest points selected after the fit or a race label.
    real_s=closest_surface(pos,S)
    real_a=closest_surface(anchor,T)
    base=closest_surface(mapped,T)
    agreement=np.sum(real_a[1]*local_normal,axis=1)
    # Original source ray must actually start on the same physical patch as
    # the native source garment attachment. Native hidden surfaces and open
    # source returns cannot certify an exterior chart.
    source_from_ray=np.linalg.norm(real_s[0]-sp[ri],axis=1)
    cert=(confidence>.8)&(real_s[2]>=-.00005)&(real_s[3]<.025)&(real_a[3]<.015)&(real_a[2]>=-.0001)&(agreement>.65)
    # The target anchor's true body point is the ray origin. Compare charts
    # in tangent space, so a normal-distance difference alone is not a
    # reason to discard a valid broad body constraint.
    off=real_a[0]-origin
    tang=off-(off*normal).sum(1)[:,None]*normal
    opposite=(real_a[1]*normal).sum(1)<.35
    wrong=(np.linalg.norm(tang,axis=1)>.012)|opposite|(source_from_ray>np.maximum(.012,2*real_s[3]))
    use=cert&wrong
    origin[use]=real_a[0][use]
    normal[use]=real_a[1][use]
    emit(f'Coverage chart authority: {int(use.sum())} contradictory broad rays re-anchored to native material correspondences')
    goal=np.maximum(dist*ratio,.00015)
    # The original ray may have traversed another body region. With a
    # certified attachment its source-relative signed offset, not that
    # unrelated ray length, is the material coordinate. The local native
    # registered anchor already incorporates the actual anatomical scale.
    goal[use]=np.maximum(real_a[2][use],.00015)
    return origin,normal,use,goal

def source_visible_rays(source_skin,sp,sn,ri,distance,emit):
    import open3d as o3d
    # A garment coverage ray cannot go through a different skin surface.
    # Trace against exact retained source anatomy, not a nearest sphere.
    # Exclude only an actual intervening source skin intersection; ignore
    # the nominal origin and floating-point duplicate hits.
    tris=np.asarray(source_skin,dtype=np.float32)
    scene=o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(tris.reshape(-1,3)),
                        o3d.core.Tensor(np.arange(tris.size//3).reshape(-1,3).astype('u4')))
    hits=scene.list_intersections(o3d.core.Tensor(np.c_[sp+sn*.00008,sn].astype('f4')))
    r=hits['ray_ids'].numpy();d=hits['t_hit'].numpy()+.00008
    first=np.full(len(sp),np.inf)
    valid=d>.0008
    np.minimum.at(first,r[valid],d[valid])
    keep=first[ri]>=distance-.0005
    emit(f'Native source visibility: {int((~keep).sum())} coverage witnesses blocked by intervening source skin')
    return keep
