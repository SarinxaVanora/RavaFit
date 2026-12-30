"""Refine shared LoBoFit anatomical guides using verified native articulations.

The reference body collapses each hand/foot to one segment. Distinct native
digit joints shared by both real rigs provide better correspondence around
openings while keeping the same LoBoFit loss, geometry topology, and native
animation-weight export. This is a guide-domain refinement, not a second solver.
"""
from dataclasses import dataclass
import numpy as np
from .reference.bone_projection import BonesID_dict,create_bone_localCoord
from .rig import semantic_from_rig


@dataclass(frozen=True)
class Guide:
    joint: str
    child: str
    parent: str


def _weights(surfaces,bone):
    return np.concatenate([r['W'][:,r['joint_names'].index(bone)]
        if bone in r['joint_names'] else np.zeros(len(r['V'])) for r in surfaces])


def select(source_points,target_points,source_surfaces,target_surfaces,*,minimum=.004,min_witnesses=15,domains=('Hand','Foot')):
    """Return matched anatomical segments with evidence in both support meshes."""
    result=[]
    for bone in sorted(source_points.keys()&target_points.keys()):
        try:sem=semantic_from_rig(bone,source_points.parents)
        except ValueError:continue
        if not sem.endswith(domains):continue
        # Canonical palm / ankle already have a research segment.
        if bone.startswith(('j_te_','j_asi_d_')):continue
        children=[]
        for child in source_points:
            if source_points.parents.get(child)!=bone or target_points.parents.get(child)!=bone:continue
            try:child_sem=semantic_from_rig(child,source_points.parents)
            except ValueError:continue
            if child_sem==sem:children.append(child)
        if len(children)!=1:continue
        child=children[0]
        lengths=[np.linalg.norm(r[child]-r[bone])for r in (source_points,target_points)]
        if min(lengths)<minimum:continue
        weights=[_weights(r,bone)for r in (source_surfaces,target_surfaces)]
        if min(np.count_nonzero(w>.05)for w in weights)<min_witnesses:continue
        result.append(Guide(bone,child,sem))
    return tuple(result)


def extend(avatar,points,surfaces,guides):
    """Partition existing native influence mass and append the paired guide frames."""
    if not guides:return avatar
    B=avatar.Bones;w=avatar.LBS_weight.copy()
    if not np.array_equal(np.vstack([r['V']for r in surfaces]).astype(np.float32),avatar.vertices):
        raise ValueError('Native guide surface domain differs from body support')
    new=[]
    for guide in guides:
        joint,child,parent=guide.joint,guide.child,BonesID_dict[guide.parent]
        x,y,z,length=create_bone_localCoord(points[joint],points[child],B.lx_coord[parent],B.lz_coord[parent])
        if not np.isfinite(length)or length<1e-6:raise ValueError('Degenerate native guide')
        B.headArray=np.vstack([B.headArray,points[joint]])
        B.tailArray=np.vstack([B.tailArray,points[child]])
        B.lx_coord=np.vstack([B.lx_coord,x]);B.ly_coord=np.vstack([B.ly_coord,y]);B.lz_coord=np.vstack([B.lz_coord,z]);B.bone_s=np.vstack([B.bone_s,[[length]]]);B.numBones+=1
        # Body weights are already reduced to the parent research frame.
        # Move only exact corresponding mass; don't create any new weights.
        ww=np.minimum(_weights(surfaces,joint),w[:,parent]);w[:,parent]-=ww;new.append(ww)
    avatar.LBS_weight=np.column_stack([w,*new]).astype(np.float32)
    if not np.allclose(avatar.LBS_weight.sum(1),1,atol=1e-5):raise ValueError('Native guide lost weight mass')
    avatar.Bones_Jp=avatar.Bones_lx=avatar.Bones_ly=avatar.Bones_lz=avatar.Bones_ls=None
    avatar.mesh_h=avatar.KDTree=None
    return avatar
