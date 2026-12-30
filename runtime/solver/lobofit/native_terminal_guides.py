"""Paired native terminal/branching anatomical controls represented by
surface-supported longitudinal frames, even when one rig has extra children.
The rule is independent of garment and race/gender identities."""
from dataclasses import dataclass
import numpy as np
from .native_anatomical_guides import _weights
from .rig import semantic_from_rig
from .reference.bone_projection import BonesID_dict,create_bone_localCoord
@dataclass(frozen=True)
class TerminalGuide:
 joint:str
 parent:str
 source:np.ndarray
 target:np.ndarray

def frame(points,surfaces,bone):
 parent=points.parents.get(bone)
 if parent not in points:return None
 axis=points[bone]-points[parent];length=np.linalg.norm(axis)
 if length<.004:return None
 axis/=length
 v=np.concatenate([r['V']for r in surfaces]);w=_weights(surfaces,bone);m=w>.05
 if m.sum()<40:return None
 v=v[m];w=w[m];p=(v-points[bone])@axis
 # Weighted quantiles, not the extremal individual mesh vertex.
 order=np.argsort(p);cdf=np.cumsum(w[order]);lo,hi=np.interp(np.array([.2,.8])*cdf[-1],cdf,p[order])
 a=p<=lo;b=p>=hi
 if a.sum()<6 or b.sum()<6:return None
 head=np.average(v[a],axis=0,weights=w[a]);tail=np.average(v[b],axis=0,weights=w[b])
 if np.linalg.norm(tail-head)<.004:return None
 return np.stack([head,tail])

def select(source,target,ss,ts,existing):
 used={g.joint for g in existing}
 out=[]
 for bone in sorted(source.keys()&target.keys()):
  if bone in used or bone.startswith(('j_te_','j_asi_d_')):continue
  try:sem=semantic_from_rig(bone,source.parents);other=semantic_from_rig(bone,target.parents)
  except ValueError:continue
  if sem!=other or not sem.endswith(('Hand','Foot')):continue
  # Only controls with no reliable single paired child; articulated ordinary
  # guides are already represented. Both supports must demonstrate mass.
  children=[c for c,p in source.parents.items()if p==bone and target.parents.get(c)==bone]
  if len(children)==1:continue
  a=frame(source,ss,bone);b=frame(target,ts,bone)
  if a is None or b is None:continue
  out.append(TerminalGuide(bone,sem,a,b))
 return out

def extend(body,surfaces,guides,side):
 B=body.Bones;w=body.LBS_weight.copy();new=[]
 for g in guides:
  parent=BonesID_dict[g.parent];h,t=getattr(g,side)
  x,y,z,L=create_bone_localCoord(h,t,B.lx_coord[parent],B.lz_coord[parent])
  B.headArray=np.vstack([B.headArray,h]);B.tailArray=np.vstack([B.tailArray,t]);B.lx_coord=np.vstack([B.lx_coord,x]);B.ly_coord=np.vstack([B.ly_coord,y]);B.lz_coord=np.vstack([B.lz_coord,z]);B.bone_s=np.vstack([B.bone_s,[[L]]]);B.numBones+=1
  ww=np.minimum(_weights(surfaces,g.joint),w[:,parent]);w[:,parent]-=ww;new.append(ww)
 if new:body.LBS_weight=np.column_stack([w,*new]).astype(np.float32)
 if not np.allclose(body.LBS_weight.sum(1),1,atol=1e-5):raise ValueError('Terminal guide lost mass')
 body.Bones_Jp=body.Bones_lx=body.Bones_ly=body.Bones_lz=body.Bones_ls=None
 body.mesh_h=body.KDTree=None
 return body
