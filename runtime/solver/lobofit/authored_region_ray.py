"""Source-derived fixed anatomical support for LoBoFit.
The actual source skin determines bone-local axial position and angle;
the actual target skin determines the corresponding radial surface.
This term is a regional fitting constraint, never a standalone garment result.
"""
import sys
import numpy as np
import torch
from surface_distance import closest_surface
from .authored_region_weights import source_region_weights
from .reference.bone_projection import bone_related_cast_ray
from .reference.mesh_Geo import MeshHandling
from .reference.object_Handle import filter_ray_hits_withweight
from .reference.mesh_utils import np_feats_interpolation

class RegionRayAnchor:
    def __init__(self, source, faces, selected, source_body, target_body, *, tangential=False, hidden=None):
        v=np.asarray(source);f=np.asarray(faces);selected=np.asarray(selected)
        p=v[selected]
        q,sn,signed,gap,_=closest_surface(p,source_body.vertices[source_body.faces])
        w=source_region_weights(p,source_body).astype(np.float32);region=w.argmax(1)
        _,abk=source_body.verts_project_to_abk(torch.as_tensor(q,dtype=torch.float32))
        bone=torch.as_tensor(region[:,None],dtype=torch.long)
        so,sd=bone_related_cast_ray(abk,bone,*source_body.get_bones_information('cpu'))
        to,td=bone_related_cast_ray(abk,bone,*target_body.get_bones_information('cpu'))
        so=so.numpy();sd=sd.numpy();to=to.numpy();td=td.numpy()
        split,hit,normal,face,uv=MeshHandling(target_body.vertices,target_body.faces).ray_intersection_list(to,td)
        hw=np_feats_interpolation(face,uv,target_body.faces,target_body.LBS_weight)
        # Certify only the same dominant donor and target region. Transition
        # vertices with uncertain correspondence remain free for normal LoBoFit.
        owner=np.repeat(np.arange(len(p)),np.diff(split))
        hw=hw.copy();hw[hw.argmax(1)!=region[owner]]=0
        chosen,points,normals,_,_,_=filter_ray_hits_withweight(split,hit,normal,face,uv,hw,to,td,w,opposite_thresh=.1,wei_align_thresh=.1)
        source_radius=np.linalg.norm(q-so,axis=1)
        allowed=(signed>=0) if hidden is None else ((signed>=0)|np.asarray(hidden)[selected])
        take=(chosen>=0)&allowed&(gap<.02)&(source_radius>1e-4)
        if tangential:
            # Certify the source ray's own return. A bone ray through a
            # non-star-shaped region cannot safely identify its target patch
            # unless it reconstructs the actual original skin point.
            ss,sh,shn,sf,suv=MeshHandling(source_body.vertices,source_body.faces).ray_intersection_list(so,sd)
            sw=np_feats_interpolation(sf,suv,source_body.faces,source_body.LBS_weight)
            sr=np.repeat(np.arange(len(p)),np.diff(ss));sw=sw.copy();sw[sw.argmax(1)!=region[sr]]=0
            back,back_q,_,_,_,_=filter_ray_hits_withweight(ss,sh,shn,sf,suv,sw,so,sd,w,opposite_thresh=.1,wei_align_thresh=.1)
            replay_error=np.linalg.norm(back_q-q,axis=1)
            source_valid=(back>=0)&(replay_error<.0005)
            # A corresponding patch must also face broadly the same
            # bone-local direction. Leave genuinely changed anatomy free.
            A=source_body.Bones;B=target_body.Bones
            old=np.stack([A.lx_coord[region],A.ly_coord[region],A.lz_coord[region]],axis=2)
            new=np.stack([B.lx_coord[region],B.ly_coord[region],B.lz_coord[region]],axis=2)
            mapped=np.einsum('nij,nj->ni',new,np.einsum('nji,nj->ni',old,sn))
            aligned=np.einsum('ni,ni->n',mapped,normals)>.1
            print("[Region ray] roundtrip source",int(source_valid.sum()),"of",len(p),"roundtrip and normal-certified",int((take&source_valid&aligned).sum()),file=sys.stderr,flush=True)
            take &= source_valid&aligned
        rows=np.flatnonzero(take)
        radius=np.linalg.norm(points[rows]-to[rows],axis=1)
        ratio=radius/source_radius[rows]
        # Preserve source clearance relative to actual target girth.
        anchor=points[rows]+normals[rows]*(signed[rows]*ratio)[:,None]
        valid=np.isfinite(anchor).all(1)&np.isfinite(ratio)&(ratio>0)
        rows=rows[valid];anchor=anchor[valid];ratio=ratio[valid]
        ids=selected[rows]
        a,b,c=v[f].transpose(1,0,2);area=np.linalg.norm(np.cross(b-a,c-a),axis=1)/6
        mass=np.bincount(f.ravel(),weights=np.repeat(area,3),minlength=len(v))[ids]
        for r in np.unique(region[rows]):
            m=region[rows]==r;mass[m]/=max(mass[m].sum(),1e-12)
        self.ids=torch.as_tensor(ids,dtype=torch.long)
        self.anchor=torch.as_tensor(anchor,dtype=torch.float32)
        self.weight=torch.as_tensor(mass,dtype=torch.float32)
        self.region=region[rows]
        self.ratio=ratio
        self.source_gap=signed[rows]
        self.normals=torch.as_tensor(normals[rows],dtype=torch.float32)
        self.tangential=False
    def __call__(self,p):
        delta=p[self.ids]-self.anchor
        if self.tangential:
            delta=delta-(delta*self.normals).sum(1,keepdim=True)*self.normals
        return (self.weight*(delta*delta).sum(1)).sum()
