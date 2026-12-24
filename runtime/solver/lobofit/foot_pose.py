"""Preserve an authored high-heel rest pose when the catalogue feet are flat.

The observed skin UV/bone correspondence supplies the deformation; the same
smooth field is applied to both references and every native target body stream.
Nothing is inferred from the shoe shape or from a failed solver result.
"""
import numpy as np
from scipy.interpolate import RBFInterpolator

from surface_distance import closest_surface
from .production_spec import reference

SMOOTHING = 1e-5
ANKLE_BAND = .010
MAX_CONTROLS_PER_FOOT = 1000


def _sample_uv(points, uv, faces, values):
    tri = uv[faces]
    a,b,c = tri.transpose(1,0,2)
    cross=lambda p,q:p[:,0]*q[:,1]-p[:,1]*q[:,0]
    valid=np.abs(cross(b-a,c-a))>1e-10
    ids=np.flatnonzero(valid)
    if not len(ids):
        raise ValueError("No usable foot skin UV triangles")
    t=tri[ids]
    q,_,_,dist,index=closest_surface(np.c_[points,np.zeros(len(points))],
                                      np.concatenate([t,np.zeros((*t.shape[:2],1))],axis=2))
    a,b,c=tri[ids[index]].transpose(1,0,2)
    delta=q[:,:2]-a
    den=cross(b-a,c-a)
    u,v=cross(delta,c-a)/den,cross(b-a,delta)/den
    bary=np.c_[1-u-v,u,v]
    return np.einsum('ni,nij->nj',bary,values[faces[ids[index]]]),dist


class FootPose:
    def __init__(self, samples, displacement, ankle_y):
        self.samples=np.asarray(samples,dtype=float)
        self.displacement=np.asarray(displacement,dtype=float)
        self.ankle_y=float(ankle_y)
        if (self.samples.shape!=self.displacement.shape or self.samples.ndim!=2
                or self.samples.shape[1]!=3 or not 32<=len(self.samples)<=2*MAX_CONTROLS_PER_FOOT
                or not np.isfinite(self.samples).all() or not np.isfinite(self.displacement).all()
                or not np.isfinite(self.ankle_y)
                or np.linalg.norm(self.displacement,axis=1).max(initial=0)>.20):
            raise ValueError("Invalid authored foot pose field")
        self.fields={}
        for side in (-1,1):
            mask=self.samples[:,0]*side>0
            if not 16<=mask.sum()<=MAX_CONTROLS_PER_FOOT:
                raise ValueError("Foot pose needs separate left and right skin support")
            self.fields[side]=RBFInterpolator(self.samples[mask],self.displacement[mask],
                                               smoothing=SMOOTHING,kernel='thin_plate_spline')

    def transform(self, positions):
        v=np.asarray(positions,dtype=float)
        dis=np.zeros_like(v)
        for side,field in self.fields.items():
            mask=v[:,0]*side>0
            if mask.any():
                dis[mask]=field(v[mask])
        # Source ankle edge is proven unchanged; never move the connector
        # into a different pose at the boundary with the selected legs.
        t=np.clip((self.ankle_y-v[:,1])/ANKLE_BAND,0,1)
        t=t*t*(3-2*t)
        return v+t[:,None]*dis

    def jacobian(self, positions):
        v=np.asarray(positions,dtype=float)
        eps=1e-4
        jac=np.stack([(self.transform(v+b)-self.transform(v-b))/(2*eps)
                      for b in np.eye(3)*eps],axis=2)
        det=np.linalg.det(jac)
        singular=np.linalg.svd(jac,compute_uv=False)
        if (not np.isfinite(jac).all() or np.any(det<=.10)
                or np.any(singular[:,-1]<.20) or np.any(singular[:,0]>3.0)):
            raise ValueError("Authored foot pose would fold or excessively stretch target skin")
        return jac

    def report(self):
        return dict(version=1,slot="Feet",samples=self.samples.tolist(),
                    displacement=self.displacement.tolist(),ankle_y=self.ankle_y)

    @classmethod
    def from_report(cls,row):
        if row.get("version")!=1 or row.get("slot")!="Feet":
            raise ValueError("Unsupported native foot pose report")
        return cls(row["samples"],row["displacement"],row["ankle_y"])


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)


def transform_normal(jac, normal):
    return _unit(np.linalg.solve(jac.transpose(0,2,1),np.asarray(normal,dtype=float)[...,None])[...,0])


def transform_direction(jac, direction):
    return _unit(np.einsum('nij,nj->ni',jac,np.asarray(direction,dtype=float)))


def _controls(points,limit):
    """Deterministic spatial coverage; cap dense authored meshes on CPU."""
    if len(points)<=limit:
        return np.arange(len(points))
    ids=np.empty(limit,dtype=np.int64)
    remaining=np.full(len(points),np.inf)
    current=0
    for i in range(limit):
        ids[i]=current
        remaining=np.minimum(remaining,np.sum((points-points[current])**2,axis=1))
        remaining[ids[:i+1]]=-1
        current=int(np.argmax(remaining))
    return np.sort(ids)


def detect(spec, original, body_meshes):
    """Only activate on independently proven same-race, same-chart heel pose.

    Normal flat footwear, uncertain UV lineage, and cross-race conversions
    retain the existing LoBoFit route.  A detected pose which fails the
    smooth-field quality gate fails closed instead of fitting flat feet.
    """
    if spec.get("model_slot")!="Feet" or not body_meshes or spec.get("race_skeleton_retarget"):
        return None,None
    row=next((r for r in spec["slots"] if r["slot"]=="Feet" and not r.get("temporary_support")),None)
    if row is None or row.get("source_race_code")!=row.get("target_race_code") or not row["source"].get("rbody"):
        return None,None
    source=reference(row,"source")
    target=reference(row,"target")
    materials=set(row["source"].get("support_materials",[]))
    candidates=[]
    for name in body_meshes:
        mesh=original.data(name)
        if mesh.get("UV") is not None and mesh["material"] in materials:
            candidates.append(mesh)
    if len(candidates)!=1:
        return None,None
    authored=candidates[0]
    recs=[r for r in source["mesh_records"] if r["material"]==authored["material"]]
    if not recs or len(authored["V"])<64:
        return None,None
    faces=np.concatenate([source["F"][r["face_offset"]:r["face_offset"]+r["face_count"]] for r in recs])
    neutral,uv_distance=_sample_uv(authored["UV"],source["UV"],faces,source["V"])
    # Bone weights independently corroborate the texture chart identity.
    joints=sorted({j for i,j in enumerate(authored["joint_names"]) if np.any(authored["W"][:,i]>.01)})
    if any(j not in source["joint_names"] for j in joints) or not joints:
        return None,None
    if any(not j.startswith(("j_asi_c_","j_asi_d_","j_asi_e_","iv_asi_")) for j in joints):
        return None,None
    actual_w=np.stack([authored["W"][:,authored["joint_names"].index(j)] for j in joints],axis=1)
    source_w=np.stack([source["W"][:,source["joint_names"].index(j)] for j in joints],axis=1)
    match_w,_=_sample_uv(authored["UV"],source["UV"],faces,source_w)
    valid=(uv_distance<.0001)&(np.max(np.abs(actual_w-match_w),axis=1)<.10)
    if valid.mean()<.95 or np.percentile(uv_distance,99)>.0001:
        return None,None
    delta=authored["V"]-neutral
    # Forward toes flex down and back in high heels; the upper ankle stays
    # attached to the same rest position.  Do not mistake a body size change
    # or a different model's UV island for a footwear pose.
    magnitude=np.linalg.norm(delta,axis=1)
    ankle=float(neutral[:,1].max())
    upper=neutral[:,1]>ankle-ANKLE_BAND
    front=neutral[:,2]>np.percentile(neutral[:,2],75)
    if (np.percentile(magnitude,95)<.040 or upper.sum()<12
            or np.percentile(magnitude[upper],95)>.003
            or np.median(delta[front,1])>-.020 or np.median(delta[front,2])>-.020):
        return None,None
    target_recs=[r for r in target["mesh_records"] if r["material"]==authored["material"]]
    if not target_recs:
        return None,None
    target_ids=np.unique(np.concatenate([target["F"][r["face_offset"]:r["face_offset"]+r["face_count"]].ravel() for r in target_recs]))
    if np.percentile(closest_surface(target["V"][target_ids],source["V"][faces])[3],95)>.010:
        return None,None
    # Deduplicate neutral UV seam positions and require equal authored pose
    # there.  A deterministic held-out sample tests smooth interpolation.
    _,inv=np.unique(np.round(neutral,6),axis=0,return_inverse=True)
    samples=np.zeros((inv.max()+1,3)); displacement=np.zeros_like(samples)
    count=np.bincount(inv)
    np.add.at(samples,inv,neutral);np.add.at(displacement,inv,delta)
    samples/=count[:,None];displacement/=count[:,None]
    if np.max(np.linalg.norm(displacement[inv]-delta,axis=1))>.0001:
        raise ValueError("Authored heeled foot has inconsistent UV seam deformation")
    held=[];control_ids=[]
    for side in (-1,1):
        ids=np.flatnonzero(samples[:,0]*side>0)
        x,y=samples[ids],displacement[ids]
        train=np.arange(len(x))%5!=0
        if train.sum()<16 or (~train).sum()<4:
            raise ValueError("Insufficient authored heeled-foot correspondence")
        ix=_controls(x[train],MAX_CONTROLS_PER_FOOT)
        f=RBFInterpolator(x[train][ix],y[train][ix],smoothing=SMOOTHING,kernel='thin_plate_spline')
        held.extend(np.linalg.norm(f(x[~train])-y[~train],axis=1))
        control_ids.extend(ids[_controls(x,MAX_CONTROLS_PER_FOOT)])
    if np.percentile(held,95)>.001 or max(held)>.003:
        raise ValueError("Authored foot pose is not reliably reconstructable")
    control_ids=np.sort(control_ids)
    pose=FootPose(samples[control_ids],displacement[control_ids],ankle)
    # Positive differential everywhere on both catalogue skins.  The
    # native mesh is checked again before export and at the byte-level graft.
    pose.jacobian(source["V"]);pose.jacobian(target["V"])
    evidence=dict(source_vertices=len(neutral),uv_weight_match_fraction=float(valid.mean()),
                  max_pose_mm=float(magnitude.max()*1000),heldout_p95_mm=float(np.percentile(held,95)*1000),
                  heldout_max_mm=float(max(held)*1000))
    return pose,evidence


def pose_glb(source_path,output_path,pose):
    from multi_primitive_glb import ProductionGLB,mesh_domains
    from final_geometry_review import _nonadjacent
    glb=ProductionGLB(source_path)
    seen=set(); evidence={}
    for name in glb.mesh_names():
        original=glb.data(name)
        v=original["V"]
        transformed=pose.transform(v).astype('f4')
        jac=pose.jacobian(v)
        unchanged=np.max(np.abs(jac-np.eye(3)),axis=(1,2))<1e-8
        old_pairs=_nonadjacent(v,original["F"])
        new_pairs=_nonadjacent(transformed,original["F"])
        if set(map(tuple,new_pairs.tolist()))-set(map(tuple,old_pairs.tolist())):
            raise ValueError(f"Authored foot pose introduced native skin self-crossings on {name}")
        _,domains,_=mesh_domains(glb,name)
        normals=transform_normal(jac,original["N"]) if original.get("N") is not None else None
        if normals is not None:normals[unchanged]=original["N"][unchanged]
        for domain in domains:
            sl=slice(domain.start,domain.start+domain.count)
            for index,values in ((domain.position_accessor,transformed[sl]),
                                 (domain.normal_accessor,normals[sl] if domain.normal_accessor is not None else None)):
                if index is None or index in seen:continue
                glb.write_accessor(index,values)
                if index==domain.position_accessor:
                    glb.js["accessors"][index]["min"]=values.min(0).tolist()
                    glb.js["accessors"][index]["max"]=values.max(0).tolist()
                seen.add(index)
            index=domain.tangent_accessor
            if index is not None and index not in seen:
                tangent=glb.accessor(index)
                update=~unchanged[sl]
                tangent[update,:3]=transform_direction(jac[sl][update],tangent[update,:3])
                glb.write_accessor(index,tangent)
                seen.add(index)
        evidence[name]=dict(vertices=len(v),triangles=len(original["F"]),new_self_crossings=0)
    glb.save(output_path)
    return evidence
