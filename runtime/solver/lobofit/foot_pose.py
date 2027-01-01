"""Preserve an authored high-heel rest pose when the catalogue feet are flat.

The observed skin UV/bone correspondence supplies the deformation; the same
smooth field is applied to both references and every native target body stream.
Nothing is inferred from the shoe shape or from a failed solver result.
"""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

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
    def __init__(self, samples, displacement, ankle_y, target_frames=None, toe_frames=None):
        self.samples=np.asarray(samples,dtype=float)
        self.displacement=np.asarray(displacement,dtype=float)
        self.ankle_y=float(ankle_y)
        if (self.samples.shape!=self.displacement.shape or self.samples.ndim!=2
                or self.samples.shape[1]!=3 or not 32<=len(self.samples)<=2*MAX_CONTROLS_PER_FOOT
                or not np.isfinite(self.samples).all() or not np.isfinite(self.displacement).all()
                or not np.isfinite(self.ankle_y)
                or np.linalg.norm(self.displacement,axis=1).max(initial=0)>.20):
            raise ValueError("Invalid authored foot pose field")
        self.target_frames={}
        for row in target_frames or []:
            side=int(row["side"]);a=np.asarray(row["source_anchor"],float);b=np.asarray(row["target_anchor"],float);scale=np.asarray(row["scale"],float)
            if side not in (-1,1) or side in self.target_frames or any(x.shape!=(3,) or not np.isfinite(x).all() for x in (a,b,scale)) or np.any((scale<.2)|(scale>4.)):
                raise ValueError("Invalid normalized native foot frame")
            self.target_frames[side]=(a,b,scale)
        if self.target_frames and set(self.target_frames)!= {-1,1}:raise ValueError("Incomplete target foot frames")
        self.toe_frames={}
        for row in toe_frames or []:
            side=int(row["side"]);A=np.asarray(row["affine"],float);o=np.asarray(row["origin"],float);lo=float(row["start"]);hi=float(row["end"])
            if side not in self.target_frames or side in self.toe_frames or A.shape!=(4,3) or o.shape!=(3,) or not np.isfinite(A).all() or not np.isfinite(o).all() or not 0<hi-lo<.15:
                raise ValueError("Invalid distal native toe continuity field")
            self.toe_frames[side]=(A,o,lo,hi)
        self.fields={}
        for side in (-1,1):
            mask=self.samples[:,0]*side>0
            if not 16<=mask.sum()<=MAX_CONTROLS_PER_FOOT:
                raise ValueError("Foot pose needs separate left and right skin support")
            self.fields[side]=RBFInterpolator(self.samples[mask],self.displacement[mask],
                                               smoothing=SMOOTHING,kernel='thin_plate_spline')

    def transform(self, positions, side="target"):
        v=np.asarray(positions,dtype=float)
        if side=="target" and self.target_frames:
            q=v.copy()
            for sign,(a,b,scale) in self.target_frames.items():
                # The local pose must be the identity outside the certified
                # foot region, including neighbouring anatomical support.
                limit=b[1]+(self.ankle_y-a[1])*scale[1]
                mask=(v[:,0]*sign>0)&(v[:,1]<limit)
                if mask.any():
                    u=a+(v[mask]-b)/scale
                    q[mask]=b+(self.transform(u,side="source")-a)*scale
            for sign,(A,o,lo,hi) in self.toe_frames.items():
                a,b,scale=self.target_frames[sign]
                limit=b[1]+(self.ankle_y-a[1])*scale[1]
                mask=(v[:,0]*sign>0)&(v[:,2]>lo)&(v[:,1]<limit)
                if not mask.any():continue
                x=v[mask];fade=np.clip((x[:,2]-lo)/(hi-lo),0,1);fade=fade*fade*(3-2*fade)
                height=np.clip((limit-x[:,1])/(ANKLE_BAND*scale[1]),0,1)
                fade*=height*height*(3-2*height)
                affine=np.c_[x-o,np.ones(len(x))]@A
                q[mask]+=fade[:,None]*(affine-q[mask])
            return q
        dis=np.zeros_like(v)
        for side,field in self.fields.items():
            mask=(v[:,0]*side>0)&(v[:,1]<self.ankle_y)
            if mask.any():
                dis[mask]=field(v[mask])
        # Source ankle edge is proven unchanged; never move the connector
        # into a different pose at the boundary with the selected legs.
        t=np.clip((self.ankle_y-v[:,1])/ANKLE_BAND,0,1)
        t=t*t*(3-2*t)
        return v+t[:,None]*dis

    def linearize_target_toes(self,vertices):
        # A small distal region uses a locally affine approximation of the
        # certified deformation. A common map preserves the target's thin
        # skin/toe-overlay relationship, which nonlinear interpolation over
        # two differently tessellated layers can otherwise perturb.
        v=np.asarray(vertices,float)
        for sign in (-1,1):
            p=v[v[:,0]*sign>0];zmin,zmax=p[:,2].min(),p[:,2].max();span=zmax-zmin
            lo=zmax-span*.24;hi=zmax-span*.12
            points=p[p[:,2]>=lo]
            if len(points)<16:continue
            y=self.transform(points);o=points.mean(0)
            A=np.linalg.lstsq(np.c_[points-o,np.ones(len(points))],y,rcond=None)[0]
            if np.linalg.matrix_rank(A[:3])!=3 or np.linalg.det(A[:3])<=0:continue
            self.toe_frames[sign]=(A,o,lo,hi)

    def certify_native_terminal_region(self, target_path, anatomical_materials):
        """Certify the new target rest-pose field before any garment fitting.

        A continuous map may have a positive Jacobian yet introduce a
        transverse intersection on a coarsely tessellated native skin. If
        that happens at the already identified distal toe region, expand its
        common affine support over the actual witness, bounded by local
        native geometry. Hair never supplies an anatomical fit witness.
        Native GLB and MDL export still perform their independent checks.
        """
        from multi_primitive_glb import ProductionGLB
        from final_geometry_review import _nonadjacent
        from .production_spec import excluded_anatomical_material
        if not self.target_frames or not self.toe_frames or not target_path:
            return {"status":"not_required"}
        glb=ProductionGLB(target_path)
        material_set={str(m).replace(chr(92),"/").casefold() for m in anatomical_materials}
        meshes=[]
        for name in glb.mesh_names():
            d=glb.data(name);material=str(d.get("material","")).replace(chr(92),"/").casefold()
            if excluded_anatomical_material(material) or material not in material_set:continue
            v,F=d["V"],d["F"]
            meshes.append((v,F,set(map(tuple,_nonadjacent(v,F).tolist()))))
        if not meshes:return {"status":"native_skin_unavailable"}
        vertices=np.vstack([v for v,_,_ in meshes]);old_frames=dict(self.toe_frames);original=self.transform(vertices)
        edge_lengths=np.concatenate([np.linalg.norm(v[F[:,1]]-v[F[:,0]],axis=1) for v,F,_ in meshes])
        median_edge=float(np.median(edge_lengths[edge_lengths>1e-7]))
        def crossing_witness():
            hits=[];count=0
            for v,F,old in meshes:
                current=self.transform(v).astype('f4');pairs=set(map(tuple,_nonadjacent(current,F).tolist()))-old
                count+=len(pairs)
                if pairs:hits.append(v[F[np.unique(np.asarray(sorted(pairs)).ravel())]].reshape(-1,3))
            return count,(np.vstack(hits) if hits else np.empty((0,3)))
        initial,hits=crossing_witness()
        if not initial:return {"status":"native_skin_valid","introduced_pairs":0}
        # Expand the pre-existing terminal affine region only if an actual
        # skin witness demands it; source pose itself is never changed.
        try:
            for _ in range(3):
                frames=dict(self.toe_frames);self.toe_frames={}
                for sign,(A0,o0,lo0,hi0) in sorted(old_frames.items()):
                    witness=hits[hits[:,0]*sign>0];pts=vertices[vertices[:,0]*sign>0]
                    if not len(witness):
                        self.toe_frames[sign]=frames.get(sign,(A0,o0,lo0,hi0));continue
                    span=hi0-lo0
                    end=min(frames.get(sign,(A0,o0,lo0,hi0))[3],float(witness[:,2].min())-.12*span)
                    start=end-span
                    # Refuse a non-terminal defect. This is a toe-input
                    # interpolation certificate, not an arbitrary body fix.
                    if start<lo0-span*1.5 or len(pts[pts[:,2]>=start])<16:
                        raise ValueError("Native foot defect is outside the certified terminal region")
                    region=pts[pts[:,2]>=start];origin=region.mean(0)
                    basis=np.c_[region-origin,np.ones(len(region))]
                    A=np.linalg.lstsq(basis,self.transform(region),rcond=None)[0]
                    if np.linalg.det(A[:3])<=0:raise ValueError("Native terminal affine map would fold")
                    self.toe_frames[sign]=(A,origin,start,end)
                self.jacobian(vertices)
                deviation=float(np.linalg.norm(self.transform(vertices)-original,axis=1).max(initial=0))
                if deviation>median_edge+1e-6:raise ValueError("Native terminal field would exceed one native edge of deformation")
                count,hits=crossing_witness()
                if not count:return {"status":"native_skin_valid_expanded_terminal_region","prior_new_pairs":initial,"introduced_pairs":0,"maximum_input_difference_mm":deviation*1000}
            raise ValueError("Native terminal region still introduces self-crossings")
        except (ValueError,np.linalg.LinAlgError):
            self.toe_frames=old_frames
            raise

    def jacobian(self, positions, side="target"):
        v=np.asarray(positions,dtype=float)
        eps=1e-4
        jac=np.stack([(self.transform(v+b,side)-self.transform(v-b,side))/(2*eps)
                      for b in np.eye(3)*eps],axis=2)
        det=np.linalg.det(jac)
        singular=np.linalg.svd(jac,compute_uv=False)
        if (not np.isfinite(jac).all() or np.any(det<=.10)
                or np.any(singular[:,-1]<.20) or np.any(singular[:,0]>3.0)):
            raise ValueError("Authored foot pose would fold or excessively stretch target skin")
        return jac

    def report(self):
        d=dict(version=1,slot="Feet",samples=self.samples.tolist(),
                    displacement=self.displacement.tolist(),ankle_y=self.ankle_y)
        if self.target_frames:
            d.update(version=2,target_frames=[dict(side=s,source_anchor=a.tolist(),target_anchor=b.tolist(),scale=c.tolist())for s,(a,b,c) in sorted(self.target_frames.items())])
        if self.toe_frames:d["toe_frames"]=[dict(side=s,affine=A.tolist(),origin=o.tolist(),start=lo,end=hi) for s,(A,o,lo,hi) in sorted(self.toe_frames.items())]
        return d

    @classmethod
    def from_report(cls,row):
        if row.get("version") not in (1,2) or row.get("slot")!="Feet":
            raise ValueError("Unsupported native foot pose report")
        return cls(row["samples"],row["displacement"],row["ankle_y"],row.get("target_frames"),row.get("toe_frames"))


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


def _native_target_frames(source,target):
    """Use dimensions and actual independently weighted ankle/foot surfaces.

    Pure translation is not evidence for a new body chart. Both sides need
    real geometry and a close normalized surface with consistent foot bones.
    """
    from .production_spec import excluded_anatomical_material
    def anatomy(ref,side):
        names=ref['joint_names']
        columns=[i for i,n in enumerate(names) if n.startswith(("j_asi_c_","j_asi_d_","j_asi_e_","iv_asi_","ya_asi_"))]
        if not columns:return None
        v=ref['V'];mask=(v[:,0]*side>0)&(ref['W'][:,columns].sum(1)>.8)
        allowed=np.zeros(len(v),bool)
        for m in ref['mesh_records']:
            if not excluded_anatomical_material(m['material']):
                allowed[m['vertex_offset']:m['vertex_offset']+m['vertex_count']]=True
        p=v[mask&allowed]
        return p if len(p)>=64 else None
    frames=[]
    for side in (-1,1):
        s,t=anatomy(source,side),anatomy(target,side)
        if s is None or t is None:return None
        se,te=np.ptp(s,axis=0),np.ptp(t,axis=0)
        if np.min(se)<.01 or np.min(te)<.01:return None
        scale=te/se
        if np.any((scale<.2)|(scale>4.)) or np.max(np.abs(scale-1))<.10:return None
        def anchor(p,e):
            a=np.median(p[p[:,1]>=p[:,1].max()-max(.003,e[1]*.08)],axis=0)
            a[1]=p[:,1].max()
            return a
        a,b=anchor(s,se),anchor(t,te)
        normalized=a+(t-b)/scale
        # Both directions must have substantial anatomical proximity after
        # normalization; a similar bounding box alone cannot certify a foot.
        ds=cKDTree(s).query(normalized)[0];dt=cKDTree(normalized).query(s)[0]
        if max(np.percentile(ds,90),np.percentile(dt,90))>max(.018,se.max()*.16):return None
        frames.append(dict(side=side,source_anchor=a.tolist(),target_anchor=b.tolist(),scale=scale.tolist()))
    return frames


def detect(spec, original, body_meshes):
    """Only activate on independently proven same-chart heel pose.

    Normal flat footwear and uncertain UV lineage
    retain the existing LoBoFit route.  A detected pose which fails the
    smooth-field quality gate fails closed instead of fitting flat feet.
    """
    if spec.get("model_slot")!="Feet" or not body_meshes:
        return None,None
    row=next((r for r in spec["slots"] if r["slot"]=="Feet" and not r.get("temporary_support")),None)
    if row is None or not row["source"].get("rbody"):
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
    same_chart=False
    if target_recs:
        target_ids=np.unique(np.concatenate([target["F"][r["face_offset"]:r["face_offset"]+r["face_count"]].ravel() for r in target_recs]))
        same_chart=np.percentile(closest_surface(target["V"][target_ids],source["V"][faces])[3],95)<=.010
    frames=None
    if not same_chart:
        # Cross-chart rest shapes require a separately certified target
        # anatomical frame, not source world-space displacements.
        frames=_native_target_frames(source,target)
        if frames is None:return None,None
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
    pose=FootPose(samples[control_ids],displacement[control_ids],ankle,frames)
    if frames:pose.linearize_target_toes(target["V"])
    # Positive differential everywhere on both catalogue skins.  The
    # native mesh is checked again before export and at the byte-level graft.
    pose.jacobian(source["V"],side="source");pose.jacobian(target["V"])
    target_path=(spec.get("target_body_glbs") or {}).get("Feet") or spec.get("_native_foot_pose_target_glb")
    from .production_spec import anatomical_support_materials
    native_certification=pose.certify_native_terminal_region(target_path,anatomical_support_materials(target,"body"))
    evidence=dict(native_terminal_certificate=native_certification,source_vertices=len(neutral),uv_weight_match_fraction=float(valid.mean()),
                  max_pose_mm=float(magnitude.max()*1000),heldout_p95_mm=float(np.percentile(held,95)*1000),
                  heldout_max_mm=float(max(held)*1000),target_frame_mode="normalized_native" if frames else "same_chart")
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
