"""Preserve source-authored body omissions independently of garment fitting.

Only where a shared native UV chart is independently corroborated by actual
source geometry and skeletal roles can an omitted skin patch authorize a
native target cutaway. Unknown correspondences retain the target. Garment
positions, weights and native body vertex streams are never changed here.
"""
import numpy as np
from surface_distance import closest_surface
from scipy.spatial import cKDTree
from piercing_coverage import triangle_keys
from .production_spec import reference,excluded_anatomical_material
from .foot_pose import _sample_uv
from .rig import reduce_weights,landmarks
from .native_whole_body_follower import anatomical_overlap


def _skin(material):
    m=str(material).replace('\\','/').casefold()
    return not excluded_anatomical_material(m) and not any(x in m for x in ('pierc','pube','nail'))


def _weights(w):
    w=np.maximum(w,0);return w/np.maximum(w.sum(1,keepdims=True),1e-12)


def _uvtris(uv,faces):
    t=np.c_[uv,np.zeros(len(uv))][faces];valid=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-10
    return t[valid]


def _canonical(material):return str(material).replace('\\','/').casefold()


def body_faces(plan,name,faces):
    ids=(plan or {}).get('glb_faces',{}).get(name,[])
    if not ids:return faces
    idx=np.asarray(ids,int)
    if np.any(idx<0) or np.any(idx>=len(faces)):raise ValueError('Source cutaway references invalid body face')
    keep=np.ones(len(faces),bool);keep[idx]=False;return faces[keep]


def _project_source_chart(points,source_vertices,source_faces,uv,weights):
    q,_,_,dist,index=closest_surface(points,source_vertices[source_faces]);f=source_faces[index];tri=source_vertices[f]
    a,b,c=tri.transpose(1,0,2);e=b-a;j=c-a;r=q-a;ee=(e*e).sum(1);jj=(j*j).sum(1);ej=(e*j).sum(1);ed=(e*r).sum(1);jd=(j*r).sum(1);den=np.maximum(ee*jj-ej*ej,1e-30)
    u=(jj*ed-ej*jd)/den;v=(ee*jd-ej*ed)/den;ba=_weights(np.c_[1-u-v,u,v]);return q,dist,np.einsum('ni,nij->nj',ba,uv[f]),np.einsum('ni,nij->nj',ba,weights[f])


def plan(spec,original,target,graft,positions,foot_pose=None,correspondence=None,progress=None):
    rows={r['slot']:r for r in spec.get('slots',[]) if not r.get('temporary_support')}
    src_parents=landmarks(original).parents;tgt_parents=landmarks(target).parents
    source_cloth=np.vstack([original.data(n)['V'][original.data(n)['F']]for n in positions])
    target_cloth=np.vstack([p[original.data(n)['F']]for n,p in positions.items()])
    bary=np.vstack([np.eye(3),np.full((1,3),1/3)])
    reports=[];native=[];face_masks={}
    ctrl_source=np.asarray((correspondence or {}).get('source',[]),float);ctrl_target=np.asarray((correspondence or {}).get('target',[]),float)
    tree=cKDTree(ctrl_target) if ctrl_source.shape==ctrl_target.shape and ctrl_target.ndim==2 and ctrl_target.shape[1]==3 and len(ctrl_target)>=20 and np.isfinite(ctrl_source).all() and np.isfinite(ctrl_target).all() else None
    for slot,row in rows.items():
        src_names=[e['mesh']for e in graft.get('source_region_assignment',[])if e['assigned_slot']==slot]
        inserted=[e for e in graft.get('inserted',[])if e['slot']==slot]
        if not src_names or not inserted:continue
        rep={'slot':slot,'status':'no independently certified source coverage','suppressed_faces':0};reports.append(rep)
        if not isinstance(row.get('source'),dict) or not(row['source'].get('rbody')or row['source'].get('glb')):continue
        try:ref=reference(row,'source')
        except (ValueError,KeyError,FileNotFoundError):continue
        src=[original.data(n)for n in src_names];src=[d for d in src if _skin(d.get('material',''))and d.get('UV') is not None]
        if not src:continue
        mats={_canonical(d['material'])for d in src};records=[r for r in ref['mesh_records']if _canonical(r['material'])in mats and _skin(r['material'])]
        if not records:continue
        rf=np.concatenate([ref['F'][r['face_offset']:r['face_offset']+r['face_count']]for r in records]);cutaway=np.vstack([_uvtris(d['UV'],d['F'])for d in src]);
        if not len(rf)or not len(cutaway):continue
        # Actual original skin must independently match the chosen full-body
        # chart, anatomical weights and geometry. A heel pose is applied only
        # where already certified by the same native skin evidence.
        pose=foot_pose if slot=='Feet' else None
        def source_pose(v):return pose.transform(v,side="source") if pose is not None else v
        hits=[];errors=[];agreements=[]
        for d in src:
            q,dist=_sample_uv(d['UV'],ref['UV'],rf,ref['V']);w,_=_sample_uv(d['UV'],ref['UV'],rf,ref['W']);
            hits.extend(dist.tolist());errors.extend(np.linalg.norm(source_pose(q)-d['V'],axis=1).tolist())
            agreements.extend(anatomical_overlap(reduce_weights(_weights(w),ref['joint_names'],src_parents),reduce_weights(_weights(d['W']),d['joint_names'],src_parents)).tolist())
        # A garment may compress or sculpt its embedded body while
        # retaining the same chart. Require a close majority and independent
        # native weight corroboration, not a rigid all-surface match.
        p50,p80,p95=np.percentile(errors,[50,80,95]);role_match=float(np.mean(np.asarray(agreements)>.55))
        rep.update(source_chart_p95=float(np.percentile(hits,95)),source_geometry_p50_mm=float(p50*1000),source_geometry_p80_mm=float(p80*1000),source_geometry_p95_mm=float(p95*1000),source_role_match=role_match)
        if np.percentile(hits,95)>.00015 or p50>.004 or p80>.015 or p95>.035 or role_match<.90:continue
        rep.update(source_chart_p95=float(np.percentile(hits,95)),source_geometry_p95_mm=float(np.percentile(errors,95)*1000),status='source chart certified')
        centres=ref['UV'][rf].mean(1);omitted_source=closest_surface(np.c_[centres,np.zeros(len(centres))],cutaway)[3]>.0006
        rep['source_reference_omitted_faces']=int(omitted_source.sum());rep['source_reference_faces']=len(rf)
        if not omitted_source.any():
            rep['status']='source embedded body is complete on the certified chart';continue
        masks={};covered_keys=set();retained_chart=False;posed_ref=source_pose(ref["V"]);actual_skin=np.vstack([d["V"][d["F"]]for d in src])
        for item in inserted:
            n=item['name'];d=target.data(n);f=d['F'];mask=np.zeros(len(f),bool);masks[n]=mask
            if not _skin(d.get('material','')) or d.get('UV') is None:continue
            # First certify the target chart without using its material name.
            u=np.einsum('bi,fij->fbj',bary,d['UV'][f]).reshape(-1,2);w=np.einsum('bi,fij->fbj',bary,d['W'][f]).reshape(len(u),-1)
            mapped,uvd=_sample_uv(u,ref['UV'],rf,ref['V']);sw,_=_sample_uv(u,ref['UV'],rf,ref['W']);alignment=anatomical_overlap(reduce_weights(_weights(sw),ref['joint_names'],src_parents),reduce_weights(_weights(w),d['joint_names'],tgt_parents))
            valid=(uvd<.00015)&(alignment>.45);source_points=source_pose(mapped)
            if valid.mean()>=.80:
                omitted=closest_surface(np.c_[u,np.zeros(len(u))],cutaway)[3]>.0006
            elif pose is not None and pose.target_frames:
                # The independently certified normalized native pose relates
                # posed target and source foot coordinates without relying on
                # unrelated UV charts or distant whole-body RBF controls.
                tp=np.einsum('bi,fij->fbj',bary,d['V'][f]).reshape(-1,3)
                estimate=tp.copy()
                for sign,(a,b,scale) in pose.target_frames.items():
                    same=tp[:,0]*sign>0
                    estimate[same]=a+(tp[same]-b)/scale
                source_points,projection,suv,sw=_project_source_chart(estimate,posed_ref,rf,ref['UV'],ref['W'])
                alignment=anatomical_overlap(reduce_weights(_weights(sw),ref['joint_names'],src_parents),reduce_weights(_weights(w),d['joint_names'],tgt_parents))
                valid=(projection<.012)&(alignment>.55)
                if valid.mean()<.50:continue
                omitted=(closest_surface(np.c_[suv,np.zeros(len(suv))],cutaway)[3]>.001)&(closest_surface(source_points,actual_skin)[3]>max(.004,2*np.percentile(errors,95)))
            elif tree is not None:
                # Different UV lineages use the existing solver's certified
                # bidirectional native anatomy controls, not a race rule.
                # Require interior source absence by both chart and actual
                # geometric distance, leaving an uncertainty band at openings.
                tp=np.einsum('bi,fij->fbj',bary,d['V'][f]).reshape(-1,3)
                distance,index=tree.query(tp,k=min(8,len(ctrl_target)));weight=1/np.maximum(distance,.0005)**2;weight/=weight.sum(1,keepdims=True)
                estimate=np.einsum('ni,nij->nj',weight,ctrl_source[index]);source_points,projection,suv,sw=_project_source_chart(estimate,posed_ref,rf,ref['UV'],ref['W'])
                alignment=anatomical_overlap(reduce_weights(_weights(sw),ref['joint_names'],src_parents),reduce_weights(_weights(w),d['joint_names'],tgt_parents))
                valid=(distance[:,0]<.012)&(projection<.007)&(alignment>.55)
                if valid.mean()<.50:continue
                omitted=(closest_surface(np.c_[suv,np.zeros(len(suv))],cutaway)[3]>.001)&(closest_surface(source_points,actual_skin)[3]>max(.004,2*np.percentile(errors,95)))
            else:continue
            retained_chart|=bool(np.any(valid&~omitted))
            possible=np.flatnonzero((valid&omitted).reshape(-1,4).all(1))
            if not len(possible):continue
            # Confirm physical garment proximity at every corner/centre on
            # both authored source and target, never just on a texture chart.
            sample_ids=(possible[:,None]*4+np.arange(4)).ravel();src_points=source_points[sample_ids];tgt_points=np.einsum('bi,fij->fbj',bary,d['V'][f[possible]]).reshape(-1,3)
            sd=closest_surface(src_points,source_cloth)[3];td=closest_surface(tgt_points,target_cloth)[3]
            keep=((sd<.030)&(td<.030)).reshape(-1,4).all(1);mask[possible[keep]]=True
            covered_keys.update(triangle_keys(d['V'][f[mask]]))
        if not retained_chart:continue
        for item in inserted:
            n=item['name'];d=target.data(n);f=d['F'];mask=masks[n]
            # Exact co-located native skin/overlay copies (including nails)
            # must share the same certified cutaway. Never infer from a label.
            if covered_keys:mask|=np.asarray([k in covered_keys for k in triangle_keys(d['V'][f])],bool)
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            extras=target.js['nodes'][item['node']].get('extras')or{}
            face_masks[n]=ids.tolist();rep['suppressed_faces']+=len(ids)
            native.append(dict(kind='source_cutaway',slot=slot,native_mesh=int(item['target_xiv_mesh_index']),native_part=int(item['target_mesh'].rsplit('.',1)[1]),material=item['material'],attributes=sorted(k for k,v in extras.items()if v is True),output_mesh=n,triangle_keys=sorted(set(triangle_keys(d['V'][f[ids]]))),suppressed_faces=ids.tolist()))
        if rep['suppressed_faces']:
            rep['status']='source-authored partial body omission preserved'
            if progress:progress(f'{slot}: preserving {rep["suppressed_faces"]} source-authorized native body cutaway faces.')
    return dict(enabled=bool(native),policy='source-authored body omissions only, certified shared chart and garment proximity',slots=reports,glb_faces=face_masks,native_evidence=native)
