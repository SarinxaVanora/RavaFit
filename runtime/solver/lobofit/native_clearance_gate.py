"""Source-relative native clearance. No blanket contact exemption."""
import numpy as np
from surface_distance import closest_surface,crossed_faces


def witnesses(source,positions,S,T):
    v=source['V'];f=source['F'];used=np.unique(f)
    old=set(crossed_faces(v[f],S).tolist());new=set(crossed_faces(positions[f],T).tolist())
    src=closest_surface(v[used],S);dst=closest_surface(positions[used],T)
    # Only source-certified near exterior skin establishes a signed-distance
    # witness on open and disconnected native skin exports. Every new exact
    # intersected face is still checked regardless of this near-skin window.
    valid=(src[2]>=-.00005)&(src[3]<.014)&(dst[3]<.035)
    new_inward=valid&(dst[2]<-.00008)
    result={'source_crossing_faces':len(old),'target_crossing_faces':len(new),
            'retained_crossing_faces':len(old&new),'new_crossing_faces':len(new-old),
            'new_inward_vertices':int(new_inward.sum()),'new_inward_vertices_raw':int(np.count_nonzero((src[2]>=-1e-5)&(dst[2]<-1e-5)))}
    # Counts alone are resolution-dependent and include intentionally hidden
    # construction. Measure physical extent of conversion-created contact,
    # using source-signed samples rather than treating a reference overlap as
    # actual uncovered skin. Preserve every exact crossing in the report.
    tri=positions[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    total=max(float(area.sum()),1e-12);extent=float(np.ptp(T.reshape(-1,3),axis=0).max());faces=np.asarray(sorted(new-old),int)
    result['garment_area_m2']=total;result['anatomy_extent_m']=extent
    if not (result['new_crossing_faces'] or result['new_inward_vertices']):return result
    ext_area=ret_area=0.;dep=np.empty(0);out=np.empty(0)
    if len(faces):
        bary=np.array([(i,j,5-i-j)for i in range(6)for j in range(6-i)],float)/5
        sv=np.einsum('bi,fij->fbj',bary,v[f[faces]]).reshape(-1,3);tv=np.einsum('bi,fij->fbj',bary,tri[faces]).reshape(-1,3)
        a=closest_surface(sv,S);b=closest_surface(tv,T)
        ext=(a[2]>=.00005)&(a[3]<.014)&(b[2]<-.00008);ret=(a[2]<-.00005)&(a[3]<.014)&(b[2]>.00008)
        ext_area=float((area[faces]*ext.reshape(-1,len(bary)).mean(1)).sum());ret_area=float((area[faces]*ret.reshape(-1,len(bary)).mean(1)).sum());dep=-b[2][ext];out=b[2][ret]
    if new_inward.any():
        mass=np.bincount(f.ravel(),weights=np.repeat(area/3,3),minlength=len(v));ext_area=max(ext_area,float(mass[used[new_inward]].sum()));dep=np.r_[dep,-dst[2][new_inward]]
    p95=lambda x:float(np.quantile(x,.95)) if len(x) else 0.
    result['contact_margin']={'garment_area_m2':total,'anatomy_extent_m':extent,'new_face_area_m2':float(area[faces].sum()),'exterior_contact_area_m2':ext_area,'exterior_contact_fraction':ext_area/total,'exterior_depth_p95_mm':p95(dep)*1000,'exterior_depth_max_mm':float(dep.max(initial=0))*1000,'hidden_return_area_m2':ret_area,'hidden_return_fraction':ret_area/total,'hidden_return_outside_p95_mm':p95(out)*1000,'hidden_return_outside_max_mm':float(out.max(initial=0))*1000}
    return result


def clearance_status(evidence):
    """Minor physical defects are review warnings, severe deformation fails.

    Relative affected area and actual distance, not triangle counts, are the
    user-facing margin. A large affected patch, a deep protrusion or missing
    measurement cannot be silently accepted. Structural integrity checks are
    independent and remain strict.
    """
    if not(evidence.get('new_crossing_faces')or evidence.get('new_inward_vertices')):return 'clear'
    m=evidence.get('contact_margin')
    if not m:return 'failed'
    extent=max(float(m['anatomy_extent_m']),.05)
    # Approximate real-world tolerances: thin local slivers may be reported
    # and exported, but a substantial area or deep body protrusion fails.
    # Scale distance to the actual anatomy, keeping sensible absolute bounds.
    minor_depth=max(1.5,min(5.,extent*6.0));deep=max(6.,min(12.,extent*18.0))
    broad=m['exterior_contact_fraction']>.012 and m['exterior_contact_area_m2']>.00008
    sizeable=m['exterior_contact_area_m2']>.001
    hard_exterior=(m['exterior_depth_max_mm']>deep or
                   ((broad or sizeable) and m['exterior_depth_p95_mm']>minor_depth) or
                   (m['exterior_contact_fraction']>.045 and m['exterior_contact_area_m2']>.0001 and m['exterior_depth_p95_mm']>.5))
    hard_return=(m['hidden_return_fraction']>.025 and m['hidden_return_area_m2']>.00015 and m['hidden_return_outside_p95_mm']>minor_depth) or (m['hidden_return_outside_max_mm']>max(12.,extent*25.) and m['hidden_return_area_m2']>.0001)
    return 'failed' if hard_exterior or hard_return else 'minor_warning'


def retained_peer_skin(export, peers, source_contains_body, fit_only, posed_terminal=False):
    """Only a source-authored replacement with no embedded body may use the
    certified paired skin actually retained by its outfit peers. Catalogue
    support is still measured for fit QA, but an absent hidden body is not
    silently reintroduced as a rendered collision surface. Fit-only garments
    continue to use reference clearance when the underlying body is unknown.
    """
    if source_contains_body or fit_only or posed_terminal:return None
    from .authored_driver import source_model_authority
    S=[];T=[]
    for row in peers:
        _,_,src,dst=source_model_authority(export,row,native=True)
        if src is not None and dst is not None and len(src) and len(dst):S.append(src);T.append(dst)
    return (np.vstack(S),np.vstack(T)) if S else None


def aggregate_clearance(evidences):
    """Reject cumulatively excessive imperfections across a complete output.
    Individual tolerable contacts are not a license for dozens of affected
    regions to add up to a major fit defect. Counts stay diagnostic rather
    than penalizing a highly tessellated asset.
    """
    rows=[e for e in evidences if e is not None]
    if not rows:return {'status':'not_measured'}
    area=max(sum(float(e.get('garment_area_m2',e.get('contact_margin',{}).get('garment_area_m2',0)))for e in rows),1e-12)
    ext=sum(e.get('contact_margin',{}).get('exterior_contact_area_m2',0)for e in rows)
    ret=sum(e.get('contact_margin',{}).get('hidden_return_area_m2',0)for e in rows)
    depth=max(e.get('contact_margin',{}).get('exterior_depth_p95_mm',0)for e in rows)
    rdepth=max(e.get('contact_margin',{}).get('hidden_return_outside_p95_mm',0)for e in rows)
    statuses=[clearance_status(e)for e in rows]
    severe=('failed' in statuses or ((ext>.002 or (ext/area>.007 and ext>.00015))and depth>.75) or (ret/area>.015 and ret>.00025 and rdepth>3.))
    return {'status':'failed' if severe else ('minor_warning' if 'minor_warning' in statuses else 'clear'),
        'affected_domains':sum(s!='clear'for s in statuses),'garment_area_m2':area,'exterior_contact_area_m2':ext,'exterior_contact_fraction':ext/area,'hidden_return_area_m2':ret,'hidden_return_fraction':ret/area,'source_relative_crossing_faces':sum(e.get('new_crossing_faces',0)for e in rows),'source_relative_inward_vertices':sum(e.get('new_inward_vertices',0)for e in rows)}
