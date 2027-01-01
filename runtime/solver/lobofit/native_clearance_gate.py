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
    # Actual source visibility resolves negative nearest-edge signs on
    # open source skin. Do not turn ambiguity into permission to clip.
    retained_visibility=None;target_visibility=None
    def classify(points,normals,skin_normals,target=False):
        nonlocal retained_visibility,target_visibility
        from .source_retained_visibility import SourceRetainedVisibility
        if target:
            if target_visibility is None:target_visibility=SourceRetainedVisibility(T)
            return target_visibility.classify(points,normals,skin_normals)
        if retained_visibility is None:retained_visibility=SourceRetainedVisibility(S)
        return retained_visibility.classify(points,normals,skin_normals)
    ambiguous=(src[2]<-.00005)&(src[3]<.035)&(dst[2]<-.00008)&(dst[3]<.035)
    cutaway_vertices=0
    possible=new_inward|ambiguous
    if possible.any():
        n=np.zeros_like(v,dtype=float);tri0=v[f];fn=np.cross(tri0[:,1]-tri0[:,0],tri0[:,2]-tri0[:,0])
        tn=np.zeros_like(positions,dtype=float);tri1=positions[f];tfn=np.cross(tri1[:,1]-tri1[:,0],tri1[:,2]-tri1[:,0])
        for col in range(3):np.add.at(n,f[:,col],fn);np.add.at(tn,f[:,col],tfn)
        ix=np.flatnonzero(possible)
        tv,th=classify(positions[used[ix]],tn[used[ix]],dst[1][ix],target=True)
        # A real unobstructed outward target ray contradicts a nearest
        # negative rim sign. Keep uncertain ordinary exterior negatives
        # conservatively; newly recognized source-cutaway samples require
        # an actual target occluder.
        new_inward[ix[tv]]=False
        ai=ix[ambiguous[ix]]
        if len(ai):
            vis,_=classify(v[used[ai]],n[used[ai]],src[1][ai])
            hidden=th[ambiguous[ix]]
            ids=ai[vis&hidden];new_inward[ids]=True;cutaway_vertices=len(ids)
    result={'source_crossing_faces':len(old),'target_crossing_faces':len(new),
            'retained_crossing_faces':len(old&new),'new_crossing_faces':len(new-old),
            'new_inward_vertices':int(new_inward.sum()),'source_visible_cutaway_vertices':int(cutaway_vertices),'new_inward_vertices_raw':int(np.count_nonzero((src[2]>=-1e-5)&(dst[2]<-1e-5)))}
    # Counts alone are resolution-dependent and include intentionally hidden
    # construction. Measure physical extent of conversion-created contact,
    # using source-signed samples rather than treating a reference overlap as
    # actual uncovered skin. Preserve every exact crossing in the report.
    tri=positions[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    total=max(float(area.sum()),1e-12);extent=float(np.ptp(T.reshape(-1,3),axis=0).max());faces=np.asarray(sorted(new-old),int)
    result['garment_area_m2']=total;result['anatomy_extent_m']=extent
    if not (result['new_crossing_faces'] or result['new_inward_vertices']):return result
    # Measure the affected surface itself, including fully inward faces
    # incident on certified inward vertices. Do not assign a whole third of
    # a large triangle just because one of its corners is slightly inside.
    inward=np.zeros(len(v),bool);inward[used[new_inward]]=True
    affected=np.union1d(faces,np.flatnonzero(inward[f].any(axis=1)))
    # Equal-area interior quadrature (25 subtriangle centroids), so a fine
    # mesh and a coarse mesh represent the same physical patch. Vertex
    # witnesses still contribute to maximum penetration, never to area.
    n=5
    bary=np.array([(i+1/3,j+1/3,n-i-j-2/3)for i in range(n)for j in range(n-i)]+
                  [(i+2/3,j+2/3,n-i-j-4/3)for i in range(n-1)for j in range(n-1-i)],float)/n
    ext_area=ret_area=uncertain_area=false_sign_area=0.;dep=[];out=[];dw=[];ow=[]
    for ids in np.array_split(affected,max(1,(len(affected)+1023)//1024)):
        if not len(ids):continue
        sv=np.einsum('bi,fij->fbj',bary,v[f[ids]]).reshape(-1,3)
        tv=np.einsum('bi,fij->fbj',bary,tri[ids]).reshape(-1,3)
        a=closest_surface(sv,S);b=closest_surface(tv,T)
        ext=(a[2]>=-.00005)&(a[3]<.014)&(b[2]<-.00008)
        neg=(a[2]<-.00005)&(a[3]<.014)
        possible_return=neg&(b[2]>.00008)
        need_classify=neg&((b[2]>.00008)|(b[2]<-.00008))
        ret=np.zeros(len(sv),bool);uncertain=np.zeros(len(sv),bool);false_sign=np.zeros(len(sv),bool)
        target_visible=np.zeros(len(sv),bool);target_hidden=np.zeros(len(sv),bool)
        check=ext|need_classify
        if check.any():
            tt=tri[ids];tfn=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]);tfn=np.repeat(tfn,len(bary),axis=0)
            ix=np.flatnonzero(check);target_visible[ix],target_hidden[ix]=classify(tv[ix],tfn[ix],b[1][ix],target=True)
        ext&=~target_visible
        if need_classify.any():
            tri0=v[f[ids]];fn=np.cross(tri0[:,1]-tri0[:,0],tri0[:,2]-tri0[:,0]);fn=np.repeat(fn,len(bary),axis=0)
            ix=np.flatnonzero(need_classify);vis,hidden=classify(sv[ix],fn[ix],a[1][ix])
            ret[ix]=hidden&target_visible[ix]&(b[2][ix]>.00008)
            ext[ix]|=vis&target_hidden[ix]&(b[2][ix]<-.00008)
            false_sign[ix]=vis&(b[2][ix]>.00008)
            uncertain[ix]=(~(vis|hidden)|(~target_visible[ix]&~target_hidden[ix]))&possible_return[ix]
        mass=np.repeat(area[ids]/len(bary),len(bary))
        ext_area+=float(mass[ext].sum());ret_area+=float(mass[ret].sum())
        uncertain_area+=float(mass[uncertain].sum());false_sign_area+=float(mass[false_sign].sum())
        dep.append(-b[2][ext]);out.append(b[2][ret]);dw.append(mass[ext]);ow.append(mass[ret])
    dep=np.concatenate(dep)if dep else np.empty(0);out=np.concatenate(out)if out else np.empty(0)
    dw=np.concatenate(dw)if dw else np.empty(0);ow=np.concatenate(ow)if ow else np.empty(0)
    def p95(values,weights):
        if not len(values)or not weights.sum():return 0.
        order=np.argsort(values);acc=np.cumsum(weights[order])
        return float(values[order[min(len(order)-1,np.searchsorted(acc,.95*acc[-1]))]])
    max_depth=max(float(dep.max(initial=0)),float((-dst[2][new_inward]).max(initial=0)))
    result['contact_margin']={'garment_area_m2':total,'anatomy_extent_m':extent,'new_face_area_m2':float(area[faces].sum()),'exterior_contact_area_m2':ext_area,'exterior_contact_fraction':ext_area/total,'exterior_depth_p95_mm':p95(dep,dw)*1000,'exterior_depth_max_mm':max_depth*1000,'hidden_return_area_m2':ret_area,'hidden_return_fraction':ret_area/total,'hidden_return_outside_p95_mm':p95(out,ow)*1000,'hidden_return_outside_max_mm':float(out.max(initial=0))*1000,'source_hidden_uncertain_area_m2':uncertain_area,'source_visible_negative_sign_area_m2':false_sign_area}
    return result


DOMAIN_MARGIN_FRACTION=.03
OUTFIT_MARGIN_FRACTION=.02
DOMAIN_SHALLOW_FRACTION=.06
OUTFIT_SHALLOW_FRACTION=.04


def _limits(extent):
    """Distances scale with the measured local anatomical support, with
    absolute bounds so a large body cannot license deep penetration."""
    return {'minor_exterior_fraction':DOMAIN_MARGIN_FRACTION,
            'outfit_exterior_fraction':OUTFIT_MARGIN_FRACTION,
            'shallow_exterior_fraction':DOMAIN_SHALLOW_FRACTION,
            'outfit_shallow_fraction':OUTFIT_SHALLOW_FRACTION,
            'shallow_depth_mm':max(.5,min(1.5,extent*1.5)),
            'minor_depth_mm':max(1.5,min(6.,extent*6.)),
            'maximum_depth_mm':max(6.,min(12.,extent*18.)),
            'meaningful_area_m2':max(.000008,min(.0001,extent**2*.00008)),
            'domain_large_area_m2':max(.00025,min(.002,extent**2*.002)),
            'outfit_large_area_m2':max(.0004,min(.004,extent**2*.003125))}


def _valid_measurement(evidence,contacts):
    """No contact budget may turn absent or invalid measurements into a pass."""
    try:
        area=float(evidence['garment_area_m2']);extent=float(evidence.get('anatomy_extent_m',evidence.get('contact_margin',{}).get('anatomy_extent_m',0.)))
        if not np.isfinite([area,extent]).all()or area<=0 or extent<=0:return None
        if not contacts:return area,extent,None
        m=evidence['contact_margin']
        keys=('garment_area_m2','anatomy_extent_m','exterior_contact_area_m2','exterior_contact_fraction','exterior_depth_p95_mm','exterior_depth_max_mm',
              'hidden_return_area_m2','hidden_return_fraction','hidden_return_outside_p95_mm','hidden_return_outside_max_mm')
        data={k:float(m[k])for k in keys}
        if not np.isfinite(list(data.values())).all()or min(data.values())<0:return None
        if not np.isclose(area,data['garment_area_m2'],rtol=1e-6,atol=1e-12)or not np.isclose(extent,data['anatomy_extent_m'],rtol=1e-6,atol=1e-12):return None
        for prefix in ('exterior_contact','hidden_return'):
            fraction=data[prefix+'_area_m2']/area
            if fraction>1+1e-8 or not np.isclose(fraction,data[prefix+'_fraction'],rtol=1e-6,atol=1e-9):return None
        for prefix in ('exterior_depth','hidden_return_outside'):
            if data[prefix+'_p95_mm']>data[prefix+'_max_mm']+1e-6:return None
        return area,extent,data
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):
        return None


def clearance_decision(evidence):
    """A bounded physical margin, not a blanket exemption for crossings."""
    try:
        counts=[float(evidence[k])for k in ('new_crossing_faces','new_inward_vertices')]
        if not np.isfinite(counts).all()or any(n<0 or not n.is_integer()for n in counts):raise ValueError
    except (KeyError,TypeError,ValueError,OverflowError):return {'status':'failed','reason':'missing or invalid contact witnesses'}
    contacts=any(counts)
    measured=_valid_measurement(evidence,contacts)
    if measured is None:return {'status':'failed','reason':'missing or invalid physical clearance measurement'}
    area,extent,m=measured;limits=_limits(extent)
    if not contacts:return {'status':'clear','reason':'no new source-relative contact','limits':limits}
    ext=m['exterior_contact_area_m2'];fraction=ext/area;depth=m['exterior_depth_p95_mm'];shallow=limits['shallow_depth_mm']
    ret=m['hidden_return_area_m2'];rdepth=m['hidden_return_outside_p95_mm']
    if m['exterior_depth_max_mm']>limits['maximum_depth_mm']:
        reason='deep exterior penetration'
    elif ext>limits['meaningful_area_m2'] and (
        (fraction>DOMAIN_MARGIN_FRACTION and depth>shallow)or
        (fraction>DOMAIN_SHALLOW_FRACTION and depth>shallow/3)or
        (ext>limits['domain_large_area_m2']and depth>limits['minor_depth_mm'])):
        reason='substantial exterior surface contact'
    elif ((ret/area>.025 and ret>.00015 and rdepth>limits['minor_depth_mm'])or
          (m['hidden_return_outside_max_mm']>max(12.,extent*25.)and ret>.0001)):
        reason='substantial source-hidden geometry returned outside'
    else:
        return {'status':'minor_warning','reason':'contacts within bounded physical margin','limits':limits}
    return {'status':'failed','reason':reason,'limits':limits}


def clearance_status(evidence):
    return clearance_decision(evidence)['status']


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
    """Sum physical affected area across domains, not witness counts.
    Domain depth failures stay fatal, and a large accumulated patch cannot
    pass merely because it was split into many individually small meshes."""
    evidences=list(evidences);rows=[e for e in evidences if e is not None]
    if not rows:return {'status':'not_measured'}
    decisions=[clearance_decision(e)for e in rows]
    for decision in decisions:
        if decision['status']=='failed' and decision['reason'].startswith('missing or invalid'):
            return dict(decision)
    measurements=[_valid_measurement(e,any(e.get(k)for k in ('new_crossing_faces','new_inward_vertices')))for e in rows]
    if any(m is None for m in measurements):
        return {'status':'failed','reason':'missing or invalid physical clearance measurement'}
    area=sum(m[0]for m in measurements);extent=max(m[1]for m in measurements);limits=_limits(extent)
    ext=ret=meaningful=shallow=deep_contact=0.;rdepth=0.
    for _,local_extent,m in measurements:
        if m is None:continue
        a=m['exterior_contact_area_m2'];depth=m['exterior_depth_p95_mm'];threshold=_limits(local_extent)['shallow_depth_mm']
        ext+=a;ret+=m['hidden_return_area_m2'];rdepth=max(rdepth,m['hidden_return_outside_p95_mm'])
        if depth>threshold:meaningful+=a
        if depth>max(2.5,threshold*1.8):deep_contact+=a
        if depth>threshold/3:shallow+=a
    statuses=[d['status']for d in decisions]
    if 'failed'in statuses:reason=next(d['reason']for d in decisions if d['status']=='failed')
    elif meaningful>limits['meaningful_area_m2']and (meaningful/area>OUTFIT_MARGIN_FRACTION or deep_contact>limits['outfit_large_area_m2']):
        reason='cumulative exterior surface contact'
    elif shallow>limits['meaningful_area_m2']and (shallow/area>OUTFIT_SHALLOW_FRACTION or deep_contact>2*limits['outfit_large_area_m2']):
        reason='cumulative shallow exterior surface contact'
    elif ret/area>.015 and ret>.00025 and rdepth>max(1.5,min(5.,extent*4.)):
        reason='cumulative source-hidden geometry returned outside'
    else:reason=None
    return {'status':'failed'if reason else ('minor_warning'if 'minor_warning'in statuses else 'clear'),
        'reason':reason or ('contacts within bounded physical margin'if 'minor_warning'in statuses else 'no new source-relative contact'),
        'limits':limits,'affected_domains':sum(s!='clear'for s in statuses),'unmeasured_domains':len(evidences)-len(rows),
        'garment_area_m2':area,'anatomy_extent_m':extent,'exterior_contact_area_m2':ext,'exterior_contact_fraction':ext/area,
        'meaningful_exterior_contact_fraction':meaningful/area,'deep_exterior_contact_fraction':deep_contact/area,'shallow_exterior_contact_fraction':shallow/area,
        'hidden_return_area_m2':ret,'hidden_return_fraction':ret/area,
        'source_relative_crossing_faces':sum(e.get('new_crossing_faces',0)for e in rows),'source_relative_inward_vertices':sum(e.get('new_inward_vertices',0)for e in rows)}

def clearance_preview_allowed(decision, requested):
    """An opt-in preview only relaxes a measured geometric quality outcome.

    The original decision remains failed in reports. Missing data, invalid
    witnesses, structural/format/weight errors are never previewable.
    """
    return (requested is True and decision.get("status")=="failed"
            and decision.get("reason") in {
                "deep exterior penetration", "substantial exterior surface contact",
                "substantial source-hidden geometry returned outside",
                "cumulative exterior surface contact", "cumulative shallow exterior surface contact",
                "cumulative source-hidden geometry returned outside"})

# End-user export tolerance, separate from the strict regression/quality
# benchmark above. Count measured physical surface area, not triangles.
EXPORT_MARGIN_FRACTION=.10

def export_clearance_decision(evidence):
    strict=clearance_decision(evidence)
    if strict["status"]!="failed" or not clearance_preview_allowed(strict,True):
        return strict
    m=_valid_measurement(evidence,True)
    if m is None or m[2] is None:
        return strict
    area,_,data=m
    # Sum the two independently measured affected surface areas (a
    # conservative bound where they overlap). Both must remain measurable.
    affected=(data["exterior_contact_area_m2"]+data["hidden_return_area_m2"])/area
    if affected<=EXPORT_MARGIN_FRACTION+1e-9:
        return dict(strict,status="tolerated_warning",
                    reason="measured clearance defects within 10% export margin",
                    strict_decision=strict,affected_fraction=affected,
                    export_margin_fraction=EXPORT_MARGIN_FRACTION)
    return dict(strict,affected_fraction=affected,export_margin_fraction=EXPORT_MARGIN_FRACTION)


def export_aggregate_clearance(evidences):
    evidences=list(evidences)
    strict=aggregate_clearance(evidences)
    if strict["status"]!="failed" or not clearance_preview_allowed(strict,True):
        return strict
    # A missing measurement or a domain outside its budget must not be
    # diluted by adding many clean domains.
    decisions=[export_clearance_decision(e) for e in evidences if e is not None]
    if len(decisions)!=len(evidences) or not decisions or any(d["status"]=="failed" for d in decisions):
        return strict
    affected=(strict["exterior_contact_area_m2"]+strict["hidden_return_area_m2"])/strict["garment_area_m2"]
    if affected<=EXPORT_MARGIN_FRACTION+1e-9:
        return dict(strict,status="tolerated_warning",
                    reason="whole outfit measured clearance defects within 10% export margin",
                    strict_decision=strict,affected_fraction=affected,
                    export_margin_fraction=EXPORT_MARGIN_FRACTION)
    return dict(strict,affected_fraction=affected,export_margin_fraction=EXPORT_MARGIN_FRACTION)
