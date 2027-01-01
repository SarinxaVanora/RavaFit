import numpy as np
import pytest
from lobofit.native_clearance_gate import witnesses
from lobofit.production import audit_fit_clearance,FitClearanceError

def body():
    v=np.array([[-1.,-1.,0.],[1.,-1.,0.],[-1.,1.,0.],[1.,1.,0.]])
    return v[np.array([[0,1,2],[1,3,2]])]

def test_existing_source_face_identity_is_distinguished_from_new_crossing():
    v=np.array([[0,0,-.001],[.01,0,.001],[0,.01,.001],[.05,0,.001],[.06,0,.001],[.05,.01,.001]],np.float32)
    f=np.array([[0,1,2],[3,4,5]])
    S=body();d={'V':v,'F':f};same=witnesses(d,v,S,S)
    assert same['source_crossing_faces']==same['retained_crossing_faces']==1
    assert same['new_crossing_faces']==same['new_inward_vertices']==0
    row={'body_crossing_faces':1,'inward_vertices':1,'source_self_crossing_faces':0,'output_self_crossing_faces':0,'native_qualification':same}
    assert audit_fit_clearance('g',row) is None
    shifted=v.copy();shifted[3,2]=-.001
    novel=witnesses(d,shifted,S,S);assert novel['new_crossing_faces']==1
    row['native_qualification']=novel
    assert 'Minor source-relative' in audit_fit_clearance('g',row)
    assert row['clearance_status']=='minor_warning'
    # A deeply buried vertex is not a harmless small numerical contact.
    severe=shifted.copy();severe[3,2]=-.03
    row['native_qualification']=witnesses(d,severe,S,S)
    with pytest.raises(FitClearanceError,match='1 new crossing face'):
        audit_fit_clearance('g',row)

def test_body_omission_uses_actual_paired_peers_not_hypothetical_full_catalogue(monkeypatch):
    from lobofit.native_clearance_gate import retained_peer_skin
    from lobofit import authored_driver
    S=body();T=S+np.array([0,0,1.])
    monkeypatch.setattr(authored_driver,'source_model_authority',lambda *a,**kw:(None,None,S,T))
    peers=[{'source_glb':'peer'}]
    a,b=retained_peer_skin(None,peers,False,False)
    np.testing.assert_array_equal(a,S);np.testing.assert_array_equal(b,T)
    assert retained_peer_skin(None,peers,True,False) is None
    assert retained_peer_skin(None,peers,False,True) is None
    assert retained_peer_skin(None,[],False,False) is None
    assert retained_peer_skin(None,peers,False,False,True) is None

def test_many_small_contacts_cannot_bypass_outfit_margin():
    from lobofit.native_clearance_gate import aggregate_clearance,clearance_status
    e={'new_crossing_faces':10,'new_inward_vertices':0,'garment_area_m2':.04,'contact_margin':{'garment_area_m2':.04,'anatomy_extent_m':.8,'exterior_contact_area_m2':.00012,'exterior_contact_fraction':.003,'exterior_depth_p95_mm':3.,'exterior_depth_max_mm':4.,'hidden_return_fraction':0.,'hidden_return_area_m2':0.,'hidden_return_outside_p95_mm':0.,'hidden_return_outside_max_mm':0.}}
    assert clearance_status(e)=='minor_warning'
    assert aggregate_clearance([e])['status']=='minor_warning'
    assert aggregate_clearance([e]*20)['status']=='failed'


def _physical_contact(fraction,depth,maximum,*,area=.04,extent=.8,count=1):
    return {'new_crossing_faces':count,'new_inward_vertices':count,'garment_area_m2':area,'anatomy_extent_m':extent,
        'contact_margin':{'garment_area_m2':area,'anatomy_extent_m':extent,
        'exterior_contact_area_m2':area*fraction,'exterior_contact_fraction':fraction,
        'exterior_depth_p95_mm':depth,'exterior_depth_max_mm':maximum,
        'hidden_return_fraction':0.,'hidden_return_area_m2':0.,
        'hidden_return_outside_p95_mm':0.,'hidden_return_outside_max_mm':0.}}


def test_bounded_margin_accepts_actual_small_patch_not_triangle_count():
    from lobofit.native_clearance_gate import clearance_status,aggregate_clearance
    minor=_physical_contact(.0079,2.35,5.41)
    for count in (1,52,10000):
        minor.update(new_crossing_faces=count,new_inward_vertices=count)
        assert clearance_status(minor)=='minor_warning'
        assert aggregate_clearance([minor])['status']=='minor_warning'


def test_large_or_deep_clip_remains_fatal_and_depth_scales_to_anatomy():
    from lobofit.native_clearance_gate import clearance_status,aggregate_clearance
    assert clearance_status(_physical_contact(.1225,4,13.1))=='failed'
    assert clearance_status(_physical_contact(.04,2,3))=='failed'
    assert clearance_status(_physical_contact(.001,1,13.1))=='failed'
    assert clearance_status(_physical_contact(.001,1,7,extent=.25))=='failed'
    assert clearance_status(_physical_contact(.001,1,7,extent=1.7))=='minor_warning'
    assert aggregate_clearance([_physical_contact(.025,2.5,3)])['status']=='failed'


def test_unmeasured_nonfinite_or_inconsistent_contacts_never_pass():
    from lobofit.native_clearance_gate import clearance_status,aggregate_clearance
    for value in (float('nan'),float('inf'),-1.):
        evidence=_physical_contact(.001,1,2)
        evidence['contact_margin']['exterior_contact_area_m2']=value
        assert clearance_status(evidence)=='failed'
        assert aggregate_clearance([evidence])['status']=='failed'
    evidence=_physical_contact(.001,1,2);del evidence['contact_margin']
    assert clearance_status(evidence)=='failed'
    assert aggregate_clearance([evidence])['status']=='failed'
    evidence=_physical_contact(.01,1,2)
    evidence['contact_margin']['exterior_contact_fraction']=0.
    assert clearance_status(evidence)=='failed'


def test_contact_surface_area_is_not_whole_adjacent_face_mass():
    from lobofit.native_clearance_gate import witnesses
    # One slight inward corner on a coarse, wide triangle creates only a
    # small intersection near that corner, not one-third of the face.
    source=np.array([[0.,0.,.004],[.10,0.,.004],[0.,.10,.004]])
    target=source.copy();target[0,2]=-.001
    evidence=witnesses({'V':source,'F':np.array([[0,1,2]])},target,body(),body())
    assert evidence['new_crossing_faces']==1
    m=evidence['contact_margin']
    assert m['exterior_contact_fraction']<.10
    assert m['exterior_depth_max_mm']==pytest.approx(1.,abs=.01)


def test_preview_requires_explicit_opt_in_and_valid_measurement():
    from lobofit.native_clearance_gate import clearance_decision,clearance_preview_allowed,aggregate_clearance
    severe=_physical_contact(.04,8,15)
    measured=clearance_decision(severe)
    assert measured['status']=='failed'
    assert not clearance_preview_allowed(measured,False)
    assert not clearance_preview_allowed(measured,1)
    assert clearance_preview_allowed(measured,True)
    row={'body_crossing_faces':1,'inward_vertices':1,'source_self_crossing_faces':0,'output_self_crossing_faces':0,'native_qualification':severe}
    with pytest.raises(FitClearanceError):audit_fit_clearance('g',row)
    assert audit_fit_clearance('g',row,True).startswith('PREVIEW ONLY:')
    assert row['clearance_status']=='failed' and row['preview_export'] is True
    severe['contact_margin']['exterior_contact_area_m2']=float('nan')
    with pytest.raises(FitClearanceError):audit_fit_clearance('g',row,True)
    assert not clearance_preview_allowed(aggregate_clearance([severe]),True)
    assert not clearance_preview_allowed({'status':'failed','reason':'physical contact measurement unavailable'},True)


def test_export_margin_is_area_based_and_strict_qa_still_reports_failure():
    from lobofit.native_clearance_gate import clearance_decision,export_clearance_decision,export_aggregate_clearance
    # Deep contact is not strict-quality-qualified, but a bounded affected
    # area is usable with a visible warning. Count does not change this.
    evidence=_physical_contact(.049,19,27,area=.1,extent=1.7,count=200)
    assert clearance_decision(evidence)['status']=='failed'
    decision=export_clearance_decision(evidence)
    assert decision['status']=='tolerated_warning'
    assert decision['strict_decision']['status']=='failed'
    assert export_aggregate_clearance([evidence])['status']=='tolerated_warning'
    row={'body_crossing_faces':200,'inward_vertices':200,'source_self_crossing_faces':0,'output_self_crossing_faces':0,'native_qualification':evidence}
    assert audit_fit_clearance('g',row,use_export_margin=True).startswith('FIT QUALITY WARNING:')
    assert export_clearance_decision(_physical_contact(.10,19,27,area=.1,extent=1.7))['status']=='tolerated_warning'
    assert export_clearance_decision(_physical_contact(.101,19,27,area=.1,extent=1.7))['status']=='failed'
    assert export_aggregate_clearance([_physical_contact(.12,19,27),_physical_contact(.001,1,2,area=10)])['status']=='failed'
    # Bad or absent measurements remain hard errors, no margin exemption.
    evidence['contact_margin']['exterior_contact_area_m2']=float('nan')
    assert export_clearance_decision(evidence)['status']=='failed'
    assert export_aggregate_clearance([evidence])['status']=='failed'
