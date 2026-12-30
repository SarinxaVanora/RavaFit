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
