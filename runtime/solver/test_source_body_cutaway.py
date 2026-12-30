import numpy as np
from types import SimpleNamespace
from lobofit import source_body_cutaway as cutaway

class Model:
    def __init__(self,data):self.mesh=data;self.js={'nodes':[{'extras':{'heels_offset_n_a_ac':True}}]}
    def data(self,name):return self.mesh[name]


def fixture(monkeypatch,changed_chart=False):
    v=np.array([[0,0,0],[.02,0,0],[0,.02,0],[.06,0,0],[.08,0,0],[.06,.02,0]],np.float32)
    f=np.array([[0,1,2],[3,4,5]]);u=v[:,:2]*10.;w=np.ones((6,1));skin=dict(V=v,F=f,UV=u,W=w,joint_names=['j'],material='skin')
    actual=dict(skin,V=v[:3],F=f[:1],UV=u[:3],W=w[:3]);cloth=dict(skin,V=v+np.array([0,0,.002],np.float32),material='cloth')
    reference=dict(skin,mesh_records=[dict(material='skin',face_offset=0,face_count=2)])
    source=Model({'body':actual,'cloth':cloth});target=Model({'mesh 0.0':dict(skin,UV=u+3 if changed_chart else u)})
    monkeypatch.setattr(cutaway,'reference',lambda *a:reference)
    monkeypatch.setattr(cutaway,'landmarks',lambda *a:SimpleNamespace(parents={}))
    monkeypatch.setattr(cutaway,'reduce_weights',lambda w,*a:w)
    monkeypatch.setattr(cutaway,'anatomical_overlap',lambda a,b:np.minimum(a,b).sum(1))
    graft={'source_region_assignment':[{'assigned_slot':'Feet','mesh':'body'}], 'inserted':[{'name':'mesh 0.0','slot':'Feet','target_xiv_mesh_index':0,'target_mesh':'mesh 0.0','material':'skin','node':0}]}
    spec={'slots':[{'slot':'Feet','source':{'rbody':'test'}}]}
    return source,target,graft,spec,{'cloth':cloth['V']},v,f


def test_source_chart_partial_body_cutaway_preserved_without_moving_cloth(monkeypatch):
    source,target,graft,spec,p,v,f=fixture(monkeypatch)
    q=cutaway.plan(spec,source,target,graft,p)
    assert q['enabled'] and q['glb_faces']=={'mesh 0.0':[1]}
    assert q['native_evidence'][0]['attributes']==['heels_offset_n_a_ac']
    np.testing.assert_array_equal(cutaway.body_faces(q,'mesh 0.0',f),f[:1]);np.testing.assert_array_equal(target.data('mesh 0.0')['V'],v)


def test_uncertain_chart_preserves_body_but_certified_anatomy_map_recovers_omission(monkeypatch):
    source,target,graft,spec,p,v,f=fixture(monkeypatch,changed_chart=True)
    assert not cutaway.plan(spec,source,target,graft,p)['enabled']
    bary=np.array([[i/6,j/6,(6-i-j)/6]for i in range(7)for j in range(7-i)])
    anchors=np.einsum('bi,fij->fbj',bary,v[f]).reshape(-1,3)
    q=cutaway.plan(spec,source,target,graft,p,correspondence={'source':anchors.tolist(),'target':anchors.tolist()})
    assert q['enabled'] and q['glb_faces']=={'mesh 0.0':[1]}
