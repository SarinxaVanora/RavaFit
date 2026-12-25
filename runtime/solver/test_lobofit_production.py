"""No private assets are needed for these production planning/bridge tests."""
import numpy as np
import pytest
from lobofit.native_bridge import restore_meshes
from lobofit.production_spec import backing_materials


class Source:
    def __init__(self, v, f):
        self.v=np.asarray(v,float)
        self.f=np.asarray(f,int)
    def data(self,name):
        return dict(V=self.v,F=self.f,W=np.ones((len(self.v),1)),joint_names=["j_sebo_b"])


def archive(source, fitted=None):
    v=source.v[:3].astype(np.float32)
    return dict(layer_0_meshes=np.array(["fabric"]),layer_0_ranges=np.array([[0,3]]),
                layer_0_source=v,layer_0_fitted=v+1 if fitted is None else fitted,
                layer_0_faces=np.array([[0,1,2]]),layer_0_source_corners=np.array([[0,1,2]]))


def test_bridge_preserves_unused_and_degenerate_source_corners():
    src=Source([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[9,9,9]],[[0,1,2],[3,0,1]])
    pos,skin=restore_meshes(src,archive(src))
    np.testing.assert_array_equal(pos["fabric"],[[1,1,1],[2,1,1],[1,2,1],[1,1,1],[9,9,9]])
    np.testing.assert_array_equal(skin["fabric"]["weights"],np.ones((5,1)))
    assert skin["fabric"]["stage"]["degenerate_corners_restored"]==1


def test_bridge_rejects_unmapped_referenced_corner():
    src=Source([[0,0,0],[1,0,0],[0,1,0],[3,0,0]],[[0,1,2],[3,3,1]])
    with pytest.raises(ValueError,match="no unique fitted correspondence"):
        restore_meshes(src,archive(src))


def test_bridge_rejects_changed_destination_topology():
    src=Source([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
    dst=Source(src.v,[[0,2,1]])
    with pytest.raises(ValueError,match="destination changes"):
        restore_meshes(src,archive(src),destination=dst)


def test_material_selection_is_geometry_based_not_material_name():
    plane=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
    v=np.vstack([plane,plane+[0,0,.001],plane+[5,0,0]])
    result=backing_materials(dict(V=v,N=np.tile([0,0,1.],(9,1)),F=np.array([[0,1,2],[3,4,5],[6,7,8]]),
                                  mesh_records=[dict(material=m,face_offset=i,face_count=1) for i,m in enumerate(["z","a","separate"])]))
    assert result==["separate","z"]

def test_output_shell_filter_does_not_remove_small_body_adornments():
    plane=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
    small=np.array([[.01,.01,0],[.02,.01,0],[.01,.02,0]],float)
    v=np.vstack([plane,plane+[0,0,.001],small])
    # The small coincident patch is contact-only redundant, but is not an
    # outward shell and may still be an intentionally authored native detail.
    surface=dict(V=v,N=np.tile([0,0,1.],(9,1)),F=np.array([[0,1,2],[3,4,5],[6,7,8]]),
                 mesh_records=[dict(material=m,face_offset=i,face_count=1) for i,m in enumerate(["base","overlay","detail"])])
    assert backing_materials(surface,shell_only=True)==["base","detail"]

def test_native_export_respects_selected_anatomy_mode(monkeypatch):
    from lobofit import production_spec
    plane=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
    surface=dict(V=plane,N=np.tile([0,0,1.],(3,1)),F=np.array([[0,1,2]]),
                 mesh_records=[dict(material="/mt_c0901b0001_b.mtrl",face_offset=0,face_count=1)])
    monkeypatch.setattr(production_spec,"reference",lambda *args:surface)
    assignments={0:{"material":"/mt_c0901b0001_b.mtrl"},1:{"material":"/mt_c0901e0000_top_e.mtrl"},2:{"material":"/mt_c0901b0001_piercing.mtrl"}}
    keep,removed=production_spec.native_materials({"target":{}},assignments)
    assert set(keep)=={0,2}
    assert removed==["/mt_c0901e0000_top_e.mtrl"]
    keep,removed=production_spec.native_materials({"target":{},"target_support_surface":"smallclothes"},assignments)
    assert set(keep)=={0,1,2}


def test_single_layer_focus_fallback_uses_source_contact_coverage():
    import numpy as np
    from lobofit.production_spec import choose_source_focus

    close=np.ones(100,dtype=bool)
    assert choose_source_focus("torso",close,np.arange(3))=="all"
    assert choose_source_focus("torso",close,np.arange(18))=="torso"
    assert choose_source_focus("waist",np.zeros(100,dtype=bool),np.array([],dtype=int))=="waist"


def test_optional_piercing_requires_catalogue_and_matching_authored_imc_control():
    from lobofit.production_spec import optional_piercing_part
    surface=['/body.mtrl']
    groups=[dict(slots=['Chest'],race_codes=['0201'],group=dict(Type='Imc',Options=[
        dict(Name='Chest dermals',AttributeMask=1),dict(Name='Optional piercings',AttributeMask=2),
        dict(Name='Anatomy',AttributeMask=4)]))]
    material='/body_piercings.mtrl'
    args=(material,{'atr_tv_a':True},surface,groups,'Chest','0201')
    assert optional_piercing_part(*args)
    assert not optional_piercing_part(material,{'atr_tv_c':True},surface,groups,'Chest','0201')
    assert not optional_piercing_part(material,{'atr_tv_a':True},[material],groups,'Chest','0201')
    assert not optional_piercing_part(material,{'atr_tv_a':True},surface,groups,'Legs','0201')
    assert not optional_piercing_part(material,{'atr_tv_a':True},surface,groups,'Chest','0401')
    assert not optional_piercing_part(material,{},surface,groups,'Chest','0201')
    assert not optional_piercing_part(material,{'atr_tv_a':True,'atr_nek':True},surface,groups,'Chest','0201')
    assert not optional_piercing_part(material,{'atr_tv_a':True},surface,[],'Chest','0201')
    assert not optional_piercing_part('/unknown_body_detail.mtrl',{'atr_tv_a':True},surface,groups,'Chest','0201')


def test_native_jewellery_is_reported_but_anatomy_crossing_still_detected(monkeypatch):
    from lobofit import production
    f=np.array([[0,1,2]])
    garment=np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]])
    cut=np.array([[0.,0.,-1.],[0.,0.,1.],[.25,.25,0.]])
    class Model:
        js={'nodes':[{'extras':{}},{'extras':{'atr_tv_a':True}}]}
        def data(self,name):
            return dict(V={'skin':garment+[0,0,-2],'piercing':cut}[name],F=f)
    groups=[dict(slots=['Chest'],group=dict(Type='Imc',Options=[dict(Name='Piercing',AttributeMask=1)]))]
    monkeypatch.setattr(production,'target_option_groups',lambda _:groups)
    model=Model()
    src=Source(garment,f)
    rows=[dict(slot='Chest',target_race_code='0201')]
    payloads=[dict(slot='Chest',target_surface_materials=['skin.mtrl'])]
    inserted=[dict(name='skin',material='skin.mtrl',slot='Chest',node=0),dict(name='piercing',material='body_piercing.mtrl',slot='Chest',node=1)]
    review,warnings,native,suppression=production.review_native_clearance(src,{'fabric':garment},model,inserted,rows,payloads)
    assert review['meshes']['fabric']['body_crossing_faces']==0
    assert warnings[0]['garment_faces']==[0] and warnings[0]['body']=='piercing'
    assert len(native)==1
    model.js={'nodes':[{'extras':{}},{'extras':{}}]}
    review,warnings,native,suppression=production.review_native_clearance(src,{'fabric':garment},model,inserted,rows,payloads)
    assert review['meshes']['fabric']['body_crossing_faces']==1
    assert not warnings and len(native)==2


def test_adaptive_clearance_retry_uses_same_untouched_spec(monkeypatch):
    from lobofit import production
    spec=dict(source_glb='untouched.glb',output_glb='result.glb')
    calls=[]
    def candidate(specification,export,*,adaptive_optimizer,retry_reason=None):
        assert specification is spec
        calls.append((adaptive_optimizer,retry_reason))
        if adaptive_optimizer:raise production.FitClearanceError('candidate skin crossing')
        return {'ok':True}
    monkeypatch.setattr(production,'_convert',candidate)
    assert production.convert(spec,object())=={'ok':True}
    assert calls==[(True,None),(False,'candidate skin crossing')]
    monkeypatch.setattr(production,'_convert',lambda *a,**kw: (_ for _ in ()).throw(ValueError('invalid input')))
    with pytest.raises(ValueError,match='invalid input'):
        production.convert(spec,object())


def test_full_schedule_proof_requires_all_levels_and_phases():
    from copy import deepcopy
    from lobofit.production import complete_reference_schedule
    level=dict(maximum=8000,executed=8000,phases=[dict(start=0,end=4000,executed=4000),dict(start=4000,end=8000,executed=4000)])
    rows=[dict(coarse=deepcopy(level),fine=deepcopy(level))]
    assert complete_reference_schedule(rows,guides=1,steps=8000)
    assert not complete_reference_schedule(rows,guides=2,steps=8000)
    assert not complete_reference_schedule([],guides=1,steps=8000)
    rows[0]['fine']['phases'][0]['executed']=3999
    assert not complete_reference_schedule(rows,guides=1,steps=8000)
    rows[0]['fine']['phases'][0]['executed']=4000
    rows[0]['fine']['executed']=5750
    assert not complete_reference_schedule(rows,guides=1,steps=8000)


def test_reference_equivalent_self_contact_warns_but_anatomical_gate_remains_strict():
    from lobofit.production import audit_fit_clearance, FitClearanceError
    row=dict(body_crossing_faces=0,inward_vertices=0,source_self_crossing_faces=0,output_self_crossing_faces=6)
    assert '6 self-crossing' in audit_fit_clearance('mesh 1.1',row,retry_reference=False)
    with pytest.raises(FitClearanceError) as adaptive:
        audit_fit_clearance('mesh 1.1',row,retry_reference=True)
    assert adaptive.value.retry_reference
    for key in ('body_crossing_faces','inward_vertices'):
        invalid=dict(row,**{key:1})
        with pytest.raises(FitClearanceError) as full:
            audit_fit_clearance('mesh 1.1',invalid,retry_reference=False)
        assert not full.value.retry_reference


def test_reference_equivalent_clearance_failure_is_not_retried(monkeypatch):
    from lobofit import production
    calls=[]
    def candidate(specification,export,*,adaptive_optimizer,retry_reason=None):
        calls.append(adaptive_optimizer)
        raise production.FitClearanceError('already executed full reference',retry_reference=False)
    monkeypatch.setattr(production,'_convert',candidate)
    with pytest.raises(production.FitClearanceError,match='already executed full reference'):
        production.convert(dict(source_glb='untouched.glb',output_glb='result.glb'),object())
    assert calls==[True]


def test_covered_known_body_hair_is_not_skin_but_only_if_excluded_from_fitting_support():
    from lobofit import production
    skin=np.array([[-1.,-1.,0.],[1.,-1.,0.],[-1.,1.,0.],[1.,1.,0.]])
    skin_f=np.array([[0,1,2],[1,3,2]])
    hair=np.array([[-.03,-.03,.001],[.03,-.03,.001],[0.,.03,.005]])
    f=np.array([[0,1,2]])
    cloth=np.array([[-.1,-.1,.003],[.1,-.1,.003],[0.,.1,.003]])
    material='/mt_c0201b0001_betterpube.mtrl';skin_material='/mt_c0201b0001_bibo.mtrl'
    class Model:
        js={'nodes':[{},{}]}
        def data(self,name):
            return dict(V=skin,F=skin_f) if name=='skin' else dict(V=hair,F=f)
    rows=[dict(slot='Legs',target=dict(support_materials=[skin_material]))]
    payloads=[dict(slot='Legs',target_surface_materials=[skin_material,material])]
    inserted=[dict(name='skin',material=skin_material,slot='Legs',node=0),dict(name='hair',material=material,slot='Legs',node=1,target_xiv_mesh_index=5,target_mesh='mesh 5.0')]
    original=Source(cloth,f)
    review,contacts,_,plan=production.review_native_clearance(original,{'fabric':cloth},Model(),inserted,rows,payloads,suppress_covered=True)
    assert review['meshes']['fabric']['body_crossing_faces']==0 and not contacts
    assert len(plan)==1 and plan[0]['kind']=='body_hair' and plan[0]['suppressed_faces']==[0]
    rows[0]['target']['support_materials'].append(material)
    review,_,_,plan=production.review_native_clearance(original,{'fabric':cloth},Model(),inserted,rows,payloads,suppress_covered=True)
    assert review['meshes']['fabric']['body_crossing_faces']==1 and not plan


def test_guarded_reduced_path_fallback_uses_untouched_input(monkeypatch):
    from lobofit import production
    spec=dict(source_glb='untouched.glb',output_glb='result.glb',source_race_code='0201',target_race_code='0201')
    calls=[]
    def candidate(specification,export,*,adaptive_optimizer,retry_reason=None,fast_optimizer=False):
        assert specification is spec
        calls.append((adaptive_optimizer,fast_optimizer,retry_reason))
        if fast_optimizer:raise production.FastQualityFallback('new contact')
        return {'ok':True}
    monkeypatch.setattr(production,'_convert',candidate)
    assert production.convert(spec,object())=={'ok':True}
    assert calls==[(False,True,None),(False,False,'new contact')]
    calls.clear()
    spec['target_race_code']='1801'
    assert production.convert(spec,object())=={'ok':True}
    assert calls==[(True,False,None)]


def test_guarded_quality_gate_rejects_new_anatomy_and_self_contacts():
    from lobofit.quality_gate import reference_reason
    row=dict(body_crossing_faces=0,inward_vertices=0,source_self_crossing_faces=4,output_self_crossing_faces=4)
    review=dict(meshes={'cloth':row},layer_crossings=[])
    assert reference_reason(review) is None
    row['output_self_crossing_faces']=5
    assert reference_reason(review)
    row['output_self_crossing_faces']=4
    row['body_crossing_faces']=1
    assert reference_reason(review)
