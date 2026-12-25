import numpy as np
from surface_distance import crossings
from lobofit.outfit_layers import _source_order,_push_outer
from lobofit.stress_refit import blend_pose


def _grid(z):
    v=np.array([[x,y,z]for y in (-.01,0,.01)for x in (-.01,0,.01)],np.float32)
    f=[]
    for y in range(2):
        for x in range(2):
            i=y*3+x
            f.extend([(i,i+1,i+4),(i,i+4,i+3)])
    return {"V":v,"F":np.asarray(f,int),"W":np.ones((len(v),1))}


def test_source_order_proves_the_outer_shell_not_the_inner_shell():
    inner=_grid(0.)
    outer=_grid(.001)
    affected=np.arange(len(outer["F"]))
    assert _source_order(outer,inner,affected)==1.
    assert _source_order(inner,outer,affected)==0.


def test_bounded_layer_pressure_clears_a_source_separated_crossing():
    inner=_grid(0.)
    outer=_grid(.001)
    fitted=dict(outer,V=outer["V"].copy())
    fitted["V"][4,2]=-.0003
    assert len(crossings(fitted["V"][outer["F"]],inner["V"][inner["F"]]))>0
    q=_push_outer(outer,inner,fitted,inner,np.array([0],int),[],.001)
    assert not len(crossings(q[outer["F"]],inner["V"][inner["F"]]))
    assert np.array_equal(q[0],fitted["V"][0])
    assert np.max(np.linalg.norm(q-fitted["V"],axis=1))<.003


def test_combined_pose_transforms_each_influence_before_blending():
    v=np.array([[0.,0.,0.],[1.,0.,0.]])
    w=np.array([[.5,.5],[0.,1.]])
    translation=np.array([1.,0.,0.])
    R=np.diag([-1.,-1.,1.])
    prs=[("child",np.zeros(3),[1],np.eye(3),translation),
         ("parent",np.zeros(3),[0,1],R,np.zeros(3))]
    result=blend_pose(v,w,prs)
    np.testing.assert_allclose(result,[[-.5,0.,0.],[-2.,0.,0.]])


def test_hip_stress_retains_original_witnesses_and_extends_angles():
    from scipy.spatial.transform import Rotation
    from lobofit.outfit_layers import _hip_stress_context
    R=Rotation.from_euler('x',35,degrees=True).as_matrix()
    o=np.zeros(3);p=('j_asi_a_l',np.zeros(3),[0],R,o)
    k=(p[0],R.tobytes(),o.tobytes());original={'model':{k:p}}
    _,_,target,source=_hip_stress_context((['joint'],{},original,original))
    assert len(original['model'])==1
    assert target['model'][k]is p and source['model'][k]is p
    angles=sorted(np.rad2deg(Rotation.from_matrix(q[3]).magnitude()) for q in target['model'].values())
    np.testing.assert_allclose(angles,[35,52.5,70])


def test_stronger_motion_detail_uses_actual_pivots_and_directional_scales(monkeypatch):
    from lobofit import motion_detail
    source,target=object(),object()
    names=['j_mune_l','j_ude_a_l','j_sako_l']
    def mock(g,joints):
        return [(n,np.array([i,1 if g is source else 2,0.]),[i],np.eye(3),np.zeros(3))for i,n in enumerate(names)]
    monkeypatch.setattr(motion_detail,'pose_probes',mock)
    probes=motion_detail.probes(source,target,names,np.eye(3))
    assert any(np.isclose(p[2][0][4][0],.018)for p in probes)
    assert any(np.array_equal(p[2][0][3],np.diag([1.25,1,1]))for p in probes)
    combined=next(p for p in probes if len(p[2])==3)
    assert combined[1][0][1][1]==1 and combined[2][0][1][1]==2
    assert [p[0]for p in combined[2]]==names


def test_motion_only_layer_entry_does_not_require_a_rest_intersection(monkeypatch):
    from lobofit import outfit_layers,layer_gap
    a=('chest','outer');b=('legs','inner')
    outer=dict(_grid(.002),joint_names=['j_sk_f_a_r']);inner=dict(_grid(0.),joint_names=['j_kosi'])
    sources={a:outer,b:inner};fitted={k:dict(v,V=v['V'].copy())for k,v in sources.items()}
    assert not len(crossings(outer['V'][outer['F']],inner['V'][inner['F']]))
    monkeypatch.setattr(outfit_layers,'_poses',lambda *args:None)
    calls=[]
    def mock(rows,batch,export,sources,fitted,baseline,outer,inner,locks,context):
        calls.append((outer,inner));q=baseline[outer].copy();q[4,2]+=.0001
        return {outer:q},{'cloth_control_contacts_removed':1}
    monkeypatch.setattr(layer_gap,'repair',mock)
    changed,report=outfit_layers.repair({}, {'chest':{'model_slot':'Chest'},'legs':{'model_slot':'Legs'}},None,sources,fitted)
    assert calls==[(a,b)] and list(changed)==[a]
    assert report[0]['cloth_control_clearance']['cloth_control_contacts_removed']==1


def test_authored_rest_layer_crossing_is_not_a_clearance_authority():
    from lobofit.layer_gap import repair
    a=('chest','outer');b=('legs','inner');outer=_grid(.001);inner=_grid(0.)
    outer['V'][4,2]=-.001
    assert len(crossings(outer['V'][outer['F']],inner['V'][inner['F']]))
    sources={a:outer,b:inner};baseline={k:v['V']for k,v in sources.items()}
    assert repair({}, {},None,sources,sources,baseline,a,b,{},None)==({}, {})
