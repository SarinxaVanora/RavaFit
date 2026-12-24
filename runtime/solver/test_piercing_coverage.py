"""Coverage is attachment-local; native removal is identity-checked."""
import numpy as np
import pytest

pytest.importorskip('open3d')
from piercing_coverage import covered_components, triangle_keys
from native_body_graft import _covered_piercing_triangles, _suppress_index_block


def test_asymmetric_coverage_suppresses_only_covered_attachment():
    # Two separate authored piercing components on the same body part.
    v=np.array([[-.06,0,.001],[-.04,0,.001],[-.05,.01,.004],
                [.04,0,.001],[.06,0,.001],[.05,.01,.004]],np.float32)
    f=np.array([[0,1,2],[3,4,5]])
    skin=np.array([[[-1,-1,0],[1,-1,0],[-1,1,0]],[[1,-1,0],[1,1,0],[-1,1,0]]],np.float32)
    garment=np.array([[[-.1,-.1,.005],[0,-.1,.005],[-.1,.1,.005]],[[0,-.1,.005],[0,.1,.005],[-.1,.1,.005]]],np.float32)
    covered,review=covered_components(v,f,skin,garment)
    assert covered==[0]
    assert sorted(row['covered'] for row in review)==[False,True]
    assert covered_components(v,f,skin,garment+[0,0,.15])[0]==[]


def test_native_piercing_suppression_resolves_triangle_identity_not_position(monkeypatch):
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]],np.float32)
    indices=np.array([0,1,2,3,4,5],dtype='<u2')
    model={'infos':[[dict(mat=0,parts=[dict(attribute_mask=1),dict(attribute_mask=2)])]],
           'materials':['piercing.mtrl'],'attributes':['atr_tv_a','atr_tv_b']}
    import native_body_graft as graft
    monkeypatch.setattr(graft,'_position_array',lambda model,mesh:v)
    row=dict(native_part=1,material='/piercing.mtrl',attributes=['atr_tv_b'],triangle_keys=triangle_keys(v[indices[3:].reshape(1,3)]))
    selected=_covered_piercing_triangles(model,0,indices.tobytes(),[0,3],[3,3],[row])
    assert selected=={1}
    output=np.frombuffer(_suppress_index_block(indices.tobytes(),0,selected),dtype='<u2')
    np.testing.assert_array_equal(output,[0,1,2,3,3,3])
    with pytest.raises(ValueError,match='identity'):
        _covered_piercing_triangles(model,0,indices.tobytes(),[0,3],[3,3],[dict(row,triangle_keys=triangle_keys(v[indices[:3].reshape(1,3)]))])
    with pytest.raises(ValueError,match='attributes'):
        _covered_piercing_triangles(model,0,indices.tobytes(),[0,3],[3,3],[dict(row,attributes=['atr_tv_a'])])


def test_body_hair_native_suppression_requires_exact_material_slot_and_attributes(monkeypatch):
    v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
    indices=np.array([0,1,2],dtype='<u2')
    material='mt_c0201b0001_betterpube.mtrl'
    model={'infos':[[dict(mat=0,parts=[dict(attribute_mask=0)])]],'materials':[material],'attributes':[]}
    import native_body_graft as graft
    monkeypatch.setattr(graft,'_position_array',lambda model,mesh:v)
    row=dict(kind='body_hair',slot='Legs',native_part=0,material=material,attributes=[],triangle_keys=triangle_keys(v[indices.reshape(1,3)]))
    assert _covered_piercing_triangles(model,0,indices.tobytes(),[0],[3],[row])=={0}
    for override in (dict(slot='Chest'),dict(material='mt_c0201b0001_bibo.mtrl'),dict(attributes=['atr_tv_a']),dict(kind='unknown')):
        with pytest.raises(ValueError):
            _covered_piercing_triangles(model,0,indices.tobytes(),[0],[3],[dict(row,**override)])
