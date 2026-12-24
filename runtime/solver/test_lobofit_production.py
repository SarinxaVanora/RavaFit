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
