import numpy as np
from lobofit.authored_signed_region import hidden_loops,follow_guide,refit_signed_guides


def test_hidden_return_no_boundary_never_selects_closed_component():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]],np.int64)
    assert hidden_loops(v,f,v[f])==0


def test_distant_attachment_not_moved():
    v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
    f=np.array([[0,1,2]],np.int64)
    distant=v+10
    out=follow_guide(distant,f,distant,v,f,v,v+.2)
    assert out is distant


def test_no_eligible_guide_exact_noop(monkeypatch):
    from lobofit import authored_signed_region as ar
    monkeypatch.setattr(ar,'hidden_loops',lambda *a:0)
    class Body:
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
        faces=np.array([[0,1,2]],np.int64)
    v=Body.vertices;f=Body.faces;pos={'part':v+.01}
    arrays={'layer_0_source':v,'layer_0_faces':f,'layer_0_meshes':np.array(['part']),'layer_0_ranges':np.array([[0,3]]),'layer_0_source_corners':f}
    out,report=refit_signed_guides(Body(),Body(),arrays,None,pos)
    assert out is pos and report==[]
