"""Source-only geometry authority checks, independent of private outfits."""
import numpy as np
import pytest
from lobofit.regional_construction import ConstructionUnavailable
from lobofit.regional_construction_batch import select_terminal_domain


def _landmarks():
    return {f"j_asi_{joint}_{side}":np.array([sign*.10,y,z])
            for side,sign in [("l",1),("r",-1)]
            for joint,y,z in [("d",.10,0.),("e",.03,.10),("c",.50,0.)]}


def _mesh():
    # A low, broad connected authored terminal plate; geometry only,
    # deliberately arbitrary group/mesh names.
    points=[];faces=[]
    for sign in (1.,-1.):
        start=len(points)
        for j in range(6):
            for i in range(6):
                points.append([sign*(.065+.014*i),.025+(j%2)*.001,.03*j-.05])
        for j in range(5):
            for i in range(5):
                a=start+6*j+i
                faces.extend([[a,a+1,a+6],[a+1,a+7,a+6]])
    return dict(V=np.array(points),F=np.array(faces))


def test_geometry_not_item_or_model_names_selects_authority():
    a=_mesh()
    other=dict(V=a["V"]+np.array([0,1.0,0]),F=a["F"])
    for model,name in [("a","shoe"),("unrelated","random_component"),(73,21)]:
        source={(model,name):a,("upper","not-terminal"):other}
        key,meshes=select_terminal_domain(source,_landmarks())
        assert key==model and meshes==[(model,name)]


def test_ambiguous_or_missing_terminal_region_is_not_guessed():
    a=_mesh()
    with pytest.raises(ConstructionUnavailable):
        select_terminal_domain({("a","one"):a,("b","two"):a},_landmarks())
    with pytest.raises(ConstructionUnavailable):
        select_terminal_domain({},_landmarks())


