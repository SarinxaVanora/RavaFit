import numpy as np
from lobofit.native_distal_skin_field import build,loops,pressure,_descendants
from lobofit.rig import RestLandmarks

def test_distal_authority_is_native_ancestry_not_model_label():
    p=RestLandmarks({'j_te_l':np.zeros(3),'custom_digit_l':np.ones(3),'j_asi_a_l':np.ones(3)*2},{'custom_digit_l':'j_te_l'})
    assert _descendants(list(p),p)==[0,1]

def test_native_field_requires_actual_distal_influence():
    p=RestLandmarks({'j_te_l':np.zeros(3),'j_asi_a_l':np.ones(3)}, {})
    class G:
        def data(self,n):
            return dict(V=np.array([[0,0,0],[1,0,0],[0,1,0]]),F=np.array([[0,1,2]]),W=np.tile([0,1.],(3,1)),joint_names=list(p))
    g=G()
    assert build([(g,'arbitrary')],[(g,'different')],p,p) is None

def test_source_opening_welds_duplicate_corner_identity():
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0],[1,1,0]],dtype=float)
    f=np.array([[0,1,2],[4,5,3]])
    assert sorted(loops(v,f)[0])==[0,1,2,3]

def test_compact_pressure_does_not_move_clear_exterior_skin():
    v=np.array([[0,0,.1],[.01,0,.1],[0,.01,.1]],dtype=float);f=np.array([[0,1,2]])
    skin=np.array([[[-1,-1,0],[1,-1,0],[-1,1,0]],[[1,-1,0],[1,1,0],[-1,1,0]]],dtype=float)
    delta=pressure(v,f,v,skin,skin,.01,.0015)
    np.testing.assert_array_equal(delta(v),np.zeros_like(v))

def test_pressure_never_moves_unsupported_source_region():
    v=np.array([[0,0,.1],[.01,0,.1],[0,.01,.1]],dtype=float);f=np.array([[0,1,2]])
    skin=np.array([[[-1,-1,0],[1,-1,0],[-1,1,0]],[[1,-1,0],[1,1,0],[-1,1,0]]],dtype=float)
    q=v.copy();q[:,2]=-.01
    delta=pressure(v,f,q,skin,skin,.01,.0015,support=lambda x:np.zeros(len(x)))
    np.testing.assert_array_equal(delta(v),np.zeros_like(v))
