import numpy as np
from lobofit.residual_contact import _repair_one
from surface_distance import crossed_faces, closest_surface


def sheet():
    xy=np.array([(i*.006,j*.006) for i in range(20) for j in range(20)])
    v=np.c_[xy,np.full(len(xy),.004)].astype(np.float32);f=[]
    for i in range(19):
        for j in range(19):
            a=i*20+j;f.extend([[a,a+20,a+1],[a+20,a+21,a+1]])
    f=np.array(f,dtype=np.int64)
    body=np.array([[[-1,-1,0],[1,-1,0],[-1,1,0]],[[1,-1,0],[1,1,0],[-1,1,0]]],float)
    return dict(V=v,F=f),body


def test_sparse_strain_recovery_preserves_shape_and_clearance():
    d,body=sheet();p=d["V"].copy();p[210,2]=-.008
    assert len(crossed_faces(p[d["F"]],body))==6
    audits=[]
    def motion(data,before,after):
        audits.append(after.copy())
        return []
    x,report=_repair_one(d,p,body,body,set(),motion)
    assert audits and np.array_equal(x,audits[-1])
    assert not len(crossed_faces(x[d["F"]],body))
    assert (closest_surface(x,body)[2]>=-1e-5).all()
    assert report["source_edge_error_max_after_mm"]<report["source_edge_error_max_before_mm"]
    assert report["changed_vertices"]<30
    np.testing.assert_array_equal(x[:100],p[:100])


def test_clean_or_locked_or_broad_contacts_do_not_trigger_shape_recovery():
    d,body=sheet();p=d["V"].copy()
    assert _repair_one(d,p,body,body,set()) is None
    p[210,2]=-.008
    assert _repair_one(d,p,body,body,{210}) is None
    p[:,2]=-.008
    assert _repair_one(d,p,body,body,set()) is None
