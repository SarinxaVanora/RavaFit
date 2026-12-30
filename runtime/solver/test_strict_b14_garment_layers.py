
from __future__ import annotations

import inspect
import numpy as np
import production_b14 as p


class Source:
    def __init__(self, meshes):
        self._meshes=meshes
        self.js={"nodes":[],"skins":[]}
    def mesh_names(self):
        return list(self._meshes)
    def data(self,name):
        return self._meshes[name]


def grid(x0: float, x1: float, z: float, nx: int=8, ny: int=8):
    xs=np.linspace(x0,x1,nx);ys=np.linspace(-.04,.04,ny)
    V=np.asarray([[x,y,z] for y in ys for x in xs],dtype=np.float64)
    F=[]
    for y in range(ny-1):
        for x in range(nx-1):
            a=y*nx+x;b=a+1;c=a+nx;d=c+1
            F.extend(((a,b,c),(b,d,c)))
    return V,np.asarray(F,dtype=np.int64)


def combine(parts):
    V=[];F=[];offset=0
    for pv,pf in parts:
        V.append(pv);F.append(pf+offset);offset+=len(pv)
    return np.vstack(V),np.vstack(F)


def mesh_data(V,F,material="cloth"):
    W=np.zeros((len(V),2),dtype=np.float64);W[:,0]=1.0
    return {"V":np.asarray(V,float),"F":np.asarray(F,np.int64),"W":W,"UV":np.zeros((len(V),2),float),"N":np.tile([[0,0,1.]],(len(V),1)),"joint_names":["j_l","j_r"],"material":material,"name":"mesh"}


BODY=np.asarray([[[-.5,-.5,0.0],[.5,-.5,0.0],[-.5,.5,0.0]],[[.5,-.5,0.0],[.5,.5,0.0],[-.5,.5,0.0]]],dtype=np.float64)


def _layer(layer_id,V,F):
    member=p.GarmentLayerMember("m",0,tuple(range(len(V))),tuple(range(len(F))),"cloth","shell",5.0,5.0,5.0)
    faces=np.asarray(F,dtype=np.int64).copy();faces.setflags(write=False)
    return p.GarmentLayer(layer_id,(member,),faces,("cloth",),5.0,5.0,(member.stable_component_id,),"shell")


def _frozen(layer_id,V):
    arr=np.asarray(V,dtype=np.float64).copy();arr.setflags(write=False)
    return p.B14LayerResult(layer_id,arr,"body_following_flexible_layer",5.0,5.0,.01,{})























def _thin_box_grid(nx=5,ny=5,z0=.004,z1=.006,x0=-.04,x1=.04,y0=-.04,y1=.04):
    xs=np.linspace(x0,x1,nx);ys=np.linspace(y0,y1,ny)
    top=np.asarray([[x,y,z1] for y in ys for x in xs],dtype=np.float64)
    bottom=np.asarray([[x,y,z0] for y in ys for x in xs],dtype=np.float64)
    V=np.vstack((top,bottom));F=[];offset=nx*ny
    for y in range(ny-1):
        for x in range(nx-1):
            a=y*nx+x;b=a+1;c=a+nx;d=c+1
            F.extend(((a,b,c),(b,d,c)))
            a+=offset;b+=offset;c+=offset;d+=offset
            F.extend(((a,c,b),(b,c,d)))
    for x in range(nx-1):
        t0=x;t1=x+1;b0=offset+x;b1=offset+x+1
        F.extend(((t0,b0,t1),(t1,b0,b1)))
        row=(ny-1)*nx;t0=row+x;t1=row+x+1;b0=offset+row+x;b1=offset+row+x+1
        F.extend(((t0,t1,b0),(t1,b1,b0)))
    for y in range(ny-1):
        t0=y*nx;t1=(y+1)*nx;b0=offset+y*nx;b1=offset+(y+1)*nx
        F.extend(((t0,t1,b0),(t1,b1,b0)))
        t0=y*nx+nx-1;t1=(y+1)*nx+nx-1;b0=offset+y*nx+nx-1;b1=offset+(y+1)*nx+nx-1
        F.extend(((t0,b0,t1),(t1,b0,b1)))
    return V,np.asarray(F,dtype=np.int64)













def test_bilateral_bridge_skinning_preserves_source_weights_exactly(monkeypatch):
    names=["j_asi_a_l","j_asi_a_r","j_kosi","j_sebo_a"]
    raw=np.asarray([[0.0,0.0,0.0],[0.01,0.0,0.0]],dtype=np.float64)
    fitted=raw+np.asarray([[0.0,0.0,0.025],[0.0,0.0,0.025]],dtype=np.float64)
    source_weights=np.asarray([[0.20,0.20,0.55,0.05],[0.18,0.22,0.55,0.05]],dtype=np.float64)
    target_weights=np.asarray([[0.75,0.05,0.15,0.05],[0.05,0.75,0.15,0.05]],dtype=np.float64)
    def fake_target(points,cache,source_weights=None,source_joint_names=None):
        return target_weights.copy(),np.zeros(len(points),dtype=np.float64)
    monkeypatch.setattr(p,"_target_skin_weights_at_points",fake_target)
    cache={"names":names,"target_surface_W":np.ones((1,len(names)),dtype=np.float64)}
    labels=np.asarray([0,0],dtype=np.int64);classes={0:"shell"};raw_to_weld=np.asarray([0,1],dtype=np.int64)
    out,report=p._retarget_garment_skinning(fitted,raw,source_weights,names,cache,"body_following_flexible_layer","body_following_flexible_layer",labels,classes,raw_to_weld)
    np.testing.assert_allclose(out,source_weights,atol=1e-12)
    assert report["bilateral_authored_vertices"]==2
    assert report["bilateral_exact_source_weight_preserve"] is True


def test_geometry_refit_never_rewrites_authored_garment_skinning(monkeypatch):
    names=["j_asi_a_l","j_asi_a_r","j_kosi","j_sebo_a"]
    raw=np.asarray([[0.0,0.0,0.0],[0.01,0.0,0.0],[0.02,0.0,0.0]],dtype=np.float64)
    fitted=raw+np.asarray([[0.0,.010,.030],[0.0,-.015,.025],[.012,0.0,.020]],dtype=np.float64)
    source_weights=np.asarray([[.82,.02,.11,.05],[.03,.77,.15,.05],[.00,.00,.35,.65]],dtype=np.float64)
    target_weights=np.asarray([[.05,.80,.10,.05],[.80,.05,.10,.05],[.45,.45,.05,.05]],dtype=np.float64)
    def fake_target(points,cache,source_weights=None,source_joint_names=None):
        return target_weights.copy(),np.zeros(len(points),dtype=np.float64)
    monkeypatch.setattr(p,"_target_skin_weights_at_points",fake_target)
    cache={"names":names,"target_surface_W":np.ones((1,len(names)),dtype=np.float64)}
    labels=np.asarray([0,0,0],dtype=np.int64);classes={0:"shell"};raw_to_weld=np.asarray([0,1,2],dtype=np.int64)

    out,report=p._retarget_garment_skinning(fitted,raw,source_weights,names,cache,"body_following_flexible_layer","body_following_flexible_layer",labels,classes,raw_to_weld)

    assert np.array_equal(out,source_weights)
    assert report["mode"]=="source_authored_skinning_preserved"
    assert report["retargeted_vertices"]==0
    assert report["weight_delta_l1_p95"]==0.0
    assert report["exact_source_weight_preserve"] is True


def test_paired_body_weight_field_equivalence_keeps_source_weights_byte_stable():
    names=["j_kosi","j_sebo_a"]
    raw=np.asarray([[0.0,0.0,0.0],[0.01,0.0,0.0]],dtype=np.float64)
    fitted=raw+np.asarray([[0.0,.02,.03],[0.0,-.02,.025]],dtype=np.float64)
    source_weights=np.asarray([[.80,.20],[.35,.65]],dtype=np.float64)
    body_weights=np.asarray([[.75,.25],[.30,.70]],dtype=np.float64)
    cache={"names":names,"X":raw.copy(),"BW":body_weights.copy(),"target_correspondence_W":body_weights.copy()}
    labels=np.asarray([0,0],dtype=np.int64);classes={0:"shell"};raw_to_weld=np.asarray([0,1],dtype=np.int64)

    out,report=p._retarget_garment_skinning(fitted,raw,source_weights,names,cache,"body_following_flexible_layer","body_following_flexible_layer",labels,classes,raw_to_weld)

    assert np.array_equal(out,source_weights)
    assert report["mode"]=="source_authored_skinning_preserved"
    assert report["body_weight_delta"]["verified_body_delta"] is False
    assert report["exact_source_weight_preserve"] is True


def test_paired_body_weight_delta_does_not_override_authored_garment_skinning():
    names=["j_kosi","j_sebo_a"]
    raw=np.asarray([[0.0,0.0,0.0],[0.01,0.0,0.0]],dtype=np.float64)
    fitted=raw+np.asarray([[0.0,.01,.015],[0.0,-.01,.010]],dtype=np.float64)
    source_weights=np.asarray([[.80,.20],[.70,.30]],dtype=np.float64)
    source_body=np.asarray([[.80,.20],[.70,.30]],dtype=np.float64)
    target_body=np.asarray([[.60,.40],[.50,.50]],dtype=np.float64)
    cache={"names":names,"X":raw.copy(),"BW":source_body,"target_correspondence_W":target_body}
    labels=np.asarray([0,0],dtype=np.int64);classes={0:"shell"};raw_to_weld=np.asarray([0,1],dtype=np.int64)

    out,report=p._retarget_garment_skinning(fitted,raw,source_weights,names,cache,"body_following_flexible_layer","body_following_flexible_layer",labels,classes,raw_to_weld)

    np.testing.assert_allclose(out,source_weights,atol=1e-12,rtol=0)
    assert report["mode"]=="source_authored_skinning_preserved"
    assert report["retargeted_vertices"]==0
    assert report["body_weight_delta"]["verified_body_delta"] is False
    assert report["exact_source_weight_preserve"] is True
