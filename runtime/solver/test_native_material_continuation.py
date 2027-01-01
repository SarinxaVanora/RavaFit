import numpy as np
from scipy import sparse
from scipy.optimize import check_grad
from types import SimpleNamespace
from lobofit.native_material_chart import NativeRegionChart, closest, coherent_prior
from lobofit.rig import KeyBonesNames, BonesID_dict
from lobofit.source_hinge_authority import SourceHingeAuthority
from lobofit.source_material_local_basis import extend


def cylinder(radius, axial, semantic):
    theta=np.linspace(0,2*np.pi,32,endpoint=False)
    V=np.asarray([[radius*np.cos(a),radius*np.sin(a),z]for z in axial for a in theta])
    W=np.zeros((len(V),len(KeyBonesNames)))
    for i,z in enumerate(axial):
        W[i*32:(i+1)*32,semantic(z)]=1
    F=[]
    for k in range(len(axial)-1):
        for i in range(32):
            a=k*32+i;b=k*32+(i+1)%32;c=(k+1)*32+i;d=(k+1)*32+(i+1)%32
            F.extend([[a,b,c],[b,d,c]])
    return V,np.asarray(F),W


def straight_bones():
    n=len(KeyBonesNames);basis=np.eye(3)
    return SimpleNamespace(headArray=np.zeros((n,3)),lx_coord=np.tile(basis[0],(n,1)),
        ly_coord=np.tile(basis[1],(n,1)),lz_coord=np.tile(basis[2],(n,1)))


def test_source_supported_limb_uses_matching_native_region():
    r=BonesID_dict['LeftUpLeg'];hips=BonesID_dict['Hips']
    source=cylinder(.08,np.linspace(0,.4,41),lambda z:r)
    target=cylinder(.12,np.linspace(0,.6,61),lambda z:hips if z<.22 else r)
    chart=NativeRegionChart.__new__(NativeRegionChart);chart.S=source;chart.T=target
    chart.sb=straight_bones();chart.tb=straight_bones();chart.cache={}
    cloth,_,W=cylinder(.081,np.linspace(.04,.19,12),lambda z:r)
    wrong=cloth.copy();wrong[:,:2]*=.121/.081
    before=closest(wrong,*target)[0]
    assert (before.argmax(1)==hips).mean()>.9
    fitted,_,_,confidence,report=chart.repair(cloth,wrong,W)
    after=closest(fitted,*target)[0]
    assert report and (after.argmax(1)==r).mean()>.98
    assert np.quantile(confidence,.1)>.8


def test_local_basis_isolates_unrelated_material_and_keeps_exact_weld():
    V=np.array([[0.,0.,0.],[.01,0,0],[0,.01,0],[0.,0.,0.],[.01,.01,0],[.01,0,0],[0.,0.,.03],[.01,0,.03],[0,.01,.03]])
    F=np.array([[0,1,2],[3,4,5],[6,7,8]])
    a=np.array([1.,.7,1.,.4,1.,.2,0.,0.,0.])
    G,R,cert=extend(sparse.eye(len(V),format='csr'),sparse.eye(len(V)),V,F,a)
    # Caller locks already accepted unrelated material in the continuation.
    G=sparse.diags(cert)@G
    assert np.array_equal(cert[[0,3]],[1.,1.])
    assert np.array_equal(cert[[1,5]],[.7,.7])
    assert np.array_equal(G[0].toarray(),G[3].toarray())
    assert G[6:].nnz==0 or not np.any(G[6:].data)
    assert R.shape==(G.shape[1],G.shape[1])


def test_source_hinge_derivative_and_linearization():
    V=np.array([[0.,0,0],[.01,0,0],[0,.01,0],[.01,-.01,0]])
    F=np.array([[0,1,2],[1,0,3]])
    h=SourceHingeAuthority(V,F,[0,2],1.)
    Q=V*1000;D=np.zeros_like(Q);D[3,2]=15;X=Q+D
    assert h.update(X)[0]==1
    h.linearize(Q,D)
    assert check_grad(lambda x:h.linear_loss(x.reshape(-1,3))[0],
        lambda x:h.linear_loss(x.reshape(-1,3))[1].ravel(),D.ravel())<1e-3
    assert np.allclose(h.loss(X)[1],h.linear_loss(D)[1],atol=1e-6)


def test_coherent_seed_does_not_move_disconnected_material():
    V=np.array([[0.,0.,0.],[.01,0,0],[0,.01,0],[0.,0.,.03],[.01,0,.03],[0,.01,.03]])
    F=np.array([[0,1,2],[3,4,5]]);D=np.zeros_like(V);D[0,2]=.006
    C=np.array([1.,0,0,0,0,0])
    out=coherent_prior(V,F,D,C)
    assert np.array_equal(out[3:],np.zeros((3,3)))
    assert out[0,2]>0 and out[1,2]>0
