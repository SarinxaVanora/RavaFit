import numpy as np
from scipy.interpolate import RBFInterpolator
from lobofit.symmetric_rbf import thin_plate

def test_symmetric_system_preserves_thin_plate_method():
    rng=np.random.default_rng(17);x=rng.uniform(-.5,.5,(120,3));y=x+np.sin(x*7)*.015;q=rng.uniform(-.5,.5,(75,3));kw=dict(kernel='thin_plate_spline',smoothing=.00003,degree=1)
    a=RBFInterpolator(x,y,**kw)(q);b=thin_plate(x,y,**kw)(q)
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)

def test_symmetric_path_falls_back_to_public_interpolation_for_other_kernel():
    rng=np.random.default_rng(2);x=rng.normal(size=(20,3));y=x*x;q=rng.normal(size=(8,3));kw=dict(kernel='linear',smoothing=.001,degree=1)
    np.testing.assert_array_equal(RBFInterpolator(x,y,**kw)(q),thin_plate(x,y,**kw)(q))
