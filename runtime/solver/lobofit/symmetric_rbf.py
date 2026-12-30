"""Exact symmetric linear-algebra path for the pinned thin-plate fit.

SciPy's global thin-plate interpolation matrix with its polynomial block
is symmetric indefinite. Solve the *same* system with LAPACK SYSV instead
of a general LU, retaining SciPy's interpolation/evaluation implementation.
No fewer controls, lower precision, or altered smoothing/geometry.
"""
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.linalg.lapack import dsysv,dsysv_lwork


def thin_plate(x,y,*,kernel='thin_plate_spline',smoothing=0.,degree=1):
    """Native global real thin-plate interpolator. Unsupported/singular cases
    retain the public SciPy interpolation behavior, never a different map.
    """
    kwargs=dict(kernel=kernel,smoothing=smoothing,degree=degree)
    x=np.asarray(x,dtype=np.float64,order='C');y=np.asarray(y,dtype=np.float64,order='C')
    if (kernel!='thin_plate_spline' or degree!=1 or x.ndim!=2 or y.ndim!=2 or
        len(x)!=len(y) or len(x)<x.shape[1]+1 or not np.isfinite(x).all() or
        not np.isfinite(y).all() or np.ndim(smoothing)!=0 or float(smoothing)<0):
        return RBFInterpolator(x,y,**kwargs)
    # The deployed Python runtime pins SciPy 1.17. Its NumPy backend exposes
    # the exact system/evaluation functions used by RBFInterpolator itself.
    # If a future package changes this interface, defer to its public path.
    try:
        from scipy.interpolate import _rbfinterp_np as backend
        powers=backend._monomial_powers(x.shape[1],degree,np)
        regular=np.full(len(x),float(smoothing),dtype=np.float64)
        lhs,rhs,shift,scale=backend._build_system(x,y,regular,kernel,1.,powers,np)
        if not np.array_equal(lhs,lhs.T):return RBFInterpolator(x,y,**kwargs)
        work,info=dsysv_lwork(len(lhs),lower=0)
        if info:return RBFInterpolator(x,y,**kwargs)
        _,_,coefficients,info=dsysv(lhs,rhs,lwork=int(work),lower=0,overwrite_a=1,overwrite_b=1)
        if info or not np.isfinite(coefficients).all():return RBFInterpolator(x,y,**kwargs)
        # Let the same SciPy implementation evaluate the same coefficients;
        # construct exactly the attributes of its global NumPy instance.
        obj=object.__new__(RBFInterpolator)
        obj._shift=shift;obj._scale=scale;obj._coeffs=coefficients
        obj.y=x;obj.d=y;obj.d_shape=y.shape[1:];obj.d_dtype=np.float64
        obj.neighbors=None;obj.smoothing=regular;obj.kernel=kernel;obj.epsilon=1.;obj.powers=powers;obj._xp=np
        # Validate the solved equations on deterministic actual control rows,
        # including the diagonal smoothing term and polynomial constraint.
        # This protects against an unsupported LAPACK/backend combination.
        ids=np.unique(np.linspace(0,len(x)-1,min(len(x),32),dtype=int))
        error=obj(x[ids])+regular[ids,None]*coefficients[ids]-y[ids]
        scale_y=max(1.,float(np.max(np.abs(y))))
        if not np.isfinite(error).all() or float(np.max(np.abs(error)))>1e-8*scale_y:
            return RBFInterpolator(x,y,**kwargs)
        return obj
    except (ImportError,AttributeError,TypeError,ValueError,np.linalg.LinAlgError):
        return RBFInterpolator(x,y,**kwargs)
