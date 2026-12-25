"""Exact CPU fusion for fixed-frame LoBoFit projection and its first derivative.

The upstream arithmetic is unchanged: scale each coordinate, form the three
frame contributions in their original order, add the joint, and use Torch's
original matrix multiply. Only the repeated intermediate buffers are fused.
Numba's non-fastmath kernels are available on the existing Windows/Linux CPU
runtime. If the exact local forward/gradient probe fails, use the reference.
"""
import os
import sys
import numpy as np
import torch
from numba import njit, prange, get_num_threads
from torch.autograd.function import once_differentiable

from .bone_projection import Inverse_Relative_Projection


@njit(cache=True, fastmath=False, nogil=True)
def _frame_points_serial(p, joints, scale, x, y, z):
    n,k,_=p.shape
    points=np.empty_like(p)
    for i in range(n):
        for bone in range(k):
            a=p[i,bone,0]*scale[bone,0]
            b=p[i,bone,1]*scale[bone,0]
            c=p[i,bone,2]*scale[bone,0]
            for axis in range(3):
                points[i,bone,axis]=joints[bone,axis]+((a*x[bone,axis]+b*y[bone,axis])+c*z[bone,axis])
    return points


@njit(cache=True,fastmath=False,nogil=True)
def _frame_project_serial(p,joints,scale,x,y,z,w):
    """Fuse frame expansion with the ordered 24-bone reduction."""
    n,k,_=p.shape
    points=np.empty_like(p)
    out=np.zeros((n,3),dtype=p.dtype)
    for i in range(n):
        for bone in range(k):
            a=p[i,bone,0]*scale[bone,0]
            b=p[i,bone,1]*scale[bone,0]
            c=p[i,bone,2]*scale[bone,0]
            for axis in range(3):
                q=joints[bone,axis]+((a*x[bone,axis]+b*y[bone,axis])+c*z[bone,axis])
                points[i,bone,axis]=q
                out[i,axis]+=w[i,bone]*q
    return points,out


@njit(cache=True,parallel=True,fastmath=False,nogil=True)
def _frame_points_parallel(p, joints, scale, x, y, z):
    n,k,_=p.shape
    points=np.empty_like(p)
    for i in prange(n):
        for bone in range(k):
            a=p[i,bone,0]*scale[bone,0]
            b=p[i,bone,1]*scale[bone,0]
            c=p[i,bone,2]*scale[bone,0]
            for axis in range(3):
                points[i,bone,axis]=joints[bone,axis]+((a*x[bone,axis]+b*y[bone,axis])+c*z[bone,axis])
    return points

@njit(cache=True,parallel=True,fastmath=False,nogil=True)
def _frame_project_parallel(p,joints,scale,x,y,z,w):
    """Fuse frame expansion with the ordered 24-bone reduction."""
    n,k,_=p.shape
    points=np.empty_like(p)
    out=np.zeros((n,3),dtype=p.dtype)
    for i in prange(n):
        for bone in range(k):
            a=p[i,bone,0]*scale[bone,0]
            b=p[i,bone,1]*scale[bone,0]
            c=p[i,bone,2]*scale[bone,0]
            for axis in range(3):
                q=joints[bone,axis]+((a*x[bone,axis]+b*y[bone,axis])+c*z[bone,axis])
                points[i,bone,axis]=q
                out[i,axis]+=w[i,bone]*q
    return points,out

@njit(cache=True,parallel=True,fastmath=False,nogil=True)
def _frame_gradient_parallel(gradient, scale, x, y, z):
    n,k,_=gradient.shape
    out=np.empty_like(gradient)
    for i in prange(n):
        for bone in range(k):
            a,b,c=gradient[i,bone,0],gradient[i,bone,1],gradient[i,bone,2]
            out[i,bone,0]=((a*x[bone,0]+b*x[bone,1])+c*x[bone,2])*scale[bone,0]
            out[i,bone,1]=((a*y[bone,0]+b*y[bone,1])+c*y[bone,2])*scale[bone,0]
            out[i,bone,2]=((a*z[bone,0]+b*z[bone,1])+c*z[bone,2])*scale[bone,0]
    return out

@njit(cache=True,parallel=True,fastmath=False,nogil=True)
def _frame_backward_parallel(g,w,points,s,x,y,z):
    """Fuse rank-one weight products, frame transpose and 3-term dot products."""
    n,k=w.shape
    dp=np.empty_like(points)
    dw=np.empty_like(w)
    for i in prange(n):
        a,b,c=g[i,0],g[i,1],g[i,2]
        for j in range(k):
            dw[i,j]=(a*points[i,j,0]+b*points[i,j,1])+c*points[i,j,2]
            q,r,t=w[i,j]*a,w[i,j]*b,w[i,j]*c
            dp[i,j,0]=((q*x[j,0]+r*x[j,1])+t*x[j,2])*s[j,0]
            dp[i,j,1]=((q*y[j,0]+r*y[j,1])+t*y[j,2])*s[j,0]
            dp[i,j,2]=((q*z[j,0]+r*z[j,1])+t*z[j,2])*s[j,0]
    return dp,dw


# Limit inner parallelism to two threads; the host deliberately reserves
# capacity for other fits and the game. Existing serial kernels remain the
# fallback when the pool is unavailable or exactness cannot be established.
_parallel_rows_available={}
_parallel_calls=0

def _rows(serial,parallel,*args):
    global _parallel_calls
    if (args[0].shape[0]<2000
            or os.environ.get('RAVAFIT_CPU_PARALLEL_ROWS')=='reference'
            or os.environ.get('NUMBA_NUM_THREADS')!='2'):
        return serial(*args)
    try:
        threads=get_num_threads()
        if threads!=2:return serial(*args)
        key=(serial.__name__,args[0].shape,tuple(a.shape for a in args[1:]),threads)
        if key not in _parallel_rows_available:
            reference=serial(*args)
            try:
                candidate=parallel(*args)
                a=reference if isinstance(reference,tuple) else (reference,)
                b=candidate if isinstance(candidate,tuple) else (candidate,)
                _parallel_rows_available[key]=all(np.array_equal(x,y) for x,y in zip(a,b))
            except Exception:
                _parallel_rows_available[key]=False
            if _parallel_rows_available[key]:
                _parallel_calls+=1
                return candidate
            return reference
        if _parallel_rows_available[key]:
            try:
                result=parallel(*args)
                _parallel_calls+=1
                return result
            except Exception:
                _parallel_rows_available[key]=False
    except Exception:
        pass
    return serial(*args)

def _frame_points(*args):
    return _rows(_frame_points_serial,_frame_points_parallel,*args)

def _frame_project(*args):
    return _rows(_frame_project_serial,_frame_project_parallel,*args)

def _frame_gradient(*args):
    return _rows(_frame_gradient_serial,_frame_gradient_parallel,*args)

def _frame_backward(*args):
    return _rows(_frame_backward_serial,_frame_backward_parallel,*args)

_forward_available={}


def _forward_probe(n,k):
    gen=torch.Generator(device='cpu').manual_seed(741)
    coords=torch.randn(n,k,3,generator=gen)
    w=torch.randn(n,k,generator=gen)
    j,x,y,z=[torch.randn(k,3,generator=gen)for _ in range(4)]
    scale=torch.rand(k,1,generator=gen)
    args=tuple(t.numpy()for t in (coords,j,scale,x,y,z))
    points=torch.from_numpy(_frame_points(*args))
    reference=torch.matmul(w.unsqueeze(-2),points).squeeze(-2)
    gotpoints,got=_frame_project(*args,w.numpy())
    return torch.equal(points,torch.from_numpy(gotpoints)) and torch.equal(reference,torch.from_numpy(got))


def _forward_is_exact(n,k):
    if os.environ.get('RAVAFIT_CPU_FORWARD')=='reference':
        return False
    key=(n,k,torch.get_num_threads())
    if key not in _forward_available:
        try:
            _forward_available[key]=_forward_probe(n,k)
        except Exception:
            _forward_available[key]=False
    return _forward_available[key]


@njit(cache=True, fastmath=False, nogil=True)
def _frame_gradient_serial(gradient, scale, x, y, z):
    n,k,_=gradient.shape
    out=np.empty_like(gradient)
    for i in range(n):
        for bone in range(k):
            a,b,c=gradient[i,bone,0],gradient[i,bone,1],gradient[i,bone,2]
            out[i,bone,0]=((a*x[bone,0]+b*x[bone,1])+c*x[bone,2])*scale[bone,0]
            out[i,bone,1]=((a*y[bone,0]+b*y[bone,1])+c*y[bone,2])*scale[bone,0]
            out[i,bone,2]=((a*z[bone,0]+b*z[bone,1])+c*z[bone,2])*scale[bone,0]
    return out


@njit(cache=True,fastmath=False,nogil=True)
def _frame_backward_serial(g,w,points,s,x,y,z):
    """Fuse rank-one weight products, frame transpose and 3-term dot products."""
    n,k=w.shape
    dp=np.empty_like(points)
    dw=np.empty_like(w)
    for i in range(n):
        a,b,c=g[i,0],g[i,1],g[i,2]
        for j in range(k):
            dw[i,j]=(a*points[i,j,0]+b*points[i,j,1])+c*points[i,j,2]
            q,r,t=w[i,j]*a,w[i,j]*b,w[i,j]*c
            dp[i,j,0]=((q*x[j,0]+r*x[j,1])+t*x[j,2])*s[j,0]
            dp[i,j,1]=((q*y[j,0]+r*y[j,1])+t*y[j,2])*s[j,0]
            dp[i,j,2]=((q*z[j,0]+r*z[j,1])+t*z[j,2])*s[j,0]
    return dp,dw


_backward_available={}


def _reference_backward(gradient,points,s,x,y,z,w):
    gradient=gradient.unsqueeze(-2)
    dw=torch.matmul(gradient,points.transpose(-1,-2)).squeeze(-2)
    dpoints=torch.matmul(w.unsqueeze(-1),gradient)
    dp=torch.from_numpy(_frame_gradient(dpoints.detach().numpy(),s.numpy(),x.numpy(),y.numpy(),z.numpy()))
    return dp,dw


def _fast_backward(gradient,points,s,x,y,z,w):
    dp,dw=_frame_backward(gradient.detach().contiguous().numpy(),w.detach().numpy(),points.detach().numpy(),
                          s.numpy(),x.numpy(),y.numpy(),z.numpy())
    return torch.from_numpy(dp),torch.from_numpy(dw)


def _backward_probe(n,k):
    # PyTorch can dispatch a different matrix kernel at a different shape
    # or thread count. Test both derivatives locally for every used shape.
    generator=torch.Generator(device='cpu').manual_seed(92)
    points=torch.randn(n,k,3,generator=generator,dtype=torch.float32)
    w=torch.randn(n,k,generator=generator,dtype=torch.float32)
    g=torch.randn(n,3,generator=generator,dtype=torch.float32)
    x,y,z=[torch.randn(k,3,generator=generator,dtype=torch.float32) for _ in range(3)]
    s=torch.rand(k,1,generator=generator,dtype=torch.float32)
    ref=_reference_backward(g,points,s,x,y,z,w)
    fused=_fast_backward(g,points,s,x,y,z,w)
    return all(torch.equal(a,b) for a,b in zip(ref,fused))


def _backward_is_exact(n,k):
    if os.environ.get('RAVAFIT_CPU_BACKWARD')=='reference':
        return False
    key=(n,k,torch.get_num_threads())
    if key not in _backward_available:
        try:
            _backward_available[key]=_backward_probe(n,k)
        except Exception as ex:
            print(f'[LoBoFit] CPU backward probe failed; using reference gradient: {ex}',file=sys.stderr,flush=True)
            _backward_available[key]=False
    return _backward_available[key]


class _FixedFrameProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,p,j,s,x,y,z,w):
        args=tuple(t.detach().numpy()for t in (p,j,s,x,y,z))
        if _forward_is_exact(*w.shape):
            pp,out=_frame_project(*args,w.detach().numpy())
            points=torch.from_numpy(pp)
            result=torch.from_numpy(out)
        else:
            points=torch.from_numpy(_frame_points(*args))
            result=torch.matmul(w.unsqueeze(-2),points).squeeze(-2)
        ctx.save_for_backward(points,s,x,y,z,w)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        points,s,x,y,z,w=ctx.saved_tensors
        if _backward_is_exact(*w.shape):
            dp,dw=_fast_backward(gradient,points,s,x,y,z,w)
        else:
            dp,dw=_reference_backward(gradient,points,s,x,y,z,w)
        return dp,None,None,None,None,None,dw


_available=None
_fused_calls=0
_reference_calls=0


def projection_stats():
    return dict(fused_calls=_fused_calls,reference_calls=_reference_calls,parallel_row_calls=_parallel_calls)


def _exact_local_probe():
    # Local RNG is independent of the garment solve. Both reference and fused
    # derivatives must be bit-identical under a nontrivial incoming gradient.
    generator=torch.Generator(device='cpu').manual_seed(71)
    n,k=257,24
    with torch.inference_mode(False),torch.enable_grad():
        coords=torch.randn(n,k,3,generator=generator,dtype=torch.float32)
        weight=torch.randn(n,k,generator=generator,dtype=torch.float32)
        j,x,y,z=[torch.randn(k,3,generator=generator,dtype=torch.float32) for _ in range(4)]
        s=torch.rand(k,1,generator=generator,dtype=torch.float32)
        seed=torch.randn(n,3,generator=generator,dtype=torch.float32)
        results=[]
        for fn in (Inverse_Relative_Projection,_FixedFrameProjection.apply):
            p=coords.clone().requires_grad_();w=weight.clone().requires_grad_()
            out=fn(p,j,s,x,y,z,w)
            dp,dw=torch.autograd.grad(out,(p,w),seed)
            results.append((out.detach(),dp,dw))
    return all(torch.equal(a,b) for a,b in zip(*results))


def fixed_frame_projection(proj_abk,joints,bones_s,bones_x,bones_y,bones_z,bones_w):
    global _available,_fused_calls,_reference_calls
    args=(proj_abk,joints,bones_s,bones_x,bones_y,bones_z,bones_w)
    # Other devices/dtypes, noncontiguous layouts, and differentiable frames
    # are outside this fixed-frame CPU kernel's contract.
    if (os.environ.get('RAVAFIT_CPU_PROJECTION')=='reference'
            or any(t.device.type!='cpu' or t.dtype!=torch.float32 or not t.is_contiguous() for t in args)
            or any(t.requires_grad for t in args[1:6])):
        _reference_calls+=1
        return Inverse_Relative_Projection(*args)
    if _available is None:
        try:
            _available=_exact_local_probe()
        except Exception as ex:
            print(f'[LoBoFit] CPU projection probe failed; using reference calculation: {ex}',file=sys.stderr,flush=True)
            _available=False
        if not _available:
            print('[LoBoFit] CPU projection is not bit-identical on this host; using reference calculation.',file=sys.stderr,flush=True)
    if _available:
        _fused_calls+=1
        return _FixedFrameProjection.apply(*args)
    _reference_calls+=1
    return Inverse_Relative_Projection(*args)
