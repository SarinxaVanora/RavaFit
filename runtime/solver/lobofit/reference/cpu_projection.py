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
from numba import njit
from torch.autograd.function import once_differentiable

from .bone_projection import Inverse_Relative_Projection


@njit(cache=True, fastmath=False, nogil=True)
def _frame_points(p, joints, scale, x, y, z):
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


@njit(cache=True, fastmath=False, nogil=True)
def _frame_gradient(gradient, scale, x, y, z):
    n,k,_=gradient.shape
    out=np.empty_like(gradient)
    for i in range(n):
        for bone in range(k):
            a,b,c=gradient[i,bone,0],gradient[i,bone,1],gradient[i,bone,2]
            out[i,bone,0]=((a*x[bone,0]+b*x[bone,1])+c*x[bone,2])*scale[bone,0]
            out[i,bone,1]=((a*y[bone,0]+b*y[bone,1])+c*y[bone,2])*scale[bone,0]
            out[i,bone,2]=((a*z[bone,0]+b*z[bone,1])+c*z[bone,2])*scale[bone,0]
    return out


class _FixedFrameProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,p,j,s,x,y,z,w):
        points=torch.from_numpy(_frame_points(p.detach().numpy(),j.numpy(),s.numpy(),x.numpy(),y.numpy(),z.numpy()))
        ctx.save_for_backward(points,s,x,y,z,w)
        return torch.matmul(w.unsqueeze(-2),points).squeeze(-2)

    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        points,s,x,y,z,w=ctx.saved_tensors
        gradient=gradient.unsqueeze(-2)
        dw=torch.matmul(gradient,points.transpose(-1,-2)).squeeze(-2)
        dpoints=torch.matmul(w.unsqueeze(-1),gradient)
        dp=torch.from_numpy(_frame_gradient(dpoints.detach().numpy(),s.numpy(),x.numpy(),y.numpy(),z.numpy()))
        return dp,None,None,None,None,None,dw


_available=None
_fused_calls=0
_reference_calls=0


def projection_stats():
    return dict(fused_calls=_fused_calls,reference_calls=_reference_calls)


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
