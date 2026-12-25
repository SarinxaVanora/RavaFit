"""Fused CPU deformer/regularizer, guarded for exact Torch first derivatives."""
import os
import torch
from torch.autograd.function import once_differentiable
from . import cpu_projection as _projection
from .cpu_projection import fixed_frame_projection, _frame_points, _frame_project, _frame_backward, _fast_backward, _reference_backward, _forward_is_exact, _backward_is_exact


def _reference(delta, dw, source, ini, j,s,x,y,z,scale):
    p=source+delta
    t=scale*torch.tanh(dw)
    raw=ini+t
    w=raw/raw.sum(-1,keepdim=True).clamp_min(1e-12)
    out=fixed_frame_projection(p,j,s,x,y,z,w)
    k=delta[:,:,-1]
    reg_k=(k*k).sum(-1).sum()
    # Keep the reference's distinct tanh backward contributions.
    t2=scale*torch.tanh(dw)
    reg_w=(t2*t2).sum(-1).sum()
    return out,reg_k,reg_w


class _DeformerRegularized(torch.autograd.Function):
    @staticmethod
    def forward(ctx,delta,dw,source,ini,j,s,x,y,z,scale):
        p=source+delta
        t=torch.tanh(dw)
        scaled=scale*t
        raw=ini+scaled
        sum0=raw.sum(-1,keepdim=True)
        sw=sum0.clamp_min(1e-12)
        w=raw/sw
        args=tuple(a.detach().numpy()for a in (p,j,s,x,y,z))
        if _forward_is_exact(*w.shape):
            pp,oo=_frame_project(*args,w.detach().numpy())
            points=torch.from_numpy(pp);out=torch.from_numpy(oo)
        else:
            points=torch.from_numpy(_frame_points(*args))
            out=torch.matmul(w.unsqueeze(-2),points).squeeze(-2)
        k=delta[:,:,-1]
        reg_k=(k*k).sum(-1).sum()
        reg_w=(scaled*scaled).sum(-1).sum()
        ctx.save_for_backward(points,s,x,y,z,w,t,scaled,sw,sum0,k)
        ctx.scale=scale
        ctx.use_inplace=_inplace_available.get((*w.shape,torch.get_num_threads()),False)
        return out,reg_k,reg_w

    @staticmethod
    @once_differentiable
    def backward(ctx,g,gk,gw):
        points,s,x,y,z,w,t,scaled,sw,sum0,k=ctx.saved_tensors
        scale=ctx.scale
        if _backward_is_exact(*w.shape):
            dp,dw=_fast_backward(g,points,s,x,y,z,w)
        else:
            dp,dw=_reference_backward(g,points,s,x,y,z,w)
        if ctx.use_inplace:
            # These are newly owned backward gradients and temporaries, not
            # saved inputs. Reuse their storage without reordering arithmetic.
            # The enclosing exact per-shape forward/gradient probe still gates
            # the whole fused implementation on this machine.
            term=(w/sw).mul_(dw).neg_()
            denom=term.sum(-1,keepdim=True).masked_fill_(~(sum0>=1e-12),0.)
            dw.div_(sw).add_(denom).mul_(scale)
            dw=torch.ops.aten.tanh_backward(dw,t)
            reg=scaled*gw
            reg.add_(reg).mul_(scale)
            reg=torch.ops.aten.tanh_backward(reg,t)
            dw.add_(reg)
            add=k*gk
            add.add_(add)
            dp[:,:,-1].add_(add)
            return dp,dw,None,None,None,None,None,None,None,None
        # Normalization: exact Torch division denominator derivative.
        denom=(-dw*(w/sw)).sum(-1,keepdim=True)
        denom=torch.where(sum0>=1e-12,denom,0.)
        dw=dw/sw+denom
        dw=torch.ops.aten.tanh_backward(dw*scale,t)
        reg=scaled*gw
        reg=torch.ops.aten.tanh_backward((reg+reg)*scale,t)
        dw=dw+reg
        add=k*gk
        dp[:,:,-1]=dp[:,:,-1]+(add+add)
        return dp,dw,None,None,None,None,None,None,None,None


_available={}
_inplace_available={}


def _probe(n,k):
    gen=torch.Generator(device='cpu').manual_seed(991)
    def rand(*dims):return torch.randn(*dims,generator=gen)
    delta=rand(n,k,3)
    dw=rand(n,k)
    source=rand(n,k,3)
    ini=rand(n,k)
    j,x,y,z=[rand(k,3)for _ in range(4)]
    s=rand(k,1)
    # Test normalized-weight clamp and nontrivial regularization seeds.
    g=rand(n,3)
    gk,gw=rand(1).squeeze(),rand(1).squeeze()
    vals=[]
    for fn in (_reference,_DeformerRegularized.apply):
        d=delta.clone().requires_grad_();w=dw.clone().requires_grad_()
        result=fn(d,w,source,ini,j,s,x,y,z,.1)
        grad=torch.autograd.grad(result,(d,w),(g,gk,gw))
        vals.append((*result,*grad))
    return all(torch.equal(a,b)for a,b in zip(*vals))


def try_deformer_regularized(delta,dw,source,ini,j,s,x,y,z,scale):
    args=(delta,dw,source,ini,j,s,x,y,z)
    if (os.environ.get('RAVAFIT_CPU_DEFORMER')=='reference'
            or os.environ.get('RAVAFIT_CPU_PROJECTION')=='reference'
            or any(t.device.type!='cpu' or t.dtype!=torch.float32 or not t.is_contiguous() for t in args)
            or any(t.requires_grad for t in args[2:])):
        return None
    key=(*dw.shape,torch.get_num_threads())
    if key not in _available:
        counts=(_projection._fused_calls,_projection._reference_calls,_projection._parallel_calls)
        try:
            with torch.inference_mode(False),torch.enable_grad():
                # Preserve the existing fused route when a machine cannot
                # prove the new storage-reuse variant. Do not fall all the
                # way back to unfused Torch merely due to an in-place probe.
                _inplace_available[key]=False
                _available[key]=_probe(*dw.shape)
                if (_available[key] and dw.shape[0]>=2000
                        and os.environ.get('RAVAFIT_CPU_DEFORMER_INPLACE')!='reference'):
                    _inplace_available[key]=True
                    try:
                        _inplace_available[key]=_probe(*dw.shape)
                    except Exception:
                        _inplace_available[key]=False
        except Exception:
            _available[key]=False
        finally:
            # Synthetic capability probes must not count as garment work.
            _projection._fused_calls,_projection._reference_calls,_projection._parallel_calls=counts
    if _available[key]:
        _projection._fused_calls+=1
        return _DeformerRegularized.apply(*args,scale)
    return None
