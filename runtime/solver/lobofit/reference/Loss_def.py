# Adapted from MengZephyr/LoBoFit f7383aab, BSD-3-Clause (see LICENSE).
import torch
import os
from torch.autograd.function import once_differentiable

def compute_feats_loss(feats: torch.Tensor, gt_feats: torch.Tensor, weight: torch.Tensor=None):
    diff = feats - gt_feats
    feat_dim = feats.dim()
    loss = diff * diff
    if feat_dim > 1:
        loss = loss.sum(dim=-1)
    if weight is not None:
        loss = weight * loss

    return loss.sum()

def _reference_chain_feats_loss(c_feats, gt_c_feats, num_c, c_weights):
    assert len(c_feats) == num_c and len(gt_c_feats) == num_c
    if c_weights is not None:
        assert len(c_weights) == num_c
    total_loss = 0.0
    for i in range(num_c):
        f = c_feats[i]
        gt_f = gt_c_feats[i]
        w = None if c_weights is None else c_weights[i]
        loss = compute_feats_loss(f, gt_f, w)
        total_loss = total_loss + loss.sum()
    return total_loss


class _ChainLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, targets, weights, *features):
        ctx.weights = weights
        diffs = [f-t for f,t in zip(features,targets)]
        ctx.save_for_backward(*diffs)
        total=0.0
        for i,d in enumerate(diffs):
            term=d*d
            if weights is not None:
                term=weights[i]*term
            total=total+term.sum().sum()
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        gradients=[]
        for i,d in enumerate(ctx.saved_tensors):
            seed=g if ctx.weights is None else ctx.weights[i]*g
            # Preserve both product contributions and order.
            prod=d*seed
            gradients.append(prod+prod)
        return None,None,*gradients


_chain_available={}


def compute_chain_feats_loss(c_feats, gt_c_feats, num_c, c_weights):
    assert len(c_feats)==len(gt_c_feats)==num_c
    if (not num_c or os.environ.get('RAVAFIT_CPU_CHAIN_LOSS')=='reference'
            or any(f.ndim!=1 or f.device.type!='cpu' or f.dtype!=torch.float32 for f in c_feats)
            or any(t.requires_grad for t in gt_c_feats)
            or (c_weights is not None and any(w.requires_grad for w in c_weights))):
        return _reference_chain_feats_loss(c_feats,gt_c_feats,num_c,c_weights)
    key=(tuple(len(f) for f in c_feats),c_weights is not None,torch.get_num_threads())
    if key not in _chain_available:
        try:
            with torch.inference_mode(False),torch.enable_grad():
                gen=torch.Generator(device='cpu').manual_seed(23)
                feats=[torch.randn(f.shape,generator=gen,requires_grad=True) for f in c_feats]
                targets=[torch.randn(f.shape,generator=gen)for f in c_feats]
                weights=None if c_weights is None else [torch.rand(f.shape,generator=gen)for f in c_feats]
                ref=_reference_chain_feats_loss(feats,targets,num_c,weights)
                fast=_ChainLoss.apply(targets,weights,*feats)
                seed=torch.randn((),generator=gen)
                gr=torch.autograd.grad(ref,feats,seed)
                gf=torch.autograd.grad(fast,feats,seed)
                _chain_available[key]=torch.equal(ref,fast) and all(torch.equal(a,b)for a,b in zip(gr,gf))
        except Exception:
            _chain_available[key]=False
    if _chain_available[key]:
        return _ChainLoss.apply(gt_c_feats,c_weights,*c_feats)
    return _reference_chain_feats_loss(c_feats,gt_c_feats,num_c,c_weights)

def compute_reg_feats(feats, method = 'mean'):
    loss = (feats * feats).sum(dim=-1)
    if method == 'mean':
        loss = loss.mean()
    else:
        loss = loss.sum()
    return loss


def compute_loss_collision(base_verts, base_norms, verts, d_thre=0.001, wei=None, if_gate=False, *, weight_sum=None):

    diff = verts - base_verts
    proj = diff * base_norms
    d = proj.sum(dim=-1)  # [N]
    cc = torch.relu(d_thre - d)

    if wei is not None:
        if if_gate:
            gate = (cc > 0).to(cc.dtype)
            wei = wei * gate
        # The production solver's hit weights are fixed within each
        # collision phase. Reuse their exact normalizer only in that case.
        sw = weight_sum if weight_sum is not None and not if_gate else torch.sum(wei).clamp_min(1e-12)
        loss = torch.sum(wei * cc) / sw
    else:
        loss = torch.sum(cc)
    return loss, d


def reg_delta_kw(delta_abkw):
    delta_k = delta_abkw[:, :, 2]   # [M, J]
    delta_w = delta_abkw[:, :, -1]  # [M, J]
    loss_k = torch.sum(delta_k*delta_k)
    loss_w = torch.sum(delta_w*delta_w)
    return loss_k, loss_w
