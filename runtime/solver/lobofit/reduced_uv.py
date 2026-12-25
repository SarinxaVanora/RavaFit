"""CPU reduced position optimizer, retaining the authored geometry objectives."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import torch
from .reference.object_Handle import GarmentMesh
from .reference.data_IO import float_numpy_to_tensor,int_numpy_to_tensor,float_tensor_to_numpy
from .reference.Loss_def import compute_feats_loss,compute_loss_collision
from .reference.cpu_projection import fixed_frame_projection
class SparseInverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,solver):
        ctx.solver=solver
        return torch.from_numpy(solver.solve(u.detach().numpy().astype(np.float64)).astype(np.float32))
    @staticmethod
    def backward(ctx,grad):
        return torch.from_numpy(ctx.solver.solve(grad.detach().numpy().astype(np.float64),trans='T').astype(np.float32)),None
def make_preconditioner(mesh_topo,n,scale):
    ids=mesh_topo.edges.cpu().numpy()
    row=np.r_[ids[:,0],ids[:,1]];col=np.r_[ids[:,1],ids[:,0]]
    mat=sp.csr_matrix((np.ones(len(row)),(row,col)),shape=(n,n))
    deg=np.asarray(mat.sum(1)).ravel();L=sp.diags(deg)-mat
    return splu((sp.eye(n)+scale*L).tocsc(),permc_spec="MMD_AT_PLUS_A")
def optimize_reduced(GDeformer,DeformerOpt,ini_lbs,new_inv,src_verts,mesh_topo,lap_opt,fit_parts,src_body,tar_body,iterations,iter_update_hits,update_factor=3,if_opt_w=True,*,connection=None,report=None,adaptive=False,statistics=None,uv_anchor=None):
    assert src_verts.device.type=='cpu'
    device=src_verts.device
    with torch.no_grad():
        blend=GDeformer.get_new_w(if_opt_w=if_opt_w).detach()
        initial=GDeformer(if_opt_w=if_opt_w).detach()
        axes=torch.stack((GDeformer.joints_lx,GDeformer.joints_ly,GDeformer.joints_lz),dim=-2)
        A=(blend[:,:,None,None]*GDeformer.joints_ls[None,:,None,:]*axes[None,:,:,:]).double()
        b=A.reshape(len(A),-1,3)
        inv_cost=torch.tensor([1.,1.,1.],dtype=torch.double).repeat(A.shape[1])
        weighted=b*inv_cost[None,:,None];metric=b.transpose(1,2)@weighted
        inv=torch.linalg.inv(metric)
        lift=(weighted@inv).reshape(len(A),A.shape[1],3,3)
        z=lift[:,:,2,:];reg=(z.transpose(1,2)@z).float()
    solver=make_preconditioner(mesh_topo,len(initial),1.)
    scale=.01;u=torch.nn.Parameter(torch.zeros_like(initial))
    def positions():return initial+SparseInverse.apply(u,solver)*scale
    if iter_update_hits>iterations or iter_update_hits<0:iter_update_hits=0
    if iter_update_hits:
        valid,hit_v,hit_n,_,hit_w=tar_body.bone_related_search_nearest_body_verts(query_verts=new_inv,query_lbs_weights=ini_lbs,body_lbs_weight=tar_body.LBS_weight,norm_opposit_thr=.1,lbs_wei_align_thr=.1,if_area_weight=True)
        valid=int_numpy_to_tensor(valid,device)
    garment=GarmentMesh(body_info=tar_body)
    gt_adj,ad_w,num_c=garment.compute_curve_adj_cos(verts=src_verts,graph_top=mesh_topo,if_need_wei=True)
    gt_bend,bend_w=garment.compute_dihedral_angle(verts=src_verts,graph_top=mesh_topo,if_need_wei=True)
    gt_delta=garment.compute_norm_laplacian_delta(verts=src_verts,lap_opt=lap_opt,if_norm=True)
    gt_gap=float_numpy_to_tensor(src_body.compute_verts_sign_distance(float_tensor_to_numpy(src_verts[fit_parts,:])),device)
    selected=torch.where(gt_gap<.02)[0];focus=fit_parts[selected];gap=gt_gap[selected]
    if iter_update_hits:
        bnn_focus=torch.nonzero(torch.isin(valid,focus),as_tuple=False).squeeze(1).to(torch.int32)
        gt_focus=torch.nonzero(torch.isin(focus,valid),as_tuple=False).squeeze(1).to(torch.int32)
    bounds=([0,iter_update_hits] if iter_update_hits else [0])
    bounds += [iter_update_hits+i*(iterations-iter_update_hits)//update_factor for i in range(1,update_factor+1)]
    evaluations=0;phases=[]
    anchor_active=uv_anchor is not None and iter_update_hits==0
    if anchor_active:uv_anchor.prepare(src_verts)
    for start,end in zip(bounds,bounds[1:]):
        if start>=iter_update_hits:
            with torch.no_grad():_,hit_v,hit_n,hit_w=tar_body.query_pontential_collision(positions())
        denom=hit_w.sum().clamp_min(1e-12)
        opt=torch.optim.LBFGS([u],lr=1.,max_iter=150,max_eval=300,history_size=12,tolerance_grad=1e-8,tolerance_change=1e-11,line_search_fn='strong_wolfe')
        phase_evals=0
        def closure():
            nonlocal phase_evals,evaluations
            opt.zero_grad();p=positions();offset=p-initial
            r=(offset.unsqueeze(1)@reg@offset.unsqueeze(-1)).sum()
            bend=GDeformer.bend_metric(p,mesh_topo,gt_bend,bend_w)
            lap=GDeformer.laplacian_metric(p,lap_opt,gt_delta)
            curve=GDeformer.curve_metric(p,mesh_topo,gt_adj,ad_w)
            if start<iter_update_hits:
                c,sdf=compute_loss_collision(hit_v,hit_n,p[valid,:],d_thre=.008,wei=hit_w,weight_sum=denom)
                fit=compute_feats_loss(sdf[bnn_focus],gap[gt_focus],hit_w[bnn_focus])
            else:
                c,sdf=compute_loss_collision(hit_v,hit_n,p,d_thre=.008,wei=hit_w,weight_sum=denom)
                fit=compute_feats_loss(sdf[focus],gap,hit_w[focus])
            loss=10*c+100*fit+bend+curve+.5*lap+r
            if connection is not None:loss=loss+100*connection(p)
            if anchor_active:loss=loss+.5*uv_anchor.loss(p)
            loss.backward();phase_evals+=1;evaluations+=1
            if report and phase_evals%50==1:report(start+phase_evals-1,float(loss.detach()))
            return loss
        opt.step(closure)
        phases.append(dict(start=start,end=end,executed=phase_evals,converged=False))
    if statistics is not None:statistics.update(executed=evaluations,maximum=iterations,adaptive=True,phases=phases)
    with torch.no_grad():
        new_inv=positions().detach();offset=(new_inv-initial).double()
        delta=(lift@offset[:,None,:,None]).squeeze(-1).float()
        new_abk=GDeformer.src_abk+delta
        hit_p,hit_n=tar_body.query_nn(new_inv);diff=new_inv-hit_p
        sel=torch.where(torch.linalg.vector_norm(diff,dim=-1)<.008)[0]
        sdf=(diff*hit_n).sum(-1);final=new_inv.clone()
        final[sel]+=hit_n[sel]*torch.relu(.003-sdf[sel])[:,None]
    return final,new_inv,new_abk,blend
