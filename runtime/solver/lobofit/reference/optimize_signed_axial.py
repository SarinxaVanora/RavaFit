# Adapted from MengZephyr/LoBoFit f7383aab, BSD-3-Clause (see LICENSE).
import torch
from .GarmentDeformer import GarmentDeformer
from .mesh_Geo import LaplacianOperator, MeshTopology
from .object_Handle import BodyMesh, GarmentMesh
from .data_IO import float_numpy_to_tensor, int_numpy_to_tensor, float_tensor_to_numpy
from .Loss_def import compute_feats_loss, compute_loss_collision
from .cpu_deformer import try_deformer_regularized
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from surface_distance import closest_surface

W_SCALE = 0.1


def optimize_garment_deformer(GDeformer: GarmentDeformer, DeformerOpt, ini_lbs,
                              new_inv: torch.Tensor, src_verts: torch.Tensor,
                              mesh_topo: MeshTopology, lap_opt: LaplacianOperator, fit_parts: torch.Tensor,
                              src_body: BodyMesh, tar_body: BodyMesh,
                              iterations: int, iter_update_hits: int, update_factor: int=3, if_opt_w:bool=True,
                              *, connection=None, report=None, adaptive=False, statistics=None, source_contact_margin=False, regional_fitness=False, axial_anchor=None):
    device = src_verts.device

    if iter_update_hits > iterations or iter_update_hits < 0:
        iter_update_hits = 0

    valid_abk_ids, hit_body_verts, hit_body_norms, hit_body_faces, hit_face_wei = None, None, None, None, None
    if iter_update_hits > 0:
        valid_abk_ids, hit_body_verts, hit_body_norms, hit_body_faces, hit_face_wei = \
            tar_body.bone_related_search_nearest_body_verts(query_verts=new_inv,
                                                            query_lbs_weights=ini_lbs,
                                                            body_lbs_weight=tar_body.LBS_weight,
                                                            norm_opposit_thr=0.1, lbs_wei_align_thr=0.1,
                                                            if_area_weight=True)
        valid_abk_ids = int_numpy_to_tensor(valid_abk_ids, device)

    tar_frame_garments = GarmentMesh(body_info=tar_body)

    gt_adj_cos, adj_wei, num_c = tar_frame_garments.compute_curve_adj_cos(verts=src_verts,
                                                                          graph_top=mesh_topo,
                                                                          if_need_wei=True)
    gt_bend_angle, bend_wei = tar_frame_garments.compute_dihedral_angle(verts=src_verts,
                                                                        graph_top=mesh_topo,
                                                                        if_need_wei=True)

    gt_delta = tar_frame_garments.compute_norm_laplacian_delta(verts=src_verts,
                                                               lap_opt=lap_opt, if_norm=True)

    # Closed original boundary loops underneath native source skin are
    # authored returns. Certify topology and exact signed source relationship.
    source_points=float_tensor_to_numpy(src_verts)
    S=src_body.vertices[src_body.faces]
    all_sdf=closest_surface(source_points,S)[2]
    f=mesh_topo.faces.cpu().numpy()
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    edges,cnt=np.unique(e,axis=0,return_counts=True);be=edges[cnt==1]
    ids,inv=np.unique(be,return_inverse=True);i,j=inv.reshape(-1,2).T
    adj=sparse.coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(ids),len(ids))).tocsr()
    nc,labels=connected_components(adj,directed=False);degree=np.asarray(adj.sum(1)).ravel()
    q=[ids[labels==k] for k in range(nc) if (degree[labels==k]==2).all() and (all_sdf[ids[labels==k]]< -1e-5).all()]
    hidden=np.zeros(len(source_points),bool)
    if q:
        hidden[np.concatenate(q)]=True
        # Preserve the source-connected hidden return region, not every
        # incidental inward vertex on unrelated fabric.
        for _ in range(20):
            before=hidden.copy()
            linked=hidden[edges].any(1)
            hidden[edges[linked].ravel()]=True
            hidden&=all_sdf< -1e-5
            if np.array_equal(hidden,before):break
    from ..region_signed_triangle_contact import SignedTriangleContact
    exact_contact=SignedTriangleContact(source_points,f,src_body,tar_body,hidden)
    if axial_anchor is not None:
        from ..authored_region_weights import source_region_weights
        rw=source_region_weights(source_points,src_body)
        axes=tar_body.Bones.tailArray-tar_body.Bones.headArray
        axes=axes/np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1e-8)
        # Principal local skeletal direction, independent of bone orientation/sign.
        cov=np.einsum('ni,ij,ik->njk',rw,axes,axes)
        _,e=np.linalg.eigh(cov);direction=e[:,:,-1]
        # Only constrain longitudinal surface drift, not radial refitting.
        q,n,_,_,_=closest_surface(axial_anchor,tar_body.vertices[tar_body.faces])
        direction-=n*np.sum(direction*n,axis=1)[:,None]
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
        anchor= torch.as_tensor(axial_anchor,device=device,dtype=src_verts.dtype)
        direction=torch.as_tensor(direction,device=device,dtype=src_verts.dtype)
    hidden=torch.as_tensor(hidden,device=device)
    print("[LoBoFit] source hidden return vertices",int(hidden.sum()),file=sys.stderr,flush=True)
    # Same solver and loss: signed fit feature also covers certified source
    # hidden returns outside a nominal anatomical focus.
    fit_parts=torch.unique(torch.cat((fit_parts.long(),torch.where(hidden)[0])))
    gt_body_fit_sdf=float_numpy_to_tensor(all_sdf[fit_parts.cpu().numpy()],device)
    sel=torch.where(gt_body_fit_sdf < .02)[0]
    gt_sdf_focus=gt_body_fit_sdf[sel]
    fit_focus=fit_parts[sel]
    region_fitness = None
    if regional_fitness:
        from ..region_fitness import RegionFitness
        region_fitness=RegionFitness(src_body,tar_body,float_tensor_to_numpy(src_verts[fit_focus]))
    # Diagnostic option: the existing collision loss must not request an
    # 8mm standoff from an authored sub-millimetre skin-supported layer.
    margin=torch.full((len(src_verts),),.008,device=device,dtype=src_verts.dtype)
    if source_contact_margin:
        exterior=(gt_body_fit_sdf>=0)&(gt_body_fit_sdf<.008)
        margin[fit_parts[exterior]]=gt_body_fit_sdf[exterior].clamp(min=.0004,max=.008)

    margin[hidden]=float_numpy_to_tensor(all_sdf,device)[hidden]
    if iter_update_hits > 0:
        bnn_m = torch.isin(valid_abk_ids, fit_focus)
        bnn_fit_focus = torch.nonzero(bnn_m, as_tuple=False).squeeze(1).to(torch.int32)
        bnn_rm = torch.isin(fit_focus, valid_abk_ids)
        gt_fit_id = torch.nonzero(bnn_rm, as_tuple=False).squeeze(1).to(torch.int32)
        gt_bnn_sdf_focus = gt_sdf_focus[gt_fit_id]
        bone_weight_sum=hit_face_wei.sum().clamp_min(1e-12)
        bone_fitness_weights=hit_face_wei[bnn_fit_focus]
    else:
        bnn_fit_focus = None
        gt_bnn_sdf_focus = None

    dhits_fidx, dhits_pnts, dhits_norms, dhits_weights = None, None, None, None
    dhits_update = False
    distance_weight_sum = distance_fitness_weights = None
    garment_faces = mesh_topo.faces

    num_cc = (iterations - iter_update_hits) // update_factor
    # Each original collision phase still executes. Only advance to its next
    # scheduled collision refresh after two stable position/loss windows.
    # The diagnostic/reference route remains fixed-step by default.
    itt=0; actual=0; phase_start=0; previous=None; previous_loss=None; stable=0
    phases=[]; phase_actual=0
    window=250
    minimum_phase=750
    while itt < iterations:
        phase_end=iter_update_hits if itt<iter_update_hits else min(iterations,iter_update_hits+((itt-iter_update_hits)//num_cc+1)*num_cc)
        if itt==phase_start:
            previous=None;previous_loss=None;stable=0;phase_actual=0
        if itt >= iter_update_hits:
            if (itt - iter_update_hits) % num_cc == 0:
                dhits_update = False

        DeformerOpt.zero_grad()
        fused=None
        if if_opt_w and type(GDeformer) is GarmentDeformer:
            fused=try_deformer_regularized(GDeformer.delta_abk,GDeformer.delta_weight,
                GDeformer.src_abk,GDeformer.ini_weight,GDeformer.joints,GDeformer.joints_ls,
                GDeformer.joints_lx,GDeformer.joints_ly,GDeformer.joints_lz,GDeformer.w_scale)
        if fused is None:
            new_inv = GDeformer(if_opt_w=if_opt_w)
        else:
            new_inv,loss_k,loss_w=fused

        # similarity constraints
        loss_bend = GDeformer.bend_metric(new_inv, mesh_topo, gt_bend_angle, bend_wei)
        loss_laplacian = GDeformer.laplacian_metric(new_inv, lap_opt, gt_delta)
        loss_curve = GDeformer.curve_metric(new_inv, mesh_topo, gt_adj_cos, adj_wei)
        # The reference normal metric is not in the objective. Avoid an
        # unused face-normal autograd graph on every step.
        #loss_selfnn = GDeformer.selfnn_metric(new_inv, mesh_topo, selfnn_f0, selfnn_f1, thred=0.001)
        #loss_tpe = GDeformer.tangent_point_energy(new_inv, mesh_topo)

        # regularization
        if fused is None:
            loss_k = GDeformer.reg_k()
            loss_w = GDeformer.reg_w()

        # collision penalty
        if itt < iter_update_hits:
            loss_collision, sdf = compute_loss_collision(base_verts=hit_body_verts, base_norms=hit_body_norms,
                                                         verts=new_inv[valid_abk_ids, :], d_thre=margin[valid_abk_ids], wei=hit_face_wei,
                                                         weight_sum=bone_weight_sum)
            fit_sdf = sdf[bnn_fit_focus]
            loss_fitness = compute_feats_loss(fit_sdf, gt_bnn_sdf_focus, bone_fitness_weights)
        else:
            if dhits_update is not True:
                dhits_fidx, dhits_pnts, dhits_norms, dhits_weights = tar_body.query_pontential_collision(new_inv)
                distance_weight_sum=dhits_weights.sum().clamp_min(1e-12)
                distance_fitness_weights=dhits_weights[fit_focus]
                if region_fitness is not None:
                    region_points,region_normals,distance_fitness_weights=region_fitness.contacts(
                        new_inv[fit_focus],dhits_fidx[fit_focus],dhits_pnts[fit_focus],
                        dhits_norms[fit_focus],distance_fitness_weights)
                dhits_update = True
            loss_collision, sdf = compute_loss_collision(base_verts=dhits_pnts,
                                                         base_norms=dhits_norms,
                                                         verts=new_inv,
                                                         d_thre=margin, wei=dhits_weights,weight_sum=distance_weight_sum)
            fit_sdf = sdf[fit_focus]
            if region_fitness is not None:
                fit_sdf=((new_inv[fit_focus]-region_points)*region_normals).sum(-1)
            loss_fitness = compute_feats_loss(fit_sdf, gt_sdf_focus, distance_fitness_weights)

        loss = 10 * loss_collision + 1e2 * loss_fitness + \
               1. * loss_bend + 1 * loss_curve + 0.5 * loss_laplacian + \
               1 * loss_k + 1e-2 * loss_w

        if itt % 100 == 0:
            exact_contact.refresh(new_inv)
        loss = loss + 15.0 * exact_contact(new_inv)
        if axial_anchor is not None:
            drift=((new_inv-anchor)*direction).sum(1)
            loss=loss+250.0*drift[~hidden].square().mean()
        if connection is not None:
            loss = loss + 100.0 * connection(new_inv)
        if report is not None and (itt % 500 == 0 or itt == iterations - 1):
            report(itt, loss.detach().item())
        loss.backward()
        DeformerOpt.step()
        actual+=1;phase_actual+=1
        if adaptive and ((itt-phase_start+1)%window==0 or itt+1==phase_end):
            current=new_inv.detach().clone();current_loss=float(loss.detach())
            if previous is not None:
                movement=torch.linalg.vector_norm(current-previous,dim=1)
                p95=float(torch.quantile(movement,.95));maximum=float(movement.max())
                relative=abs(current_loss-previous_loss)/max(abs(previous_loss),abs(current_loss),1e-9)
                stable=stable+1 if p95<=.00015 and maximum<=.001 and relative<=.05 else 0
            previous=current;previous_loss=current_loss
            if stable>=2 and itt-phase_start+1>=minimum_phase and itt+1<phase_end:
                phases.append(dict(start=phase_start,end=phase_end,executed=phase_actual,converged=True))
                itt=phase_end;phase_start=phase_end;continue
        itt+=1
        if itt==phase_end:
            phases.append(dict(start=phase_start,end=phase_end,executed=phase_actual,converged=False))
            phase_start=itt
    if region_fitness is not None:
        print("[Regional fitness] corrected incompatible target contacts:",region_fitness.modified,file=sys.stderr,flush=True)
    if statistics is not None:
        statistics.update(executed=actual,maximum=iterations,adaptive=adaptive,phases=phases)

    new_inv = GDeformer(if_opt_w=if_opt_w).detach()
    new_abk = GDeformer.get_new_abk().detach()
    new_w = GDeformer.get_new_w(if_opt_w=if_opt_w).detach()

    '''resolve intersection with displacement'''
    dhits_pnts, dhits_norms = tar_body.query_nn(new_inv)
    diff = new_inv - dhits_pnts
    dist = (diff * diff).sum(dim=-1)
    dist = torch.sqrt(dist)
    dist = torch.relu(0.008 - dist)
    sel_id = torch.where((dist>0)&(~hidden))[0]
    proj = diff * dhits_norms
    sdf = proj.sum(dim=-1)  # [N]
    cc = torch.relu(0.003 - sdf)
    displace = dhits_norms * cc.unsqueeze(dim=-1)
    rcc_inv = new_inv.detach().clone()
    rcc_inv[sel_id, :] = rcc_inv[sel_id, :] + displace[sel_id, :]

    return rcc_inv, new_inv, new_abk, new_w
