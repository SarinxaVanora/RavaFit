# Adapted from MengZephyr/LoBoFit f7383aab, BSD-3-Clause (see LICENSE).
import torch
from .GarmentDeformer import GarmentDeformer
from .mesh_Geo import LaplacianOperator, MeshTopology
from .object_Handle import BodyMesh, GarmentMesh
from .data_IO import float_numpy_to_tensor, int_numpy_to_tensor, float_tensor_to_numpy
from .Loss_def import compute_feats_loss, compute_loss_collision
from .cpu_deformer import try_deformer_regularized

W_SCALE = 0.1


def optimize_garment_deformer(GDeformer: GarmentDeformer, DeformerOpt, ini_lbs,
                              new_inv: torch.Tensor, src_verts: torch.Tensor,
                              mesh_topo: MeshTopology, lap_opt: LaplacianOperator, fit_parts: torch.Tensor,
                              src_body: BodyMesh, tar_body: BodyMesh,
                              iterations: int, iter_update_hits: int, update_factor: int=3, if_opt_w:bool=True,
                              *, connection=None, report=None, adaptive=False, statistics=None):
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

    gt_body_fit_sdf = \
        src_body.compute_verts_sign_distance(
            float_tensor_to_numpy(src_verts[fit_parts, :]))
    gt_body_fit_sdf = float_numpy_to_tensor(gt_body_fit_sdf, device)
    sel = torch.where(gt_body_fit_sdf < 0.02)[0]
    gt_sdf_focus = gt_body_fit_sdf[sel]
    fit_focus = fit_parts[sel]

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
                                                         verts=new_inv[valid_abk_ids, :], d_thre=0.008, wei=hit_face_wei,
                                                         weight_sum=bone_weight_sum)
            fit_sdf = sdf[bnn_fit_focus]
            loss_fitness = compute_feats_loss(fit_sdf, gt_bnn_sdf_focus, bone_fitness_weights)
        else:
            if dhits_update is not True:
                dhits_fidx, dhits_pnts, dhits_norms, dhits_weights = tar_body.query_pontential_collision(new_inv)
                distance_weight_sum=dhits_weights.sum().clamp_min(1e-12)
                distance_fitness_weights=dhits_weights[fit_focus]
                dhits_update = True
            loss_collision, sdf = compute_loss_collision(base_verts=dhits_pnts,
                                                         base_norms=dhits_norms,
                                                         verts=new_inv,
                                                         d_thre=0.008, wei=dhits_weights,weight_sum=distance_weight_sum)
            fit_sdf = sdf[fit_focus]
            loss_fitness = compute_feats_loss(fit_sdf, gt_sdf_focus, distance_fitness_weights)

        loss = 10 * loss_collision + 1e2 * loss_fitness + \
               1. * loss_bend + 1 * loss_curve + 0.5 * loss_laplacian + \
               1 * loss_k + 1e-2 * loss_w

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
    sel_id = torch.where(dist>0)[0]
    proj = diff * dhits_norms
    sdf = proj.sum(dim=-1)  # [N]
    cc = torch.relu(0.003 - sdf)
    displace = dhits_norms * cc.unsqueeze(dim=-1)
    rcc_inv = new_inv.detach().clone()
    rcc_inv[sel_id, :] = rcc_inv[sel_id, :] + displace[sel_id, :]

    return rcc_inv, new_inv, new_abk, new_w
