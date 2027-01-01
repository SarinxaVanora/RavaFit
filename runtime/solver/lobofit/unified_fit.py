"""Experimental unified shape objective from native source body/garments.

Source shape, anatomical correspondence, coverage and source layer spacing
are solved jointly. No intermediate fit is substituted after optimization.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from surface_distance import closest_surface
import open3d as o3d

def finite_contact_mask(points, host, normals, signs):
    center=host.mean(1)
    delta=points-center
    signed=np.einsum('ij,ij->i',delta,normals)*signs
    tangent=delta-signed[:,None]*signs[:,None]*normals
    radius=np.linalg.norm(host-center[:,None,:],axis=2).max(1)
    return (np.linalg.norm(delta,axis=1)<.05)&(np.linalg.norm(tangent,axis=1)<=radius+.002)

def anatomical_attachment_loss(delta, normals, weight):
    normal_error=np.einsum('ij,ij->i',delta,normals)
    tangent=delta-normal_error[:,None]*normals
    tangent_sq=np.einsum('ij,ij->i',tangent,tangent)
    normal_h=np.sqrt(1+normal_error**2)
    tangent_h=np.sqrt(1+tangent_sq/25)
    value=2.5*np.sum(weight*(normal_h-1+25*(tangent_h-1)))
    grad=2.5*weight[:,None]*(normal_error[:,None]*normals/normal_h[:,None]+tangent/tangent_h[:,None])
    return value,grad

def objective(z,emit,motion=None):
    names=[k[:-2] for k in z if k.endswith('_V')]
    V=np.vstack([z[k+'_V'] for k in names]).astype(float)
    Q=np.vstack([z[k+'_Q'] for k in names]).astype(float)
    gridV=np.asarray(z.get('grid_coordinates',V),dtype=float)
    Anative=np.concatenate([z[k+'_A'] for k in names]).astype(float)
    body_anchor=np.vstack([z[k+'_body_anchor'] for k in names]).astype(float)
    body_weight=np.concatenate([z[k+'_body_confidence'] for k in names]).astype(float)
    body_normal=np.vstack([z[k+'_body_normal'] for k in names]).astype(float)
    body_ids=np.flatnonzero(body_weight>.01)
    body_base=(Q[body_ids]-body_anchor[body_ids])*1000
    body_norm=body_normal[body_ids]

    offset=np.r_[0,np.cumsum([len(z[k+'_V']) for k in names])]
    F=np.vstack([z[k+'_F']+i for k,i in zip(names,offset)])
    S,T=z['S'],z['T']
    # A single grid is shared across EVERY domain; equal source xyz => equal result.
    H=.018
    lo=gridV.min(0)-3*H
    X=(gridV-lo)/H; ij=np.floor(X).astype(int);u=X-ij
    shape=ij.max(0)+5
    stride=np.array([shape[1]*shape[2],shape[2],1])
    def stencils(ij,u):
     b=np.stack([(1-u)**3,3*u**3-6*u**2+4,-3*u**3+3*u**2+3*u+1,u**3],axis=2)/6
     ix=[];w=[]
     for i in range(4):
      for j in range(4):
       for k in range(4):
        ix.append((ij+np.array([i-1,j-1,k-1]))@stride)
        w.append(b[:,0,i]*b[:,1,j]*b[:,2,k])
     return np.array(ix).T,np.array(w).T
    keys,w=stencils(ij,u);active=np.unique(keys);N=len(active)
    B=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(V)),64),np.searchsorted(active,keys).ravel())),shape=(len(V),N))
    coord=np.column_stack(np.unravel_index(active,tuple(shape)))
    def diff(order):
     rows=[];cols=[];vals=[];row=0
     for a,step in enumerate(stride):
      idx=[np.searchsorted(active,active+j*step) for j in range(1,order+1)]
      ok=coord[:,a]+order<shape[a]
      for j,x in enumerate(idx,1):ok&=(x<N)&(active[np.minimum(x,N-1)]==active+j*step)
      ii=np.flatnonzero(ok);n=len(ii);r=np.arange(row,row+n);row+=n
      for j,c in enumerate(([1,-1] if order==1 else [1,-2,1])):
       rows.extend(r);cols.extend(ii if j==0 else idx[j-1][ii]);vals.extend([c]*n)
     return sparse.csr_matrix((vals,(rows,cols)),shape=(row,N))
    D,D2=diff(1),diff(2)
    # Regularization of gradient and curvature of the shape field, maintaining
    # source detail and preventing late independent mesh/boundary corrections.
    R=.04*sparse.eye(N)+.18*(D.T@D)+1.2*(D2.T@D2)
    # Native detail refinement is a second spatial basis, NOT another solve.
    # Both coarse and fine coefficients are optimized together in loss().
    fine_ids=np.flatnonzero(Anative>.01)
    if len(fine_ids):
     oldN=N;oldR=R;oldB=B
     H=.006;lo=gridV[fine_ids].min(0)-3*H
     X=(gridV[fine_ids]-lo)/H;ij=np.floor(X).astype(int);u=X-ij
     shape=ij.max(0)+5;stride=np.array([shape[1]*shape[2],shape[2],1])
     keys,w=stencils(ij,u);active=np.unique(keys);N=len(active)
     coord=np.column_stack(np.unravel_index(active,tuple(shape)))
     Bfine=sparse.csr_matrix(((w*Anative[fine_ids,None]).ravel(),(np.repeat(fine_ids,64),np.searchsorted(active,keys).ravel())),shape=(len(V),N))
     D,D2=diff(1),diff(2)
     Rfine=.06*sparse.eye(N)+.28*(D.T@D)+.9*(D2.T@D2)
     B=sparse.hstack([oldB,Bfine],format='csr');R=sparse.block_diag([oldR,Rfine],format='csr');N+=oldN

    from .native_structural_assemblies import shared_structure_rows
    B=shared_structure_rows(B,np.asarray(z.get('structural_groups',np.full(len(V),-1)),dtype=int),z.get('structural_fixed'))
    enable_continuation=bool(z.get('enable_material_continuation',False))
    chart_authority=np.zeros(len(V))
    if enable_continuation:
        from .source_material_local_basis import extend as extend_material_basis
        B,R,chart_authority=extend_material_basis(B,R,gridV,F,z.get('source_chart_authority',np.zeros(len(V))))
        if z.get('lock_accepted_continuation',False):
            B=sparse.diags(chart_authority)@B
        N=B.shape[1]
        emit(f'Independent source-connected chart coefficients: {N}; certified material vertices {np.count_nonzero(chart_authority>.01)}')
    continuation_authority=np.asarray(z.get('continuation_authority',np.zeros(len(V))),dtype=float)
    source=closest_surface(V,S)
    ratio=np.ptp(T.reshape(-1,3),axis=0)[1]/np.ptp(S.reshape(-1,3),axis=0)[1]
    gap=source[2]*ratio
    near=source[3]<.025
    out=near&(source[2]>=-.00005)
    # Geometrically supported outside vertices. Hold their source-relative gap;
    # free fabric is NOT lured onto the body.
    ids=np.flatnonzero(out);target_gap=np.maximum(gap[ids],.00012)
    # Reverse coverage: homologous body correspondence => rays through actual source
    # garments. Every ordered hit within the supported region adds one inequality.
    p0,q0=z['control_p'],z['control_q']
    sp,sn,_,sd,_=closest_surface(p0,S)
    tp,tn,_,td,_=closest_surface(q0,T)
    good=(sd<.006)&(td<.009)
    sp,sn,tp,tn=[x[good] for x in (sp,sn,tp,tn)]
    scene=o3d.t.geometry.RaycastingScene()
    mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V,dtype=o3d.core.Dtype.Float32),o3d.core.Tensor(F.astype(np.int32)))
    scene.add_triangles(mesh)
    rays=o3d.core.Tensor(np.c_[sp+sn*.00008,sn].astype('f4'))
    hits=scene.list_intersections(rays)
    ri=hits['ray_ids'].numpy(); fi=hits['primitive_ids'].numpy().astype(int);uv=hits['primitive_uvs'].numpy();dist=hits['t_hit'].numpy()+.00008
    keep=(dist>.0001)&(dist<.04)
    ri,fi,uv,dist=[a[keep] for a in (ri,fi,uv,dist)]
    from .coverage_chart_authority import source_visible_rays
    visible=source_visible_rays(z.get('native_S',S),sp,sn,ri,dist,emit)
    ri,fi,uv,dist=[a[visible] for a in (ri,fi,uv,dist)]
    bary=np.c_[1-uv.sum(1),uv]
    PR=sparse.csr_matrix((bary.ravel(),(np.repeat(np.arange(len(fi)),3),F[fi].ravel())),shape=(len(fi),len(V)))
    QF=np.sum(Q[F[fi]]*bary[:,:,None],axis=1)
    from .coverage_chart_authority import ray_authority
    ray_origin,norm,ray_reanchored,ray_goal=ray_authority(V,Q,F,fi,bary,sp,sn,tp,tn,ri,dist,
        z.get('native_S',S),z.get('native_T',T),body_anchor,body_normal,body_weight,ratio,emit)
    base_gap=np.einsum('ij,ij->i',QF-ray_origin,norm)*1000
    goal=ray_goal*1000
    # Original ordered layer spacing enforced at corresponding source ray hits.
    sort=np.lexsort((dist,ri));a,b=sort[:-1],sort[1:]
    keep=(ri[a]==ri[b])&(dist[b]-dist[a]>.00025)
    # Ordered source layer rays constrain common target charts only. A
    # broad ray and a source-certified local ray may not share a plane.
    same=(np.sum(norm[a]*norm[b],axis=1)>.65)&(np.linalg.norm(ray_origin[a]-ray_origin[b],axis=1)<.015)
    keep&=(~(ray_reanchored[a]|ray_reanchored[b]))|same
    a,b=a[keep],b[keep]
    PLR=PR[b]-PR[a];ln=norm[a]
    lbase=np.einsum('ij,ij->i',QF[b]-QF[a],ln)*1000;lgoal=(dist[b]-dist[a])*ratio*1000*.8
    emit(f'Joint fit: {len(V)} vertices, {N} nodes, {len(ids)} contacts, {len(ri)} reverse coverage witnesses, {len(a)} source layer pairs')
    # Actual contact surfaces updated in one nonlinear objective. All terms share
    # source coordinates and are applied simultaneously, no vertex repair after.
    # Source differential geometry, not the raw map, determines the shape
    # objective. Smoothly fit a positive local-scale transform per connected
    # source construction using its full original geometry and mapped support.
    # This provides a broad-region affine transport of creases, while the
    # contact/layer terms decide the target-specific shape.
    from scipy.sparse.csgraph import connected_components
    edge=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
    src_edge=V[edge[:,1]]-V[edge[:,0]]
    edge_len=np.linalg.norm(src_edge,axis=1)
    keep=edge_len>1e-6;edge,src_edge,edge_len=edge[keep],src_edge[keep],edge_len[keep]
    G=sparse.coo_matrix((np.ones(len(edge)),(edge[:,0],edge[:,1])),shape=(len(V),len(V))).tocsr()
    _,lab=connected_components(G,directed=False)
    desired=np.zeros_like(src_edge)
    strength=np.zeros(len(edge))
    for i in np.unique(lab):
     ix=np.flatnonzero(lab==i)
     if len(ix)<3: continue
     rows=np.flatnonzero(lab[edge[:,0]]==i)
     xx=V[ix]-np.mean(V[ix],axis=0);yy=Q[ix]-np.mean(Q[ix],axis=0)
     A=np.linalg.solve(xx.T@xx+np.eye(3)*1e-7,xx.T@yy+np.eye(3)*1e-7*ratio)
     U,ss,W=np.linalg.svd(A);ss=np.clip(ss,ratio*.35,ratio*2.4)
     A=U@np.diag(ss)@W
     if np.linalg.det(A)<0:A=np.eye(3)*ratio
     # Near-body fabric should preserve the differential of its actual
     # anatomical transfer, not fight it with a whole-component affine.
     # Smoothly transition to the source construction's shape prior away
     # from the skin. Both are source-derived, with no slot/item labels.
     d=np.mean(source[3][edge[rows]],axis=1)
     t=np.clip((d-.006)/.025,0,1);t=t*t*(3-2*t)
     mapped_edge=Q[edge[rows,1]]-Q[edge[rows,0]]
     desired[rows]=mapped_edge*(1-t[:,None])+(src_edge[rows]@A)*t[:,None]
     # Loosely supported construction has stronger source-shape authority.
     distance=np.mean(source[3][edge[rows]],axis=1)
     free=np.clip((distance-.004)/.025,0,1)
     strength[rows]=.65+8*free
    PE=sparse.csr_matrix((np.tile([-1.,1.],len(edge)),(np.repeat(np.arange(len(edge)),2),edge.ravel())),shape=(len(edge),len(V)))
    Ebase=(Q[edge[:,1]]-Q[edge[:,0]]-desired)*1000
    # Normalize edge units so high-resolution parts aren't overrepresented.
    strength*=np.minimum(.012/np.maximum(edge_len,.002),3.)
    C=np.zeros((N,3));log=[]
    # Native distal registration is now a real anatomical correspondence
    # term inside the same fit, rather than a post-solve repair. Its local
    # differential shape is stronger than the broad component affine prior.
    areg=Anative.copy()
    aedge=np.mean(areg[edge],axis=1)
    Ebase*=1-aedge[:,None]
    strength*=1+2*aedge
    anchor_weight=areg*8
    anchor_ids=np.flatnonzero(anchor_weight>.002)

    # Triangle interiors/edge midpoints are part of the SAME objective.
    # The old point-only representation could have outside corners while
    # the actual surface cut through the target skin. Work with real native
    # retained surfaces if available, not only fitting reference proxies.
    facet_bary=np.asarray([[1/3,1/3,1/3],[.5,.5,0],[0,.5,.5],[.5,0,.5]],dtype=float)
    sample_face=np.repeat(np.arange(len(F)),len(facet_bary))
    sample_bary=np.tile(facet_bary,(len(F),1))
    PV=np.einsum('ni,nij->nj',sample_bary,V[F[sample_face]])
    PQ=np.einsum('ni,nij->nj',sample_bary,Q[F[sample_face]])
    # Full reference skin plus exact retained native surfaces supplied
    # from original model selections. Do not approximate native contact by
    # pre-existing fitted geometry or target underwear.
    SN=z.get('native_S',S);TN=z.get('native_T',T)
    source_probe=closest_surface(PV,SN)
    seed_probe=closest_surface(PQ,TN)
    # An independently verified source material chart which already sits
    # outside the actual native target is position-constrained, within a
    # finite physical trust radius; unconstrained free fabric remains free.
    from .anatomical_chart_trust import build as build_chart,loss as chart_loss
    PT,tn_chart,w_chart,rt_chart,rn_chart=build_chart(V,F,PV,PQ,source_probe,seed_probe,
        sample_face,sample_bary,z['registered_body_tri'],SN,TN,
        np.concatenate([z[k+'_local_contact_confidence'] for k in names]),body_normal)
    emit(f'Native anatomical chart trust: {PT.shape[0]} source-supported facet rows.')
    # Source-visible facet samples only. Include any true target-near
    # triangle even if it is loose in the source. The near-source target
    # clearance requirement is a barrier, never a shape-snapping force.
    keep=(source_probe[2]>=-.00005)&((source_probe[3]<.025)|(seed_probe[3]<.025))
    # Native skin cutaways are open surfaces. Their nearest edge can report
    # a false inward sign on visibly exterior source cloth. Source visibility
    # from the same full-body reference direction is direct evidence; include
    # those source-visible material points when they contact target anatomy.
    # Do not hide any target skin or alter a garment after the common solve.
    from .source_visibility import source_visibility
    ambiguous=np.flatnonzero((~keep)&(seed_probe[3]<.025)&(source_probe[2]<-.00005))
    if len(ambiguous):
        tri=V[F[sample_face[ambiguous]]]
        fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        fn/=np.maximum(np.linalg.norm(fn,axis=1)[:,None],1e-12)
        visible=source_visibility(PV[ambiguous],fn,S,SN)
        keep[ambiguous[visible]]=True
        emit(f'Source-visible fabric over native cutaways: {visible.sum()} additional certified facets')
    sample_face=sample_face[keep];sample_bary=sample_bary[keep];PQ=PQ[keep]
    PF=sparse.csr_matrix((sample_bary.ravel(),(np.repeat(np.arange(len(sample_face)),3),F[sample_face].ravel())),shape=(len(sample_face),len(V)))
    fgoal=np.minimum(np.maximum(source_probe[2][keep]*ratio,.0002),.0006)*1000
    # Deep native source-relative facet intersections are actual constraint
    # failures, even if a reverse body-envelope witness is unavailable.
    # Only clearly exterior, close original material participates in the
    # augmented Lagrange active set; the ordinary facet term handles all
    # less-certain or minor contacts with its existing physical margin.
    native_certified=(source_probe[2][keep]>=-.00005)&(source_probe[3][keep]<.014)
    facet_dual=np.zeros(len(PQ));facet_prev_norm=np.zeros((len(PQ),3));facet_rho=20.
    emit(f'Native facet clearance: {len(PQ)} source-certified triangle witnesses')
    # Source-near garment-to-garment relationships: exact closest host
    # triangle identity and barycentric attachment. Signed source spacing
    # follows that host's deformed normal within the same objective.
    vi=[];li=[];lb=[];lg=[];lw=[]
    face_offsets=np.r_[0,np.cumsum([len(z[k+'_F']) for k in names])]
    for m in range(len(names)):
        verts=np.arange(offset[m],offset[m+1])
        others=np.r_[np.arange(face_offsets[m]),np.arange(face_offsets[m+1],len(F))]
        if not len(others):continue
        cp,nn,sg,dist,fi=closest_surface(V[verts],V[F[others]],max_distance=.004)
        valid=(dist<.004)&(dist>.000025)
        # Source-authored contacts are continuous and generic. Soft signed
        # offset terms avoid rigidly fusing nearby but distinct fabric.
        if not valid.any():continue
        layer_ids=verts[valid];tri=F[others[fi[valid]]];a=V[tri[:,0]]
        e=V[tri[:,1]]-a;h=V[tri[:,2]]-a;w=cp[valid]-a
        ee=np.sum(e*e,1);hh=np.sum(h*h,1);eh=np.sum(e*h,1);we=np.sum(w*e,1);wh=np.sum(w*h,1)
        den=ee*hh-eh*eh
        b1=np.divide(hh*we-eh*wh,den,out=np.zeros_like(we),where=den>1e-20)
        b2=np.divide(ee*wh-eh*we,den,out=np.zeros_like(wh),where=den>1e-20)
        bar=np.clip(np.c_[1-b1-b2,b1,b2],0,1);bar/=np.maximum(bar.sum(1)[:,None],1e-12)
        vi.extend(layer_ids);li.extend(tri);lb.extend(bar)
        lg.extend(sg[valid]*ratio*1000);lw.extend((1-dist[valid]/.004)**2)
    vi=np.asarray(vi,dtype=int);li=np.asarray(li,dtype=int).reshape(-1,3);lb=np.asarray(lb).reshape(-1,3);lg=np.asarray(lg);lw=np.asarray(lw)
    PH=sparse.csr_matrix((lb.ravel(),(np.repeat(np.arange(len(li)),3),li.ravel())),shape=(len(li),len(V)))
    PL=sparse.csr_matrix((np.ones(len(vi)),(np.arange(len(vi)),vi)),shape=(len(vi),len(V)))-PH
    layerBase=(Q[vi]-np.einsum('ni,nij->nj',lb,Q[li]))*1000
    emit(f'Local source layer contacts: {len(vi)} paired source garment/host witnesses')

    # Dynamic layer contact witnesses: nearest fitted layer triangle is
    # accepted as a constraint only when the SAME original source faces
    # certify a separated, nearby layer relation. Both points remain
    # variables of the shared field. Do not hide source-authored overlaps.
    def layer_constraints(current):
        vids=[];pfaces=[];barrows=[];signs=[];goals=[];weights=[]
        for m in range(len(names)):
            vv=np.arange(offset[m],offset[m+1])
            oth=np.r_[np.arange(face_offsets[m]),np.arange(face_offsets[m+1],len(F))]
            if not len(oth):continue
            # Query actual target garment triangles, not body labels.
            cp,nn,ts,td,fi=closest_surface(current[vv],current[F[oth]],max_distance=.008)
            # Near-target contacts only: avoid pulling separated layers in
            # or creating constraints on unrelated anatomical regions.
            near=(td<.008)
            if not near.any():continue
            ids0=vv[near];ft=F[oth[fi[near]]];a=current[ft[:,0]]
            u=current[ft[:,1]]-a;v=current[ft[:,2]]-a;w=cp[near]-a
            uu=np.sum(u*u,1);uv=np.sum(u*v,1);vv2=np.sum(v*v,1);wu=np.sum(w*u,1);wv=np.sum(w*v,1);den=uu*vv2-uv*uv
            b1=np.divide(vv2*wu-uv*wv,den,out=np.zeros_like(wu),where=den>1e-20)
            b2=np.divide(uu*wv-uv*wu,den,out=np.zeros_like(wv),where=den>1e-20)
            b=np.clip(np.c_[1-b1-b2,b1,b2],0,1);b/=np.maximum(b.sum(1)[:,None],1e-12)
            src_host=np.einsum('ni,nij->nj',b,V[ft]);src_n=np.cross(V[ft[:,1]]-V[ft[:,0]],V[ft[:,2]]-V[ft[:,0]])
            src_n/=np.maximum(np.linalg.norm(src_n,axis=1)[:,None],1e-12)
            delta0=V[ids0]-src_host;source_dist=np.linalg.norm(delta0,axis=1);source_s=np.einsum('ij,ij->i',delta0,src_n)
            # If the source had a clear signed separation on the matching
            # host patch, preserve its side. Avoid enforcing accidental
            # coplanar/overlapping source surfaces or distant contacts.
            valid=(source_dist<.045)&(np.abs(source_s)>.00035)&(np.abs(source_s)/np.maximum(source_dist,1e-8)>.3)
            # Shared seam points, zero-clearance authored joins and
            # intentional same-position fabric are naturally excluded.
            if not valid.any():continue
            sign=np.sign(source_s[valid])
            penetration=ts[near][valid]*sign
            use=(penetration<.0015)
            ids0,ft,b,sign,sg,sd=ids0[valid][use],ft[valid][use],b[valid][use],sign[use],source_s[valid][use],source_dist[valid][use]
            if not len(ids0):continue
            vids.extend(ids0);pfaces.extend(ft);barrows.extend(b);signs.extend(sign)
            goals.extend(np.minimum(np.abs(sg)*ratio,.0012)*1000)
            weights.extend(np.clip((.045-sd)/.025,0,1))
        ids0=np.asarray(vids,dtype=int);ft=np.asarray(pfaces,dtype=int).reshape(-1,3);b=np.asarray(barrows,dtype=float).reshape(-1,3)
        sign=np.asarray(signs);goal=np.asarray(goals);w=np.asarray(weights)
        if not len(ids0):
            return sparse.csr_matrix((0,len(V))),np.empty((0,3)),np.empty(0),np.empty(0)
        PH=sparse.csr_matrix((b.ravel(),(np.repeat(np.arange(len(ft)),3),ft.ravel())),shape=(len(ft),len(V)))
        PZ=sparse.csr_matrix((np.ones(len(ids0)),(np.arange(len(ids0)),ids0)),shape=(len(ids0),len(V)))-PH
        normal=np.cross(current[ft[:,1]]-current[ft[:,0]],current[ft[:,2]]-current[ft[:,0]])
        normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
        return PZ,normal*sign[:,None],goal,w
    PZ=sparse.csr_matrix((0,len(V)));zn=np.empty((0,3));zg=np.empty(0);zw=np.empty(0)
    # Actual transverse layer triangle intersections which did NOT exist
    # in the original source. Source triangle/host plane sign establishes a
    # local ordering certificate, avoiding garment-specific rules or
    # attempts to eliminate intentional authored intersecting features.
    from surface_distance import crossings
    source_pair_cache={}
    active_triangles={}
    def triangle_layer_constraints(current):
        all_v=[];all_h=[];all_sign=[]
        for i in range(len(names)):
            alo,ahi=face_offsets[i:i+2];fa=F[alo:ahi]
            ca=current[fa]
            if not len(ca):continue
            for j in range(i,len(names)):
                blo,bhi=face_offsets[j:j+2];fb=F[blo:bhi];cb=current[fb]
                if not len(cb) or (ca.max((0,1))<cb.min((0,1))).any()or(cb.max((0,1))<ca.min((0,1))).any():continue
                x=crossings(ca,cb)
                if i==j and len(x):x=x[x[:,0]<x[:,1]]
                if not len(x):continue
                if (i,j) not in source_pair_cache:
                    orig=crossings(V[fa],V[fb])
                    if i==j and len(orig):orig=orig[orig[:,0]<orig[:,1]]
                    source_pair_cache[i,j]=set(map(tuple,orig.tolist()))
                x=np.asarray([z for z in x if tuple(z)not in source_pair_cache[i,j]],dtype=int).reshape(-1,2)
                if not len(x):continue
                aa,bb=fa[x[:,0]],fb[x[:,1]]
                for face,host in [(aa,bb),(bb,aa)]:
                    sv=V[face];sh=V[host]
                    hn=np.cross(sh[:,1]-sh[:,0],sh[:,2]-sh[:,0]);hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1e-12)
                    d=sv-sh.mean(1)[:,None,:]
                    sd=np.einsum('nkj,nj->nk',d,hn)
                    same=(sd.min(1)>.00012)|(sd.max(1)<-.00012)
                    close=np.linalg.norm(sv.mean(1)-sh.mean(1),axis=1)<.12
                    # Do not impose an artificial order on source edge
                    # joins, broad distant layers or ambiguous plane sides.
                    use=same&close
                    face,host,sgn=face[use],host[use],np.sign(sd[use].mean(1))
                    if not len(face):continue
                    all_v.extend(face.ravel());all_h.extend(np.repeat(host,3,axis=0));all_sign.extend(np.repeat(sgn,3))
        ids=np.asarray(all_v,dtype=int);host=np.asarray(all_h,dtype=int).reshape(-1,3);sgn=np.asarray(all_sign)
        # Do not repeatedly abandon accepted source-order constraints.
        # A solved witness remains active while the original identified
        # host triangle remains nearby in the target. This is an internal
        # active-set constrained fit, not a subsequent repair.
        if len(ids):
            key=np.c_[ids,host,sgn.astype(int)]
            for row in np.unique(key,axis=0):active_triangles.setdefault(tuple(row),0.)
        if not active_triangles:return sparse.csr_matrix((0,len(V))),np.empty((0,3)),np.empty(0),[]
        keys=list(active_triangles)
        k=np.asarray(keys,dtype=int);ids=k[:,0];host=k[:,1:4];sgn=k[:,4]
        q=current[host];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
        dist=np.linalg.norm(current[ids]-q.mean(1),axis=1)
        side=np.einsum('ij,ij->i',current[ids]-q.mean(1),n)*sgn
        # A triangle plane is infinite, but its actual contact is not.
        # A stale plane must never drag an unrelated surface across a body.
        # Evaluate the tangential projection against the finite source-
        # certified host triangle's local scale. Retire its dual when it
        # ceases to be a neighbourhood contact (rather than keep it active
        # forever solely because its infinite-plane sign is negative).
        keep=finite_contact_mask(current[ids],q,n,sgn)
        for key,ok in zip(keys,keep):
            if not ok:active_triangles.pop(key,None)
        ids,host,sgn,n=ids[keep],host[keep],sgn[keep],n[keep]
        keys=[key for key,ok in zip(keys,keep)if ok]
        PH=sparse.csr_matrix((np.full(len(ids)*3,1/3),(np.repeat(np.arange(len(ids)),3),host.ravel())),shape=(len(ids),len(V)))
        PM=sparse.csr_matrix((np.ones(len(ids)),(np.arange(len(ids)),ids)),shape=(len(ids),len(V)))-PH
        dual=np.asarray([active_triangles[key]for key in keys])
        return PM,n*sgn[:,None],dual,keys
    PM=sparse.csr_matrix((0,len(V)));mn=np.empty((0,3));dual=np.empty(0);active_keys=[]

    from .body_volume_active import SourceExteriorVolume
    volume=SourceExteriorVolume(V,F,SN,TN,face_offsets,Q=Q,local_confidence=np.concatenate([z[k+'_local_contact_confidence'] for k in names]),body_anchor=body_anchor,body_normal=body_normal,emit=emit)
    # Equilibrate latent field coefficients to the local observation mass.
    # A dense distal garment should not starve a sparse exterior constraint
    # of optimizer progress simply because their numerical scales differ.
    Bsquare=B.multiply(B).tocsr()
    regdiag=2*R.diagonal()
    vrho=20.
    MP=sparse.csr_matrix((0,3*len(V)));mpbase=np.empty(0);mpdual=np.empty(0);mprho=12.
    from .source_hinge_authority import SourceHingeAuthority
    hinge=SourceHingeAuthority(V,F,face_offsets,ratio) if enable_continuation else None
    for outer in range(8):
     current=Q+B@C/1000
     if hinge is not None:
      hinge_count,hinge_max=hinge.update(current*1000)
      hinge.linearize(Q*1000,B@C)
      emit(f"Source material fold active set: {hinge_count} excessive hinges, maximum excess {hinge_max:.1f} deg")
     if motion is not None and outer in (3,6):
      MP,mpbase=motion.update(current,B@C);mpdual=np.zeros(len(mpbase))
     PVOL,vnorm,vbase,vdual,vkeys=volume.update(current,Q)
     emit(f'Native exterior volume active constraints: {len(vkeys)}')
     initial_vgap=vbase+np.einsum('ij,ij->i',PVOL@(B@C),vnorm)
     initial_deficit=np.maximum(0.,-initial_vgap)
     initial_rms=float(np.sqrt(np.mean(initial_deficit**2))) if len(initial_deficit) else 0.
     if outer in (0,3,6):
      PM,mn,dual,active_keys=triangle_layer_constraints(current)
      emit(f'Actual introduced source-certified triangle constraints: {len(mn)}')
      PZ,zn,zg,zw=layer_constraints(current)
      emit(f'Current source-certified layer collision witnesses: {len(zg)}')
     zbase=np.einsum('ij,ij->i',PZ@Q*1000,zn)-zg
     mbase=np.einsum('ij,ij->i',PM@Q*1000,mn)-.12
     cp,nn,sg,dd,_=closest_surface(current[ids],T)
     # low weight on the positive clearance matching term, high weight for
     # significant intrusion; use true native surface witness, not an envelope.
     qbase=np.einsum('ij,ij->i',Q[ids]-cp,nn)*1000
     tg=target_gap*1000
     cfacet=PQ+PF@(B@C)/1000
     fpoint,fnormal,_,_,_=closest_surface(cfacet,TN)
     fbase=np.einsum('ij,ij->i',PQ-fpoint,fnormal)*1000
     fstart=fbase+np.einsum('ij,ij->i',PF@(B@C),fnormal)-fgoal
     # Retain only finite local witnesses whose actual target normal has
     # not changed side; a stale multiplier must not pull cloth sideways.
     agree=np.einsum('ij,ij->i',facet_prev_norm,fnormal)>.5
     facet_dual[~agree]=0.
     want=native_certified&((fstart<-3.)|(facet_dual>0))
     ii=np.flatnonzero(want);order=ii[np.argsort(fstart[ii])];_,first=np.unique(sample_face[order],return_index=True);active=order[first]
     retained=np.zeros(len(PQ),bool);retained[active]=True;facet_dual[~retained]=0.
     FA=PF[active];FN=fnormal[active];FB=fbase[active]-fgoal[active];FD=facet_dual[active]
     facet_prev_norm=fnormal.copy()
     emit(f'Deep native source-certified facet active constraints: {len(active)}')
     tface=current[li]
     lnorm=np.cross(tface[:,1]-tface[:,0],tface[:,2]-tface[:,0]);lnorm/=np.maximum(np.linalg.norm(lnorm,axis=1)[:,None],1e-12)
     lq=np.einsum('ij,ij->i',layerBase,lnorm)-lg
     def loss(x):
      c=x.reshape(N,3)
      delta=B@c
      proj=np.einsum('ij,ij->i',delta[ids],nn)
      d=qbase+proj-tg
      # Huber attachment matching, stronger physical outside constraint
      sqrt_d=np.sqrt(1+d*d);h=sqrt_d-1;g=d/sqrt_d
      neg=np.minimum(qbase+proj-np.minimum(tg,.22),0)
      r=base_gap+np.einsum('ij,ij->i',PR@delta,norm)-goal
      rn=np.minimum(r,0)
      l=lbase+np.einsum('ij,ij->i',PLR@delta,ln)-lgoal;lnn=np.minimum(l,0)
      facet_projection=np.einsum('ij,ij->i',PF@delta,fnormal)
      facet_gap=fbase+facet_projection-fgoal
      facet_neg=np.minimum(facet_gap,0)
      fa_gap=FB+facet_projection[active]
      fa_neg=np.minimum(fa_gap-FD/facet_rho,0.)
      fa_val=.5*facet_rho*(fa_neg@fa_neg)
      fw=2.5+outer*2
      local_gap=lq+np.einsum('ij,ij->i',PL@delta,lnorm)
      # Source-contact spacing is a robust penalty with bounded influence.
      # When source pieces intentionally intersect, sign/spacing are kept.
      lscaled=np.sqrt(1+local_gap*local_gap)-1
      local_val=2.5*np.sum(lw*lscaled)
      local_grad=2.5*lw*local_gap/np.sqrt(1+local_gap*local_gap)
      zneg=np.minimum(zbase+np.einsum('ij,ij->i',PZ@delta,zn),0)
      zweight=4+2*outer
      zval=zweight*np.sum(zw*zneg*zneg)
      zgrad=2*zweight*zw*zneg
      mgap=mbase+np.einsum('ij,ij->i',PM@delta,mn)
      rho=20.
      mneg=np.minimum(mgap-dual/rho,0)
      mval=.5*rho*(mneg@mneg)
      mgrad=rho*mneg
      vgap=vbase+np.einsum('ij,ij->i',PVOL@delta,vnorm)
      vneg=np.minimum(vgap-vdual/vrho,0.)
      vval=.5*vrho*(vneg@vneg)
      mpgap=mpbase+MP@delta.ravel()
      mpneg=np.minimum(mpgap-mpdual/mprho,0.)
      mpval=.5*mprho*(mpneg@mpneg)

      rc=R@c
      anchor_delta=delta[anchor_ids]
      bd=body_base+delta[body_ids]
      # Robust true-anatomical attachment term. It constrains the location
      # of a source-contact point, not just distance to an arbitrary nearest
      # target surface. Unconstrained free fabric still follows source shape.
      # Contact must retain its material coordinate on the body.
      # Normal displacement can relax for physical clearance; tangential
      # drift cannot be traded away for clearance from an unrelated patch.
      bval,bgrad=anatomical_attachment_loss(bd,body_norm,body_weight[body_ids])

      chart_val,chart_grad=chart_loss(PT@delta,tn_chart,w_chart,rt_chart,rn_chart)
      anchor_grad=anchor_weight[anchor_ids,None]*anchor_delta
      er=Ebase+PE@delta
      eg=strength[:,None]*er
      val=.2*h.sum()+(2+outer*3)*(neg@neg)+.9*(rn@rn)+1.4*(lnn@lnn)+(rc*c).sum()+(eg*er).sum()+(anchor_grad*anchor_delta).sum()+fw*(facet_neg@facet_neg)+local_val+zval+bval+mval+vval+mpval+chart_val+fa_val
      vg=np.zeros_like(delta)
      vg[ids]+=(.2*g+(4+outer*6)*neg)[:,None]*nn
      vg[anchor_ids]+=2*anchor_grad
      vg[body_ids]+=bgrad
      vg+=PT.T@chart_grad
      vg+=PR.T@((1.8*rn)[:,None]*norm)
      vg+=PLR.T@((2.8*lnn)[:,None]*ln)
      vg+=2*(PE.T@eg)
      vg+=2*fw*(PF.T@(facet_neg[:,None]*fnormal))
      vg+=FA.T@((facet_rho*fa_neg)[:,None]*FN)
      vg+=PL.T@(local_grad[:,None]*lnorm)
      vg+=PZ.T@(zgrad[:,None]*zn)
      vg+=PM.T@(mgrad[:,None]*mn)
      vg+=PVOL.T@((vrho*vneg)[:,None]*vnorm)
      vg+=(MP.T@(mprho*mpneg)).reshape(-1,3)
      # Strong original chart placement is source-certified and only receives
      # a local smooth fit displacement within the common physical objective.
      if hinge is not None:
       val+=4*np.sum(chart_authority[:,None]*delta*delta)+6*np.sum(continuation_authority[:,None]*delta*delta);vg+=(8*chart_authority+12*continuation_authority)[:,None]*delta
       hinge_val,hinge_grad=hinge.linear_loss(delta)
       val+=hinge_val;vg+=hinge_grad
      grad=B.T@vg+2*rc
      return val,grad.ravel()
     # Diagonal Gauss-Newton mass majorant from each residual's existing
     # linear operator, not a different energy or a rest-geometry repair.
     # Signed sparse rows are bounded by absolute row mass; use the same
     # objective on the resulting dimensionless variables.
     mass=np.zeros(len(V));mass[ids]+=4+outer*6+.2
     mass[anchor_ids]+=2*anchor_weight[anchor_ids];mass[body_ids]+=2.5*body_weight[body_ids]
     def observe(A,w):
      if not A.shape[0]:return
      a=abs(A);mass[:]+=a.T@(np.asarray(w)*np.asarray(a.sum(axis=1)).ravel())
     observe(PR,1.8);observe(PLR,2.8);observe(PE,2*strength);observe(PF,2*(2.5+outer*2));observe(FA,facet_rho);observe(PL,2.5*lw);observe(PZ,2*(4+2*outer)*zw);observe(PM,20.);observe(PVOL,vrho);observe(PT,2*w_chart)
     if MP.shape[0]:
      mpa=abs(MP);mass+=np.asarray(mpa.T@(mprho*np.asarray(mpa.sum(axis=1)).ravel())).reshape(-1,3).sum(1)
     if hinge is not None:mass+=hinge.mass(len(V))+8*chart_authority+12*continuation_authority
     invmass=1/np.sqrt(np.maximum(regdiag+Bsquare.T@mass,.05));scaled=invmass[:,None]
     base_C=C.copy()
     def scaled_loss(y):
      value,grad=loss((base_C+y.reshape(N,3)*scaled).ravel())
      return value,(grad.reshape(N,3)*scaled).ravel()
     res=minimize(scaled_loss,np.zeros(N*3),jac=True,method='L-BFGS-B',options={'maxiter':28,'ftol':1e-8,'maxcor':6})
     C=base_C+res.x.reshape(N,3)*scaled
     if hinge is not None:
      fold_residual=hinge.linear_dual(B@C,Q*1000+B@C)
      emit(f"Source material fold residual RMS {fold_residual:.3f} mm")
     if len(active):
      gap=FB+np.einsum('ij,ij->i',FA@(B@C),FN)
      facet_dual[active]=np.maximum(0.,FD-facet_rho*gap)
      rr=np.maximum(-gap,0.);rms=float(np.sqrt(np.mean(rr*rr)));initial=float(np.sqrt(np.mean(np.maximum(-fstart[active],0.)**2)))
      emit(f'Deep native facet residual RMS {initial:.3f} to {rms:.3f} mm; max {rr.max(initial=0):.3f} mm')
      if rms>1 and rms>.7*initial:facet_rho=min(facet_rho*1.5,160.)
     mgap=mbase+np.einsum('ij,ij->i',PM@(B@C),mn)
     dual=np.maximum(0,dual-20*mgap)
     for key,value in zip(active_keys,dual):active_triangles[key]=float(value)
     vgap=vbase+np.einsum('ij,ij->i',PVOL@(B@C),vnorm)
     deficit=np.maximum(-vgap,0.)
     residual_rms=float(np.sqrt(np.mean(deficit**2))) if len(deficit) else 0.
     volume.update_dual(vkeys,vgap,vrho)
     if len(mpbase):
      mpgap=mpbase+MP@(B@C).ravel();mpdual=np.maximum(0,mpdual-mprho*mpgap)
      r=np.maximum(-mpgap,0);rr=float(np.sqrt(np.mean(r*r)))
      emit(f'Unified native pose residual RMS {rr:.3f} mm; max {r.max(initial=0):.3f} mm; penalty {mprho:g}')
      if rr>.25:mprho=min(mprho*1.5,54.)
     emit(f'Native volume residual RMS {initial_rms:.3f} to {residual_rms:.3f} mm; max {deficit.max(initial=0):.3f} mm; multiplier penalty {vrho:g}; inner {res.nit}')
     # Standard augmented-Lagrangian residual balancing: when the same
     # active observations did not reduce violation sufficiently, raise
     # their penalty instead of silently accepting persistent penetration.
     if residual_rms>.2 and residual_rms>.75*initial_rms:vrho=min(vrho*2,320.)

     new=Q+B@C/1000
     emit(f'Joint fit iteration {outer+1}: objective {float(res.fun):.4g}, max displacement {np.linalg.norm(new-Q,axis=1).max()*1000:.3f} mm')
    Qfinal=(Q+B@C/1000).astype('f4')
    result={k:Qfinal[offset[i]:offset[i+1]] for i,k in enumerate(names)}
    return result,dict(driver="unified_anatomical_objective",source_vertices=len(V),field_nodes=N,source_contact_vertices=len(ids),coverage_witnesses=len(ri),layer_pairs=len(a),native_pose_objective=None if motion is None else motion.history)

def smooth_body_map(p,q,V,emit):
    """Robust coherent anatomical prior, from source skin controls only.

    A positive broad affine + regularized cubic source-space spline
    filters noisy point correspondence rather than transferring its
    individual jagged errors to cloth. Actual target contact and layer
    constraints remain part of the subsequent common fitting objective.
    """
    from scipy.sparse.linalg import spsolve
    c=p.mean(0);y=q.mean(0);x=p-c;h=q-y
    A=np.linalg.solve(x.T@x+1e-6*np.eye(3),x.T@h);U,ss,VT=np.linalg.svd(A)
    A=U@np.diag(np.clip(ss,.3,3))@VT
    if np.linalg.det(A)<=0:A=np.eye(3)*(np.ptp(q[:,1])/np.ptp(p[:,1]))
    def base(v):return (v-c)@A+y
    P=np.vstack([p,V]);H=float(np.clip(np.ptp(p[:,1])*.018,.014,.04))
    lo=P.min(0)-3*H;X=(P-lo)/H;ij=np.floor(X).astype(int);u=X-ij
    shape=ij.max(0)+5;stride=np.array([shape[1]*shape[2],shape[2],1])
    basis=np.stack([(1-u)**3,3*u**3-6*u**2+4,-3*u**3+3*u**2+3*u+1,u**3],axis=2)/6
    keys=[];w=[]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                keys.append((ij+np.array([i-1,j-1,k-1]))@stride)
                w.append(basis[:,0,i]*basis[:,1,j]*basis[:,2,k])
    keys=np.asarray(keys).T;w=np.asarray(w).T;active=np.unique(keys);N=len(active)
    B=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(P)),64),np.searchsorted(active,keys).ravel())),shape=(len(P),N))
    Bp=B[:len(p)];Bv=B[len(p):]
    coord=np.column_stack(np.unravel_index(active,tuple(shape)))
    def diff(order):
        rows=[];cols=[];vals=[];row=0
        for a,step in enumerate(stride):
            idx=[np.searchsorted(active,active+j*step) for j in range(1,order+1)]
            ok=coord[:,a]+order<shape[a]
            for j,z in enumerate(idx,1):ok&=(z<N)&(active[np.minimum(z,N-1)]==active+j*step)
            ii=np.flatnonzero(ok);n=len(ii);rr=np.arange(row,row+n);row+=n
            for j,v in enumerate(([1,-1] if order==1 else [1,-2,1])):
                rows.extend(rr);cols.extend(ii if j==0 else idx[j-1][ii]);vals.extend([v]*n)
        return sparse.csr_matrix((vals,(rows,cols)),shape=(row,N))
    D,D2=diff(1),diff(2)
    R=.002*sparse.eye(N)+.04*(D.T@D)+.16*(D2.T@D2)
    d=q-base(p);ww=np.ones(len(p));C=np.zeros((N,3))
    for i in range(4):
        hessian=Bp.T@Bp.multiply(ww[:,None])+R
        C=spsolve(hessian.tocsc(),Bp.T@(d*ww[:,None]))
        residual=np.linalg.norm(Bp@C-d,axis=1)
        ww=np.minimum(1,.004/np.maximum(residual,1e-8))
    emit(f'Coherent body spline prior: {N} nodes; median native control discrepancy {np.median(residual)*1000:.2f} mm')
    return (base(V)+Bv@C).astype('f4')


def fit_domains(source,target,domains,pose=None,pose_owners=(),progress=None,native_s=None,native_t=None,motion=None,native_source_entries=(),motion_records=None):
    from .authored_body_field import build
    from scipy.spatial import cKDTree
    from .native_distal_skin_field import build as distal
    from .posed_region_shape import transport
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    emit=progress or (lambda m:None)
    field=build(source,target,emit)
    S=source.vertices[source.faces];T=target.vertices[target.faces]
    p,q=field.control_pairs
    from .anatomical_surface_features import align_feature_controls
    q,feature_p,feature_q,_,_=align_feature_controls(p,q,S,T,source.native_points,target.native_points,emit)
    if len(feature_p):
        p=np.vstack([p,feature_p]).astype('f4');q=np.vstack([q,feature_q]).astype('f4')
    from .anatomical_symmetry import symmetric_controls
    fit_p,fit_q=symmetric_controls(p,q,S,T,source.native_points,target.native_points,emit)
    z=dict(S=S,T=T,control_p=p.copy(),control_q=q.copy())
    if native_s is not None and native_t is not None:z.update(native_S=native_s,native_T=native_t)
    ys=np.linspace(np.quantile(p[:,1],.005),np.quantile(p[:,1],.995),45)
    h=(ys[-1]-ys[0])/25
    rows=[]
    for y in ys:
        ids=np.flatnonzero(np.abs(p[:,1]-y)<h)
        if len(ids)<25:continue
        a,b=p[ids],q[ids]
        xa=np.quantile(a[:,[0,2]],[.08,.92],axis=0);xb=np.quantile(b[:,[0,2]],[.08,.92],axis=0)
        ca=xa.mean(0);cb=xb.mean(0)
        scale=np.clip(np.diff(xb,axis=0)[0]/np.maximum(np.diff(xa,axis=0)[0],.008),.25,3)
        rows.append([y,np.median(b[:,1]),*ca,*cb,*scale])
    if len(rows)<4:raise ValueError("Not enough anatomy-backed cross sections for an authored source envelope")
    r=np.array(rows);r[:,1:]=gaussian_filter1d(r[:,1:],1.6,axis=0)
    r[:,1]=np.maximum.accumulate(r[:,1]+np.arange(len(r))*1e-6)
    interp=PchipInterpolator(r[:,0],r[:,1:],axis=0,extrapolate=True)
    names={key:f'd{i:04d}' for i,key in enumerate(sorted(domains))}
    out={}
    support={}
    local_anchors={};local_normals={}
    paired_tree=cKDTree(p)
    source_all=np.vstack([np.asarray(domains[k]['V'],dtype='f4') for k in names])
    # Full paired native body volumes supply the shared anatomical map.
    # All garment and source-contact positions are read-only query points.
    # This replaces the old one-way sparse control prior; no fitted geometry
    # exists yet and no garment residual is used to register the body.
    from .volumetric_registration import register
    def native_meshes(body):
        out=[]
        for raw in body.native_support_surfaces:
            faces=np.asarray(raw['F'],dtype=int)
            used,inv=np.unique(faces,return_inverse=True)
            out.append((np.asarray(raw['V'],dtype=float)[used],inv.reshape(-1,3)))
        return out
    sv,tv=native_meshes(source),native_meshes(target)
    surf=np.vstack([v for v,f in sv])
    sp_all,sn_all,_,_,_=closest_surface(source_all,S)
    # Evaluate the SAME body map for garment and original contact frames.
    count=len(source_all)
    queries=np.vstack([source_all,sp_all,sp_all+sn_all*.002])
    initial=smooth_body_map(fit_p,fit_q,np.vstack([surf,fit_p,queries]),emit)
    mapped=np.split(initial[:len(surf)],np.cumsum([len(v)for v,f in sv])[:-1])
    ctl=initial[len(surf):len(surf)+len(fit_p)]
    registered,mapped_native,registered_ctl,registration=register(sv,tv,mapped,ctl,fit_q,initial[len(surf)+len(fit_p):],emit=emit,steps=10)
    # Expand underrepresented anatomical volume in the *common body*
    # correspondence, before any garment fitting, using the actual target
    # native skin and its bone-local inverse angular charts.
    from .reverse_envelope_field import deform
    nreg=sum(len(v) for v in mapped_native)
    mapped_tri=np.vstack([v[f] for v,(_,f) in zip(mapped_native,sv)])
    B=target.Bones
    segments=np.stack([B.headArray[:24],B.tailArray[:24]],axis=1)
    if len(segments) and np.all(np.linalg.norm(segments[:,1]-segments[:,0],axis=1)>1e-8):
        _,registered_ctl,expanded,envelope=deform(mapped_tri,T,segments,registered_ctl,
            np.vstack([*mapped_native,registered]),emit=emit)
        mapped_native=np.split(expanded[:nreg],np.cumsum([len(v) for v in mapped_native])[:-1])
        registered=expanded[nreg:]
        registration['reverse_anatomical_envelope']=envelope
    z['control_q']=registered_ctl[:len(p)].astype('f4')
    smooth_seed,mapped_skin_all,normal_tip_all=np.split(registered,3)
    source_offsets=np.r_[0,np.cumsum([len(domains[k]['V']) for k in names])]
    for which,(k,n) in enumerate(names.items()):
        v=np.asarray(domains[k]['V'],dtype='f4');f=domains[k]['F']
        d=field.predict(v,1);pre=closest_surface(v,S)
        y=np.clip(v[:,1],r[0,0],r[-1,0]);rr=interp(y)
        ratio=np.ptp(T.reshape(-1,3),axis=0)[1]/np.ptp(S.reshape(-1,3),axis=0)[1]
        env=np.c_[(v[:,0]-rr[:,1])*rr[:,5]+rr[:,3],rr[:,0]+(v[:,1]-y)*ratio,(v[:,2]-rr[:,2])*rr[:,6]+rr[:,4]]
        alpha=np.clip((.025-pre[3])/.02,0,1);alpha=alpha**2*(3-2*alpha)
        prior=smooth_seed[source_offsets[which]:source_offsets[which+1]]
        # A small near-skin registration blend retains accurate native
        # correspondence, but the broad continuous prior owns source shape.
        out[k]=prior.astype('f4')
        support[k]=np.zeros(len(v),dtype='f4')
        z[n+'_V']=v;z[n+'_F']=f
        sp,sn,sg,sd,_=pre
        local=slice(source_offsets[which],source_offsets[which+1])
        mapped_skin=mapped_skin_all[local]
        tp,tn,_,td,_=closest_surface(mapped_skin,T)
        field_normal=normal_tip_all[local]-mapped_skin
        fn=field_normal/np.maximum(np.linalg.norm(field_normal,axis=1)[:,None],1e-12)
        normal_agree=np.clip((np.sum(fn*tn,axis=1)-.15)/.55,0,1)
        near=np.clip((.012-sd)/.009,0,1)*np.clip((.012-td)/.009,0,1)
        paired_distance=paired_tree.query(sp)[0]
        confidence=near*normal_agree*np.clip((.035-paired_distance)/.023,0,1)*(sg>=-.00005)
        normal_ratio=np.clip(np.linalg.norm(field_normal,axis=1)/.002,.3,2.5)
        z[n+'_body_anchor']=(tp+tn*np.maximum(sg*normal_ratio,.00012)[:,None]).astype('f4')
        z[n+'_body_confidence']=confidence.astype('f4')
        z[n+'_body_normal']=tn.astype('f4')
        z[n+'_local_contact_confidence']=np.zeros(len(v),dtype='f4')
        local_anchors[n]=np.zeros((len(v),3),dtype='f4')
        local_normals[n]=np.zeros((len(v),3),dtype='f4')

    class Surface:
        def __init__(self,d):self.d=d
        def data(self,n):return self.d
    from .native_source_weight_authority import merge as native_source_weights
    for i,(a,b) in enumerate(zip(source.native_support_surfaces,target.native_support_surfaces)):
        if native_source_entries:
            a,_=native_source_weights(a,native_source_entries,source.native_points,emit)
        try:reg=distal([(Surface(a),'surface')],[(Surface(b),'surface')],source.native_points,target.native_points,emit)
        except (ValueError,KeyError,np.linalg.LinAlgError) as ex:
            emit(f'Anatomical detail registration unavailable in region {i}: {ex}');continue
        if reg is None:continue
        fn,_,_,w=reg
        z['control_q'],_=fn(z['control_p'],z['control_q'])
        for k,n in names.items():
            out[k],_,ev=fn(z[n+'_V'],out[k],return_contact=True)
            support[k]=np.maximum(support[k],w(z[n+'_V'])).astype('f4')
            # Attach the actual local body-to-body correspondence to the
            # same material coordinate that supplied the local position.
            # Previously the coarse skin anchor stayed unchanged after
            # native distal registration, causing contradictory or zero
            # contact confidence at physically supported locations.
            confidence=ev['confidence']
            replace=confidence>z[n+'_local_contact_confidence']
            local_anchors[n][replace]=ev['anchor'][replace]
            local_normals[n][replace]=ev['normal'][replace]
            z[n+'_local_contact_confidence']=np.maximum(z[n+'_local_contact_confidence'],confidence)
        emit(f"Certified local material anchors: {sum(np.count_nonzero(z[n+'_local_contact_confidence']>.05) for n in names.values())}.")
    # A source-enclosing terminal construction is an anatomical
    # registration input, not a subsequent shell repair. Reuse the
    # previously approved native foot/calf volume model at initialization
    # only; the SAME shared objective owns all final positions.
    if pose is None:
        from .regional_construction_batch import select_terminal_domain,propose_outfit
        from .regional_construction import ConstructionUnavailable
        try:
            _,terminal=select_terminal_domain(domains,source.native_points)
            mapped,info=propose_outfit(domains,{k:{"V":v} for k,v in out.items()},S,T,source.native_points,target.native_points,native_s if native_s is not None else S)
            for k,v in mapped.items():out[k]=np.asarray(v,dtype='f4')
            for k in terminal:
                # Physically certified complete shell gets native mapping
                # confidence, derived from source construction eligibility.
                support[k]=np.maximum(support[k],.8)
            emit(f'Native terminal envelope registered from source geometry: {len(terminal)} domains')
        except (ConstructionUnavailable,ValueError,KeyError,np.linalg.LinAlgError) as ex:
            emit(f'No source-certified terminal envelope: {ex}')
    if pose is not None and getattr(pose,'target_frames',{}):
        out,report=transport(domains,out,pose,set(pose_owners))
        emit(f'Native posed initialization: {report}')
    for k,n in names.items():
        # The broad body chart is intentionally attenuated when a verified
        # local anatomical chart takes over, but the actual local contact
        # must NOT be attenuated by its own regional support.
        coarse=z[n+'_body_confidence']*(1-np.clip(support[k],0,1))
        local=z[n+'_local_contact_confidence']
        use=local>coarse
        z[n+'_body_anchor'][use]=local_anchors[n][use]
        z[n+'_body_normal'][use]=local_normals[n][use]
        z[n+'_body_confidence']=np.maximum(coarse,local).astype('f4')
    # Exact duplicated source coordinates get identical initial points and
    # identical anatomical confidence. Thereafter shared field owns joins.
    V=np.vstack([z[n+'_V'] for n in names.values()]);Q=np.vstack([out[k] for k in names])
    A=np.concatenate([support[k] for k in names])
    from .native_structural_assemblies import source_assemblies,build_prior
    groups=source_assemblies({k:domains[k] for k in names},float(np.ptp(S.reshape(-1,3),axis=0)[1]),emit)
    # Actual seam authority takes precedence. A structural cluster may
    # not detach a duplicated vertex or a reversed source fabric join.
    from .seams import cross_domain_edges,seam_groups
    seam=seam_groups(cross_domain_edges(domains),domains)
    off={};start=0
    for k in names:off[k]=start;start+=len(domains[k]['V'])
    membership=np.full(len(V),-1,dtype=int)
    for gi,ix in enumerate(groups):membership[ix]=gi
    rejected=set()
    _,wi,wc=np.unique(np.round(V/1e-7).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    for gi,ix in enumerate(groups):
        if (np.bincount(wi[ix],minlength=len(wc))[wi[ix]]!=wc[wi[ix]]).any():rejected.add(gi)
    for ss in seam:
        label=np.unique(membership[np.asarray([off[k]+j for k,j in ss],dtype=int)])
        if len(label)>1:rejected.update(label[label>=0].tolist())
    groups=[g for i,g in enumerate(groups)if i not in rejected]
    all_anchors=np.vstack([z[n+'_body_anchor'] for n in names.values()])
    all_normals=np.vstack([z[n+'_body_normal'] for n in names.values()])
    all_confidence=np.concatenate([z[n+'_body_confidence'] for n in names.values()])
    Q,all_confidence,structural,structural_fixed=build_prior(V,Q,groups,S,T,source.native_points,target.native_points,all_anchors,all_normals,all_confidence,emit,feature_p,feature_q)
    z['structural_groups']=structural
    z['structural_fixed']=structural_fixed
    off0=0
    for k,n in names.items():
        nn=len(out[k]);z[n+'_body_confidence']=all_confidence[off0:off0+nn];off0+=nn
    _,inv,cnt=np.unique(np.round(V/1e-7).astype(np.int64),axis=0,return_inverse=True,return_counts=True)
    m=np.zeros((len(cnt),3));np.add.at(m,inv,Q);m/=cnt[:,None];q0=m[inv]
    ma=np.zeros(len(cnt));np.maximum.at(ma,inv,A);A=ma[inv]
    # Certified reversed source seam edges share exactly one deformation
    # coordinate from initialization onward, even when original native
    # endpoints differ by subpixel export quantization. Preserve original V
    # for shape and anatomy evidence. No post-solve seam snap.
    from .seams import cross_domain_edges,seam_groups
    seam=seam_groups(cross_domain_edges(domains),domains)
    off={};i=0
    for k,n in names.items():off[k]=i;i+=len(out[k])
    grid=V.copy()
    for group in seam:
        ix=np.asarray([off[k]+j for k,j in group],dtype=int)
        grid[ix]=np.mean(V[ix],axis=0)
        q0[ix]=np.mean(q0[ix],axis=0)
        A[ix]=np.max(A[ix])
    z['grid_coordinates']=grid
    emit(f'Certified source seam groups: {len(seam)} shared deformation coordinates')
    i=0
    for k,n in names.items():
        count=len(out[k]);z[n+'_Q']=q0[i:i+count].astype('f4');z[n+'_A']=A[i:i+count];i+=count
    z['registered_body_tri']=np.vstack([v[f] for v,(_,f) in zip(mapped_native,sv)])
    # Private qualification capture only; never changes fitted positions.
    import os
    capture=os.environ.get('RAVAFIT_PREFIT_CAPTURE')
    if capture and not os.path.exists(capture):
        z['registered_body_tri']=np.vstack([v[f] for v,(_,f) in zip(mapped_native,sv)])
        z['registration_source_tri']=np.vstack([v[f] for v,f in sv])
        z['domain_keys']=np.asarray(str([(k[0],k[1],n) for k,n in names.items()]))
        np.savez_compressed(capture,**z)
    result,report=objective(z,emit,motion)
    from .native_material_chart import continuation_input
    region_input=continuation_input(z,domains,names,motion_records or {},result,pose_owners,emit)
    if region_input is not None:
        if motion is not None:
            motion.history=[];motion.selected=None;motion.context={}
        result,refinement=objective(region_input,emit,motion)
        report["source_material_continuation"]=refinement
    report['body_field']=field.report
    report['volumetric_registration']=registration
    report['source_cutaway_map']={'source':p.astype('f4').tolist(),'target':z['control_q'].astype('f4').tolist()}
    return {k:result[n] for k,n in names.items()},report

def production_fit(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal=False,root_spec=None,root_native=None):
    """Share exact verified transaction geometry before rebuilding peer anatomy."""
    from pathlib import Path
    import hashlib,sys
    from filelock import FileLock
    from .batch_geometry_once import input_fingerprint,read_input_index
    from .authored_driver import _native_output
    peers=spec.get('_authored_batch_specs',[])
    raw=input_fingerprint(src_body,tgt_body,[root_spec or spec,*peers],posed_terminal) if peers else None
    if raw is None:
        return _production_fit_uncached(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal,root_spec,root_native)
    # Version the input lookup together with the actual runtime source; a
    # previous runtime's transaction index can never authorize reuse.
    here=Path(__file__).resolve()
    code=hashlib.sha256()
    for module in sorted(here.parents[1].rglob('*.py')):
        if module.name.startswith('test_') or any(x in ('tests','__pycache__') for x in module.parts):continue
        code.update(str(module.relative_to(here.parents[1])).encode());code.update(module.read_bytes())
    signature=hashlib.sha256((raw+'|'+code.hexdigest()).encode()).hexdigest()
    root=str(Path((root_spec or spec)['source_glb']).resolve())
    transaction=Path(root).parent.parent
    index=transaction/('.ravafit-authored-input-'+signature+'.json')
    shapes={(root,n):original.data(n)['V'].shape for n in expected}
    with FileLock(str(index)+'.lock',timeout=1800):
        hit=read_input_index(index,signature,shapes)
        if hit is not None:
            fitted,report=hit
            print('[LoBoFit] Reusing verified shared geometry without rebuilding peer anatomy.',file=sys.stderr,flush=True)
            return _native_output(spec,original,proxy,{n:fitted[root,n] for n in sorted(expected)},report)
        return _production_fit_uncached(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal,root_spec,root_native,input_signature=signature)


def _production_fit_uncached(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal=False,root_spec=None,root_native=None,*,input_signature=None):
    from pathlib import Path
    from .authored_driver import source_model_authority,_native_output
    from .production import detect_foot_pose
    import sys
    def emit(m):print(f'[LoBoFit] {m}',file=sys.stderr,flush=True)
    root=str(Path((root_spec or spec)['source_glb']).resolve())
    specs={str(Path(r['source_glb']).resolve()):r for r in [root_spec or spec,*spec.get('_authored_batch_specs',[])]}
    domains={};pose_owners=set();pose=spec.get('_authored_foot_pose');ns={};nt={};motion_records={};native_source_entries=[]
    for owner,row in sorted(specs.items()):
        if owner==root:g,b=original,body_meshes;wanted=expected
        else:
            g,b=source_model_authority(export,row)
            wanted=set(row.get('mesh_filter') or g.mesh_names())-b
        if pose is not None:
            try:actual,_=detect_foot_pose(dict(spec,model_slot=row['model_slot']),g,b)
            except (ValueError,KeyError):actual=None
            if actual is not None:pose_owners.add(owner)
        for n in sorted(wanted):domains[owner,n]=g.data(n)
        # Exact original retained skin and target-native selected mesh
        # authority are gathered before the common objective.
        motion_source,motion_body,skin_s,skin_t,motion_refs=source_model_authority(export,row,native=True,detailed=True)
        motion_records[owner]=(motion_source,motion_body,export.GLB(Path(row["source_glb"])),motion_refs)
        native_source_entries.extend((motion_source,n)for n in sorted(motion_body))
        if skin_s is not None and skin_t is not None:
            ns[owner]=skin_s
            if owner in pose_owners and pose is not None:
                skin_t=pose.transform(skin_t.reshape(-1,3)).astype('f4').reshape(skin_t.shape)
            nt[owner]=skin_t
    from .batch_geometry_once import fingerprint,once,input_fingerprint,write_input_index
    import hashlib
    models={owner:{n:d for (key,n),d in domains.items() if key==owner} for owner in specs}
    # New driver fingerprint cannot match any former geometry cache; actual
    # source GLB vertex/face/weights and chosen body references are authority.
    key=hashlib.sha256(("unified-objective-native-source-authority-v75:"+hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name("volumetric_registration.py").read_bytes()+Path(__file__).with_name("source_visibility.py").read_bytes()+Path(__file__).with_name("anatomical_symmetry.py").read_bytes()+Path(__file__).with_name("native_structural_assemblies.py").read_bytes()+Path(__file__).with_name("anatomical_surface_features.py").read_bytes()+Path(__file__).with_name("native_pose_objective.py").read_bytes()+Path(__file__).with_name("reverse_envelope_field.py").read_bytes()+Path(__file__).with_name("anatomical_chart_trust.py").read_bytes()+Path(__file__).with_name("native_distal_skin_field.py").read_bytes()+Path(__file__).with_name("native_source_weight_authority.py").read_bytes()+Path(__file__).with_name("body_volume_active.py").read_bytes()+Path(__file__).with_name("coverage_chart_authority.py").read_bytes()+Path(__file__).with_name("native_material_chart.py").read_bytes()+Path(__file__).with_name("source_material_local_basis.py").read_bytes()+Path(__file__).with_name("source_hinge_authority.py").read_bytes()).hexdigest()+":"+fingerprint(src_body,tgt_body,models,specs,ns,nt,posed_terminal)).encode()).hexdigest()
    # Retain the existing transaction cache/index contract for the native
    # export workers and cleanup. The driver fingerprint already includes
    # the unified solver code so this cannot alias the former driver.
    transaction=Path(root).parent.parent
    cache=transaction/(".ravafit-authored-"+key+".npz")
    signature=input_signature or input_fingerprint(src_body,tgt_body,list(specs.values()),posed_terminal) or key
    index=transaction/(".ravafit-authored-input-"+signature+".json")
    shapes={k:d['V'].shape for k,d in domains.items()}
    def compute():
        from thread_budget import geometry_rows
        with geometry_rows():
            from .native_pose_objective import NativePoseObjective
            try:motion=NativePoseObjective(domains,motion_records,pose,pose_owners,emit)
            except (ValueError,KeyError,IndexError,np.linalg.LinAlgError) as exc:
                emit(f'Native pose objective unavailable: {exc}');motion=None
            return fit_domains(src_body,tgt_body,domains,pose,pose_owners,emit,np.vstack(list(ns.values())) if ns else None,np.vstack(list(nt.values())) if nt else None,motion,native_source_entries,motion_records)
    fitted,report=once(cache,key,shapes,compute,emit)
    write_input_index(index,signature,cache)
    if not index.is_file():raise RuntimeError("Verified shared outfit cache index was not written")
    report["transaction_geometry_cache"]=str(cache)
    report["transaction_input_index"]=str(index)
    return _native_output(spec,original,proxy,{n:fitted[root,n] for n in sorted(expected)},report)
