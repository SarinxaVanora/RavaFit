"""Native multi-pose clearance terms for the shared authored fit.

This module observes the evolving common field, not previously fitted output.
Source-visible, body-valid native pose witnesses supply affine position terms
with provisional native weights. Rest fit, source shape and seam constraints
remain active in the same objective; no post-export geometry is changed.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy import sparse
from surface_distance import closest_surface

def blend_linear(weights,probe):
    """Linear part of actual native LBS, including native scale probes."""
    w=np.asarray(weights,float)
    if probe[0]=='compound':
        return np.einsum('vi,ijk->vjk',w,probe[1][:,:3,:3])
    _,_,cols,R,_=probe
    return np.eye(3)[None,:,:]+w[:,cols].sum(1)[:,None,None]*(R-np.eye(3))[None,:,:]

def projection_rows(vertex_count,rows):
    """Each witness holds (global vertex indices, signed projected LBS
    Jacobians). The same field variables own all participating vertices."""
    rr=[];cc=[];dd=[]
    for i,(ids,coef) in enumerate(rows):
        rr.extend([i]*(3*len(ids)))
        cc.extend((3*np.asarray(ids)[:,None]+np.arange(3)[None,:]).ravel())
        dd.extend(np.asarray(coef,float).ravel())
    return sparse.csr_matrix((dd,(rr,cc)),shape=(len(rows),3*vertex_count))

def combine(parts):
    from .shared_motion_donor import _combine
    return _combine(parts)

class NativePoseObjective:
    def __init__(self,domains,records,pose=None,pose_owners=(),emit=print):
        from .rig import landmarks
        from .motion_skin import native_donor_weights,surface,native_pose_pairs,compound_pose_pairs
        from .native_pose_validity import select
        from multi_primitive_glb import mesh_domains
        self.emit=emit;self.history=[];self.data={};self.cap={};self.names=sorted(domains)
        self.off={};count=0
        for k in self.names:self.off[k]=count;count+=len(domains[k]['V'])
        self.count=count
        sr=max((r[0]for r in records.values()),key=lambda g:len(landmarks(g)))
        targets=[g for _,_,pr,refs in records.values()for g,n in refs]
        if not targets:raise ValueError('No actual native target skin references for pose objective')
        tr=max(targets,key=lambda g:len(landmarks(g)))
        sn=list(landmarks(sr));tn=list(landmarks(tr))
        self.target_rig=tr;self.sn=sn;self.tn=tn
        self.ss={};self.tt={}
        for owner,(orig,body,proxy,refs) in records.items():
            s=surface(orig,sorted(body),sn)
            ts=[]
            for g,n in refs:
                t=surface(g,[n],tn)
                if t is not None:
                    if owner in pose_owners and pose is not None:
                        t=(pose.transform(t[0]).astype('f4'),t[1],t[2])
                    ts.append(t)
            t=combine(ts)
            if s is not None and t is not None:self.ss[owner]=s;self.tt[owner]=t
            for k in self.names:
                if k[0]!=owner:continue
                d=domains[k];p=proxy.data(k[1])
                if not np.array_equal(d['F'],p['F']):raise ValueError('Source/proxy face identity differs in native pose objective')
                _,parts,_=mesh_domains(proxy,k[1]);self.cap[k]=min(4*sum(j is not None for j in x.joints_accessors)for x in parts)
                a=native_donor_weights(d['W'],d['joint_names'],sn)
                b=native_donor_weights(p['W'],p['joint_names'],tn)
                if not np.allclose(a.sum(1),1,atol=.005) or not np.allclose(b.sum(1),1,atol=.005):raise ValueError('Unnormalized native pose input')
                self.data[k]=dict(V=d['V'],Q=d['V'],F=d['F'],WS=a,WT=b,joint_names=sn)
        self.source=combine(self.ss.values());self.target=combine(self.tt.values())
        if self.source is None or self.target is None:raise ValueError('No paired retained native skin for pose objective')
        poses=native_pose_pairs(sr,sn,tr,tn,distal=True)+compound_pose_pairs(sr,sn,tr,tn,extended=True)
        self.valid,self.validity=select(poses,self.ss,self.tt,sr,tr,sn,tn,progress=emit)
        if self.validity['status']!='body_valid' or not self.valid:raise ValueError('Native body pose validity is unavailable')
        self.selected=None;self.context={}
        self.source_tri=self.source[0][self.source[1]]
        self.target_tri=self.target[0][self.target[1]]
        self.scale=float(np.clip(np.ptp(self.source[0],axis=0)[1]/1.65,.45,2.))
        emit(f'Prepared {len(self.valid)} independently body-valid native poses for unified geometry objective')
    def update(self,Q,delta):
        from .native_motion_visibility import guard,representative_probes
        from .native_visible_weight_refine import independent_source_regions
        from .motion_skin import posed_native
        stage={k:dict(d,Q=np.asarray(Q[self.off[k]:self.off[k]+len(d["V"])],dtype='f4'))for k,d in self.data.items()}
        if self.selected is None:
            allsel=representative_probes(self.valid,stage,{},self.target_rig)
            single=[i for i in allsel if self.valid[i][1][0]!='compound']
            compound=[i for i in allsel if self.valid[i][1][0]=='compound']
            # Deterministic training subset across both native pose types;
            # remaining valid representatives are independently held out.
            self.selected=sorted(single[::2]+compound[::2])
        if not self.selected:return self.empty()
        observed={}
        def take(keys,offset,rows):observed.update(keys=keys,offset=offset,rows=rows)
        _,audit=guard(stage,{},self.valid,{k[0]:self.source for k in stage},{k[0]:self.target for k in stage},
                      self.ss,self.tt,self.target_rig,lambda k:self.cap[k],progress=self.emit,
                      witness_sink=take,audit_only=True,selected_probes=self.selected,shared_context=self.context)
        if not observed.get('rows'):
            self.history.append(dict(poses=len(self.selected),witnesses=0,accepted=0));return self.empty()
        keys=observed['keys'];offset=observed['offset'];nf=offset[-1]
        def decode(f):
            if f>=nf:return None,None
            i=int(np.searchsorted(offset,f,side='right')-1);k=keys[i];return k,stage[k]['F'][f-offset[i]]
        # Repeated views of one actual pose/contact should not dominate the
        # rest shape merely because a raster samples more pixels there.
        best={}
        for pi,f,g,a,b,n,need in observed['rows']:
            if not 0<need<.015:continue
            key=(pi,f,g,tuple(np.round(n*3).astype(int)))
            old=best.get(key)
            if old is None or need>old[-1]:best[key]=(pi,f,g,a,b,n,need)
        candidates=[]; pose_source_cache={};shared_far=0
        def source_pos(pi,k):
            key=pi,k
            if key not in pose_source_cache:
                d=stage[k];pose_source_cache[key]=posed_native(d["V"],d["WS"],self.valid[pi][0])
            return pose_source_cache[key]
        for pi,f,g,a,b,n,need in best.values():
            k,fa=decode(f);j,fb=decode(g)
            if k is None:continue
            v=stage[k]['V'][fa];s=a@v;t=a@stage[k]['Q'][fa]
            if j is not None:
                if independent_source_regions(stage[k],stage[j],fa,fb):continue
                # Different source proportions can separate charts in rest
                # even when they share anatomical motion. The original
                # restriction excluded these actual visible contacts.
                # Admit a distant pair only if it approaches in the native
                # source pose OR shares meaningful original native weight
                # mass. This remains a repulsive contact constraint, never
                # an attraction or an item-specific layer association.
                near=np.linalg.norm(s-b@stage[j]['V'][fb])<=.035*self.scale
                if not near:
                    posed_near=np.linalg.norm(a@source_pos(pi,k)[fa]-b@source_pos(pi,j)[fb])<=.035*self.scale
                    overlap=float(np.minimum(a@stage[k]['WS'][fa],b@stage[j]['WS'][fb]).sum())
                    if not posed_near and overlap<.15:continue
                    shared_far+=1
            candidates.append((pi,k,fa,j,fb,a,b,n,need,s,t))
        if not candidates:return self.empty()
        sp=np.vstack([c[-2]for c in candidates]);tp=np.vstack([c[-1]for c in candidates])
        source_gap=closest_surface(sp,self.source_tri)
        target_gap=closest_surface(tp,self.target_tri)
        rows=[];needs=[];body=layer=0
        for i,(pi,k,fa,j,fb,a,b,n,need,_,_) in enumerate(candidates):
            if j is None:
                # Require local *retained source* skin authority: a target
                # reference whose skin is omitted by an authored cutaway
                # must not expand the garment. Already deep static contact
                # remains governed by the ordinary native rest objective.
                if source_gap[3][i]>.025*self.scale or source_gap[2][i]<-.002*self.scale or target_gap[2][i]<-.002*self.scale:continue
                body+=1
            else:layer+=1
            probe=self.valid[pi][1]
            x=blend_linear(stage[k]['WT'][fa],probe)
            coef=a[:,None]*np.einsum('j,vjk->vk',n,x)
            ids=fa+self.off[k]
            if j is not None:
                y=blend_linear(stage[j]['WT'][fb],probe)
                coef=np.vstack([coef,-b[:,None]*np.einsum('j,vjk->vk',n,y)])
                ids=np.r_[ids,fb+self.off[j]]
            rows.append((ids,coef));needs.append(need*1000.)
        if not rows:
            self.history.append(dict(poses=len(self.selected),witnesses=len(observed['rows']),accepted=0));return self.empty()
        M=projection_rows(self.count,rows)
        # Posed depth residual is affine in the actual common delta field.
        base=-np.asarray(needs)-M@np.asarray(delta).ravel()
        report=dict(poses=len(self.selected),selected_indices=list(self.selected),body=body,layer=layer,source_supported_far_layer=shared_far,witnesses=len(observed['rows']),accepted=len(rows),initial_rms_mm=float(np.sqrt(np.mean(np.square(needs)))),initial_max_mm=float(max(needs)),visible_skin_samples=audit.get('remaining_visible_skin_samples'),visible_layer_samples=audit.get('remaining_visible_layer_samples'))
        self.history.append(report)
        self.emit(f'Unified native pose constraints: {body} body, {layer} layer, {len(self.selected)} training poses; RMS {report["initial_rms_mm"]:.3f} mm')
        return M,base
    def empty(self):return sparse.csr_matrix((0,3*self.count)),np.empty(0)
