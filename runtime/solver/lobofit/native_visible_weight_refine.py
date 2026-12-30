"""Bounded source-visible contact refinement on native skin weight rows.

Rest positions and source geometry are immutable. Actual source-visible
skin/layer occlusion samples give linear tangent-plane constraints in the
native pose matrices. Optimize all affected layers together, with packed
weight budgets, source-authored joins, local anatomical donors, and
source-connected motion smoothness. Candidates require independent visual
qualification; a linearized inequality is never a release verdict.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from surface_distance import closest_surface
from .motion_skin import sample,pose_probes,posed_native
from .rig import landmarks,reduce_weights
from .native_whole_body_follower import anatomical_overlap
from .shared_motion_donor import _combine,max_residual,quantized_row
from .seams import cross_domain_edges


def project_simplex_fixed(x,base,fixed):
    """Project free native mass to a simplex, preserve fixed controls."""
    free=~fixed;mass=(base*free).sum(1);cap=x.shape[1]
    u=np.where(free,x,-1e6);s=np.sort(u,axis=1)[:,::-1];cs=np.cumsum(s,axis=1)-mass[:,None]
    js=np.arange(1,cap+1);rho=np.maximum((s-cs/js>0).sum(1),1)
    theta=cs[np.arange(len(x)),rho-1]/rho;out=np.maximum(u-theta[:,None],0);out[fixed]=base[fixed]
    return out


def native_displacements(p,indices,probe):
    """Per-influence native displacement, linear in skin weight mass."""
    if probe[0]=='compound':
        h=np.c_[p,np.ones(len(p))];M=probe[1][np.maximum(indices,0)]
        return np.einsum('vjki,vi->vjk',M,h)[:,:,:3]-p[:,None,:]
    _,pivot,cols,R,off=probe;dp=(p-pivot)@R.T+pivot-p+off
    return np.isin(indices,cols)[:,:,None]*dp[:,None,:]


def independent_source_regions(a,b,fa,fb):
    """Do not force physically unrelated source coverage to co-skin.

    Widely separated source surface regions with disjoint native movement
    are independently articulated. A target pose may bring them together.
    Their actual occlusion remains in the qualification report; sacrificing
    the authored limb motion by sharing weights would be a false repair.
    """
    x=a['V'][fa].mean(0);y=b['V'][fb].mean(0)
    wa=a['WS'][fa].mean(0);wb=b['WS'][fb].mean(0)
    return bool(np.linalg.norm(x-y)>.060 and np.minimum(wa,wb).sum()<.10)


def refine(domains,current,retained_source,retained_target,source_rig,target_rig,
           source_names,target_names,poses,capacity,witness_keys,offsets,witnesses,progress=None,diagnostic_sink=None,diagnostic_extra_support=0):
    if not witnesses:return {},{'status':'no_visible_contact_witness'}
    ss=_combine(retained_source.values());tt=_combine(retained_target.values())
    if ss is None or tt is None:return {},{'status':'missing_actual_native_skin'}
    keys=list(witness_keys);Nfaces=int(offsets[-1]);observations=[];seeds={};independent_contacts=0
    def decode(i):
        if i>=Nfaces:return None,None
        p=int(np.searchsorted(offsets,i,side='right')-1);return keys[p],int(i-offsets[p])
    # Limit repeated raster views of the same source face pair to the most
    # demanding samples; depth observations are frozen only within this pass.
    best={}
    for pi,face,other,ba,bb,n,need in witnesses:
        if need<=0 or not np.isfinite(need):continue
        key=(pi,face,other,tuple(np.round(n*4).astype(int)))
        rows=best.setdefault(key,[]);rows.append((pi,face,other,ba,bb,n,need))
    for rows in best.values():
        for pi,face,other,ba,bb,n,need in sorted(rows,key=lambda x:-x[-1])[:3]:
            k,i=decode(face);j,l=decode(other)
            if k is None:continue
            fa=domains[k]['F'][i];fb=None if j is None else domains[j]['F'][l]
            if j is not None and independent_source_regions(domains[k],domains[j],fa,fb):
                independent_contacts+=1;continue
            observations.append((pi,k,j,fa,fb,ba,bb,n,need))
            seeds.setdefault(k,set()).update(fa.tolist())
            if j is not None:seeds.setdefault(j,set()).update(fb.tolist())
    if not observations:return {},{'status':'no_usable_depth_constraint','independently_articulated_contact_samples':independent_contacts}
    active_poses=sorted({r[0]for r in observations});sp=pose_probes(source_rig,source_names)
    ps=landmarks(source_rig).parents;pt=landmarks(target_rig).parents
    target_anatomy=tt[2].max(0)>1e-8;tree=cKDTree(tt[0])
    locks={k:set()for k in domains}
    for a,i,b,j in cross_domain_edges({k:dict(d,W=d['WS'],joint_names=source_names)for k,d in domains.items()}):
        locks[a].add(i);locks[b].add(j)
    group_ids={};group_indices={};owners=[];bases=[];fixed_rows=[];basis=[]
    # Optional only for offline feasibility: relax the native cardinality
    # constraint to a larger still-local body support. Runtime uses zero.
    extra=max(0,int(diagnostic_extra_support)) if diagnostic_sink is not None else 0
    maxcap=max(capacity(k)for k in seeds)+extra;start={};offset=0
    for k,seed in seeds.items():
        d=domains[k];v=d['V'];q=d['Q'];w=current[k];f=d['F']
        _,first,iv=np.unique(np.c_[v.astype('f4'),q.astype('f4'),w.astype('f4'),d['WS'].astype('f4')],axis=0,return_index=True,return_inverse=True);iv=iv.reshape(-1)
        group_ids[k]=iv
        ring=np.unique(f[np.isin(f,np.asarray(sorted(seed),int)).any(1)])
        groups=np.unique(iv[np.r_[list(seed),ring].astype(int)])
        if locks[k]:groups=np.setdiff1d(groups,iv[list(locks[k])])
        if not len(groups):start[k]=np.full(len(v),-1,int);continue
        ids=first[groups];vs,sd=sample(v[ids],ss);vt,td=sample(q[ids],tt)
        compat=anatomical_overlap(reduce_weights(vs,source_names,ps),reduce_weights(vt,target_names,pt))
        residual=max_residual(v[ids],d['WS'][ids],vs,sp)
        support=(sd<.055)&(td<.08)&(compat>.45)&(residual<.025)
        groups=groups[support];ids=ids[support]
        if not len(groups):start[k]=np.full(len(v),-1,int);continue
        loc=np.full(len(first),-1,int);loc[groups]=np.arange(offset,offset+len(ids));start[k]=loc[iv];offset+=len(ids)
        group_indices[k]=groups;cap=capacity(k)+extra
        for begin in range(0,len(ids),512):
            part=ids[begin:begin+512];dist,nb=tree.query(q[part],k=min(96 if extra else 32,len(tt[0])))
            donors=np.max(tt[2][nb]*np.exp(-(dist/(.07 if extra else .04))**2)[:,:,None],axis=1)
            for ii,i in enumerate(part):
                group=groups[begin+ii];old=np.flatnonzero(w[i]>1e-8);potential=np.flatnonzero(donors[ii]>(.008 if extra else .025));opts=list(old)
                for j in potential[np.argsort(-donors[ii,potential])]:
                    if len(opts)>=cap:break
                    if j not in opts:opts.append(int(j))
                opts+=[-1]*(maxcap-len(opts));basis.append(opts)
                bases.append([w[i,j]if j>=0 else 0. for j in opts]);fixed_rows.append([j<0 or (w[i,j]>1e-8 and not target_anatomy[j])for j in opts]);owners.append((k,group,i))
    if not offset:return {},{'status':'no_source_supported_contact_weight'}
    indices=np.asarray(basis);base=np.asarray(bases);fixed=np.asarray(fixed_rows);free=~fixed;cap=maxcap
    rr=[];cc=[];vv=[];rhs=[];row0=0
    def add(k,fi,ba,n,p1,sign=1.):
        if k not in start:return
        gi=start[k][fi];Q=domains[k]['Q'][fi]
        for j in range(fi.shape[1]):
            take=(gi[:,j]>=0)&(ba[:,j]>1e-8)
            if not take.any():continue
            row=np.flatnonzero(take);g=gi[take,j];p=Q[take,j];idx=indices[g]
            mask=free[g]&(idx>=0);disp=native_displacements(p,idx,p1)
            coef=np.einsum('vji,vi->vj',disp,n[take])*ba[take,j,None]*1000*sign
            u,c=np.where(mask&(np.abs(coef)>1e-8));rr.extend((row[u]+row0).tolist());cc.extend((g[u]*cap+c).tolist());vv.extend(coef[u,c].tolist())
    for pi,k,j,fa,fb,ba,bb,n,need in observations:
        p1=poses[pi][1];add(k,fa[None,:],ba[None,:],n[None,:],p1)
        if j is not None:add(j,fb[None,:],bb[None,:],n[None,:],p1,-1.)
        rhs.append(need*1000);row0+=1
    visible_rows=row0
    # Do not fix an outer layer by sinking another visible skin-supported
    # patch. Respect current exterior gap in every affected valid pose.
    for pi in active_poses:
        p0,p1=poses[pi];sb=posed_native(ss[0],ss[2],p0)[ss[1]];tb=posed_native(tt[0],tt[2],p1)[tt[1]]
        for k,mp in start.items():
            d=domains[k];ids=np.flatnonzero(mp>=0)
            if not len(ids):continue
            s=posed_native(d['V'][ids],d['WS'][ids],p0);t=posed_native(d['Q'][ids],current[k][ids],p1)
            x=closest_surface(s,sb);y=closest_surface(t,tb);good=(x[2]>=-.00005)&(x[3]<.035)&(y[3]<.018)
            if not good.any():continue
            # The visible witnesses request positive clearance; elsewhere
            # only prevent worsening the verified baseline geometry.
            v=ids[good,None];need=np.minimum(0.,y[2][good])-y[2][good]
            add(k,v,np.ones_like(v,dtype=float),y[1][good],p1);rhs.extend((need*1000).tolist());row0+=len(need)
    protect_rows=row0
    # Penalize abrupt *changes* to the original native weighting gradient,
    # shared by source-connected chart endpoints. Keep unaffected rows fixed.
    for k,mp in start.items():
        f=domains[k]['F'];e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
        e=e[(mp[e]>=0).any(1)&(mp[e[:,0]]!=mp[e[:,1]])]
        for a,b in e:
            ga,gb=mp[a],mp[b];ja={int(j):i for i,j in enumerate(indices[ga])if j>=0 and free[ga,i]}if ga>=0 else {};jb={int(j):i for i,j in enumerate(indices[gb])if j>=0 and free[gb,i]}if gb>=0 else {}
            for j in ja.keys()|jb.keys():
                for sg in (-1.,1.):
                    if j in ja:rr.append(row0);cc.append(ga*cap+ja[j]);vv.append(sg*1.5)
                    if j in jb:rr.append(row0);cc.append(gb*cap+jb[j]);vv.append(-sg*1.5)
                    rhs.append(0.);row0+=1
    A=sparse.coo_matrix((vv,(rr,cc)),shape=(row0,offset*cap)).tocsr();RHS=np.asarray(rhs)
    if diagnostic_sink is not None:diagnostic_sink(A[:protect_rows],RHS[:protect_rows],visible_rows,base,fixed)
    # Diagnose individual infeasibility on actual native support, never
    # declare the game's limits from a failed linearized constraint.
    possible=np.zeros(visible_rows);mass=(base*free).sum(1)
    for i in range(visible_rows):
        r=A.getrow(i);cols=r.indices;vals=r.data
        for g in np.unique(cols//cap):
            take=cols//cap==g;row=np.zeros(cap);row[cols[take]%cap]=vals[take]
            possible[i]+=float(mass[g]*np.max(row[free[g]],initial=0)-row@base[g])
    infeasible=int(np.count_nonzero(possible<RHS[:visible_rows]-1e-7))
    keep=np.diff(A.indptr)>0
    if not keep[:visible_rows].any():return {},{'status':'no_supported_native_movement','visible_constraints':visible_rows,'individually_infeasible':infeasible}
    weight=np.ones(len(RHS));weight[visible_rows:protect_rows]=2.
    A=(sparse.diags(weight[keep])@A[keep]).tocsr();RHS=RHS[keep]*weight[keep]
    L=max(float(np.max(np.asarray(abs(A).sum(0))))*float(np.max(np.asarray(abs(A).sum(1)))),1)+.4
    x=base.copy();y=x.copy();moment=1.
    for _ in range(1000):
        viol=np.minimum(A@(y-base).ravel()-RHS,0.);grad=(A.T@viol).reshape(offset,cap)+.4*(y-base)
        nxt=project_simplex_fixed(y-grad/L,base,fixed);mn=(1+np.sqrt(1+4*moment**2))/2;y=nxt+(moment-1)/mn*(nxt-x);x=nxt;moment=mn
    out={}
    for g,(k,group,i)in enumerate(owners):
        w=current[k];row=w[i].copy();use=indices[g]>=0;row[indices[g,use]]=x[g,use];fix=np.zeros(len(row),bool);fix[indices[g,use]]=fixed[g,use]
        if np.linalg.norm(row-w[i],ord=1)>2/255:
            if k not in out:out[k]=w.copy()
            out[k][group_ids[k]==group]=quantized_row(row,fix,w[i],capacity(k))
    out={k:w for k,w in out.items()if not np.array_equal(w,current[k])}
    before=float(np.linalg.norm(np.minimum(-RHS,0)));after=float(np.linalg.norm(np.minimum(A@(x-base).ravel()-RHS,0)))
    report=dict(status='visible_contact_weight_proposal' if out else 'no_supported_weight_delta',
                visible_constraints=visible_rows,individually_infeasible=infeasible,sites=offset,
                hinge_before=before,hinge_after=after,candidate_domains=len(out),independently_articulated_contact_samples=independent_contacts)
    if progress:progress(f'Native residual visible contact field: {visible_rows} constraints, {offset} source-connected weight sites.')
    return out,report
