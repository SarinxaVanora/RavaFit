"""Accepted source-host structural seating, ported from the actual preview.
Select standalone structural assemblies by source geometry, not names.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from surface_distance import closest_surface
from .authored_structure import classify,robust_affine

def barycentric(P,T):
    u=T[:,1]-T[:,0];v=T[:,2]-T[:,0];w=P-T[:,0]
    a=(u*u).sum(1);b=(u*v).sum(1);c=(v*v).sum(1);d=(u*w).sum(1);e=(v*w).sum(1);den=a*c-b*b
    good=abs(den)>1e-20
    t=np.divide(c*d-b*e,den,out=np.zeros(len(P)),where=good);s=np.divide(a*e-b*d,den,out=np.zeros(len(P)),where=good)
    W=np.c_[1-t-s,t,s];W=np.maximum(W,0);return W/np.maximum(W.sum(1,keepdims=True),1e-20)
def groups_for_components(comps,arrays,gap=.010):
    # Source near/contact graph for disconnected assemblies; no name mapping.
    trees=[cKDTree(arrays[r['m']][r['ix']])for r in comps]
    n=len(comps);edges=[]
    for i,a in enumerate(comps):
        av=arrays[a['m']][a['ix']];alo=av.min(0);ahi=av.max(0)
        for j,b in enumerate(comps[:i]):
            bv=arrays[b['m']][b['ix']]
            if (np.maximum(alo-bv.max(0),bv.min(0)-ahi)>gap).any():continue
            if len(av)<len(bv):d=trees[j].query(av,k=1)[0].min()
            else:d=trees[i].query(bv,k=1)[0].min()
            if d<=gap:edges.append((i,j))
    if edges:
        i,j=np.array(edges).T;g=sparse.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr();_,labels=connected_components(g)
    else:labels=np.arange(n)
    return [np.flatnonzero(labels==i)for i in np.unique(labels)]
def seat_group(group,V,Q,trial,meta,data,progress):
    """Adjust one coherent structural frame to actually seat on source-
    supported target anatomy. Broad annuli scale elliptically; compact
    individual parts remain similarity transforms. No per-vertex pushes."""
    # Choose the broad structural carrier's actual fitted covariance axes.
    carrier=max(group,key=lambda c:c['extent'])
    X=trial[carrier['m']][carrier['ix']]
    center=X.mean(0);_,_,vt=np.linalg.svd(X-center,full_matrices=False);axes=vt.T
    # Position/scale correction variables use comparable physical length.
    radii=np.maximum(np.sqrt(np.mean(((X-center)@axes)**2,axis=0)),.008)
    rows=[];bodysets={}
    for c in group:
        mi=c['m'];slot=meta[mi][0];a,_=data[slot];idx=c['ix'];s=V[mi][idx]
        if slot not in bodysets:bodysets[slot]=(a['source_body_triangles'],a['body_triangles'])
        S,T=bodysets[slot];sd=closest_surface(s,S)[2]
        # Source-authored exterior is protected; intentional hidden returns
        # are not forced out. Reference only, no fabricated foot geometry.
        good=sd>.00015
        if good.any():rows.append((c,idx[good],np.minimum(.0004,sd[good]*.25),slot))
    if not rows:return trial
    # all rigid parts receive a common affine frame for layout, and one
    # similarity for their own geometry, preserving ornaments and studs.
    for step in range(12):
        As=[];bs=[];bad=0;mx=0
        for slot in sorted(set(row[3] for row in rows)):
            rs=[row for row in rows if row[3]==slot];T=bodysets[slot][1]
            x=np.vstack([trial[c['m']][ix] for c,ix,go,sl in rs]);go=np.concatenate([go for c,ix,go,sl in rs])
            _,n,d,_,_=closest_surface(x,T);vi=go-d;ok=vi>1e-5
            if not ok.any():continue
            x=x[ok];n=n[ok];vi=vi[ok];bad+=len(vi);mx=max(mx,float(vi.max()))
            local=(x-center)@axes;normal=n@axes;A=np.c_[n,(local/radii)*normal]
            # Prioritize actual nearby body clearance. Cap a step to avoid
            # deforming a carrier in response to a remote ambiguous fold.
            As.append(A);bs.append(np.minimum(vi,.012))
        progress(f'Structural assembly seating {step}: {bad} violations, max {mx*1000:.2f} mm')
        if not bad:break
        A=np.vstack(As);b=np.concatenate(bs)
        # Solve small constrained frame adjustment, not per-vertex geometry.
        from scipy.optimize import lsq_linear
        reg=np.diag([2,2,2,3,3,8])
        res=lsq_linear(np.vstack([A,reg]),np.r_[b,np.zeros(6)],bounds=(np.r_[[-.012]*3,[-.0015]*3],np.r_[[.012]*3,[.012]*3]),lsmr_tol='auto')
        d=res.x;translation=d[:3]*.85;sc=1+np.clip(d[3:]/radii*.85,-.04,.20)
        # Compact shapes keep their exact shape, even as center layout and
        # circumference are factored for the target.
        L=axes@np.diag(sc)@axes.T;uniform=float(np.cbrt(np.prod(sc)))
        for c in group:
            mi=c['m'];ix=c['ix'];x=trial[mi][ix];mid=x.mean(0)
            broad=c['extent']>.065 and c['ev'][-1]/max(c['ev'][0],1e-8)<.6
            if broad:y=(x-center)@L+center+translation
            else:y=(x-mid)*uniform+(mid-center)@L+center+translation
            trial[mi][ix]=y.astype(np.float32)
        center=center+translation
        radii*=sc
    return trial


def seat_standalone(domains,fitted,S,T,locked=(),progress=None):
    emit=progress or (lambda msg:None)
    keys=list(domains);V=[domains[k]['V']for k in keys];F=[domains[k]['F']for k in keys];Q=[fitted[k]['V']for k in keys]
    data={};meta=keys;structure=[]
    kinds=[classify(v,f)for v,f in zip(V,F)]
    standalone={k[0]for k in keys if all(kinds[i][0]for i,z in enumerate(keys)if z[0]==k[0])}
    locked=set(locked)
    for i,k in enumerate(keys):
        data[k[0]]=({'source_body_triangles':S,'body_triangles':T},None)
        if k[0] not in standalone or k in locked:continue
        for c in kinds[i][1]:c['m']=i;structure.append(c)
    # Actual already-fitted continuous fabric host. Detect independently
    # from source geometry, not particular material/garment identity.
    hosts=[]
    for i,v in enumerate(V):
        struct,cs=classify(v,F[i])
        if struct:continue
        for c in cs:
            if c['extent']>.16 and len(c['ix'])>300:
                hosts.append((V[i][F[i][c['fi']]],Q[i][F[i][c['fi']]]))
    if not hosts or not structure:return fitted,[]
    hs=np.concatenate([h[0]for h in hosts]);ht=np.concatenate([h[1]for h in hosts]);out=[q.copy()for q in Q];reports=[]
    groups=groups_for_components(structure,V)
    for ids in groups:
        group=[structure[k]for k in ids];P=np.vstack([V[c['m']][c['ix']]for c in group]);Y=np.vstack([Q[c['m']][c['ix']]for c in group])
        if len(P)<8:continue
        # Actual host correspondences seated on native source triangles.
        cp,ns,sg,dist,ix=closest_surface(P,hs);bary=barycentric(cp,hs[ix]);tp=np.einsum('ni,nij->nj',bary,ht[ix])
        good=dist<.045
        # Prefer nearest actual support, larger carrier parts establish frame
        # over its compact ornaments. Uniform source-position voxel weighting.
        if good.sum()<24:
            emit('Structural group missing actual source support');continue
        W=1/np.maximum(dist[good],.002);pts=cp[good];tar=tp[good]
        # Have enough independent points around the host circumference.
        key=np.rint(pts/.003).astype(np.int64);_,ii,cc=np.unique(key,axis=0,return_inverse=True,return_counts=True);W/=cc[ii]
        # Orient a local surface normal frame as a well-conditioned 3D anchor.
        sn=ns[good];tt=ht[ix[good]];tn=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]);tn/=np.maximum(np.linalg.norm(tn,axis=1)[:,None],1e-20)
        sourceA=np.cross(hs[ix[good],1]-hs[ix[good],0],hs[ix[good],2]-hs[ix[good],0]);targetA=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]);scale=np.clip(np.sqrt(np.linalg.norm(targetA,axis=1)/np.maximum(np.linalg.norm(sourceA,axis=1),1e-20)),.5,3)
        X=np.vstack([pts,pts+sn*.008]);Y0=np.vstack([tar,tar+tn*(.008*scale[:,None])]);weights=np.r_[W,W*.45]
        A,t,rm,s=robust_affine(X,Y0,weights)
        pred=P@A+t;delta=np.linalg.norm(pred-Y,axis=1)
        # Orient and scale compact hard details exactly by local polar frame;
        # broad annular carrier retains its whole authored structure under
        # coherent anatomy-scale affine, not thousands of uncorrelated moves.
        u,sv,vt=np.linalg.svd(A);R=u@vt
        if np.linalg.det(R)<0:u[:,-1]*=-1;R=u@vt
        sc=float(np.cbrt(np.prod(sv)))
        emit(f"Seating {len(group)} source components: carrier RMS {rm*1000:.2f} mm")
        # Keep stable if host matching is not reliable.
        if rm>.024 or np.percentile(delta,95)>.080:
            # Large adjacent source assemblies can span multiple anatomical
            # stations; split by native author domain only when joint carrier
            # fit fails. The same geometry inference applies to every domain.
            mids=sorted(set(c['m']for c in group))
            if len(mids)>1:
                for mi in mids:
                    sub=np.array([k for k in ids if structure[k]['m']==mi],int)
                    if len(sub):groups.append(sub)
                emit(f'Split {len(mids)} incompatible adjacent carriers')
                continue
            # A broad, source-closed carrier already positioned by the actual
            # body fit supplies a robust fallback for incomplete local fabric
            # coverage. Use ONE affine for the broad source structure, never
            # noisy per-vertex target hardware.
            carrier=max(group,key=lambda c:c['extent'])
            if carrier['extent']<.055:continue
            vi=carrier['ix'];mi=carrier['m'];X=V[mi][vi];Y0=Q[mi][vi]
            A,t,rm,s=robust_affine(X,Y0,np.ones(len(X)))
            pred=P@A+t;delta=np.linalg.norm(pred-Y,axis=1)
            emit(f'Broad carrier fit RMS {rm*1000:.2f} mm')
            if rm>.035 or np.percentile(delta,95)>.080:continue
        for c in group:
            mi=c['m'];idx=c['ix'];v=V[mi][idx];q=Q[mi][idx]
            broad=c['extent']>.065 and c['ev'][-1]/max(c['ev'][0],1e-8)<.6
            # Broad carrier shape can adapt its global cross-section;
            # compact ornament receives exactly one similarity.
            if broad:desired=v@A+t
            else:desired=(v-v.mean(0))@R*sc+v.mean(0)@A+t
            out[mi][idx]=desired.astype(np.float32)
        out=seat_group(group,V,Q,out,meta,data,emit)
        reports.append({'components':len(group),'verts':len(P),'rms':rm,'scales':s.tolist()})
    result={k:dict(fitted[k],V=out[i])for i,k in enumerate(keys)}
    return result,reports
