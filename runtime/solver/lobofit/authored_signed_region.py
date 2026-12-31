"""Signed anatomical source guide with its original local attachment guards.
Ported directly from the accepted source-regional diagnostic code. Eligibility
is an original closed hidden boundary and actual source-relative gap drift.
No garment, race, gender or mesh identifiers determine the guide.
"""
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.sparse.csgraph import connected_components
from surface_distance import closest_surface,crossings
from functools import partial
from .geometry import build_layer
from .solve import solve
from .reference.optimize_signed_axial import optimize_garment_deformer


def hidden_loops(v,f,S):
    sg=closest_surface(v,S)[2]
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    edges,cnt=np.unique(e,axis=0,return_counts=True);be=edges[cnt==1]
    if not len(be):return 0
    ids,inv=np.unique(be,return_inverse=True);i,j=inv.reshape(-1,2).T
    adj=sparse.coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(ids),len(ids))).tocsr();nc,labels=connected_components(adj,directed=False);deg=np.asarray(adj.sum(1)).ravel()
    return sum(bool((deg[labels==k]==2).all() and (sg[ids[labels==k]]<-1e-5).all())for k in range(nc))


def clear_guide(v,f,x,S,T):
    x=x.astype(float).copy()
    n=len(v);n0=x.copy();sg=closest_surface(v,S)[2];sc=np.unique(crossings(v[f],S)[:,0])
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);edges,cnt=np.unique(e,axis=0,return_counts=True);be=edges[cnt==1];ids,inv=np.unique(be,return_inverse=True);i,j=inv.reshape(-1,2).T
    adj=sparse.coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(ids),len(ids))).tocsr();nc,labels=connected_components(adj,directed=False);deg=np.asarray(adj.sum(1)).ravel()
    hidden=np.zeros(n,bool)
    for k in range(nc):
     sel=labels==k;q=ids[sel]
     if (deg[sel]==2).all() and (sg[q]< -1e-5).all():hidden[q]=True
    for _ in range(50):
     before=hidden.copy();hidden[edges[hidden[edges].any(1)].ravel()]=True;hidden&=sg< -1e-5
     if np.array_equal(hidden,before):break
    allowed=np.zeros(len(f),bool);allowed[sc]=hidden[f[sc]].any(1)
    print('certified hidden',hidden.sum(),'source crossing faces',len(sc),'authored return cut faces',allowed.sum(),file=sys.stderr,flush=True)
    row,col=edges.T;A=sparse.coo_matrix((np.ones(2*len(row)),(np.r_[row,col],np.r_[col,row])),shape=(n,n)).tocsr();L=sparse.csgraph.laplacian(A);D=sparse.diags(1/np.maximum(L.diagonal(),1))@L
    # Geometry-preserving smooth pressure field only for introduced contacts;
    # keep source-hidden authority fixed and exact native topology.
    M=(sparse.eye(n)+12*D.T@D+.2*L+sparse.diags(hidden.astype(float)*100)).tocsc();spread=factorized(M)
    def audit(x):
     hit=crossings(x[f],T);hits=hit[~allowed[hit[:,0]]];q,n,s,_,_=closest_surface(x,T)
     return hits,q,n,s
    for it in range(22):
     hit,q,norm,sd=audit(x);iv=(~hidden)&(sd<.001)
     if it%3==0:print('clear',it,'new cuts',len(np.unique(hit[:,0])),'outward violations',np.count_nonzero((~hidden)&(sd< -1e-5)),file=sys.stderr,flush=True)
     if not len(hit) and not iv.any():break
     depth=np.where(iv,.001-sd,0);push=depth[:,None]*norm
     if len(hit):
      aidx=f[hit[:,0]].ravel();tri=T[hit[:,1]]
      bn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);bn/=np.maximum(np.linalg.norm(bn,axis=1,keepdims=True),1e-12)
      pen=(.0006-((x[aidx].reshape(-1,3,3)-tri[:,:1])*bn[:,None]).sum(2)).ravel()
      order=np.argsort(pen);act=order[(pen[order]>depth[aidx[order]])&(~hidden[aidx[order]])];_,first=np.unique(aidx[act[::-1]],return_index=True);chosen=act[::-1][first]
      push[aidx[chosen]]=bn[chosen//3]*pen[chosen,None]
     push[hidden]=0
     length=np.linalg.norm(push,axis=1,keepdims=True);push*=np.minimum(1,.005/np.maximum(length,1e-10))
     x+=spread(push) if it<18 else push
    hit,q,norm,sd=audit(x);print('final unexpected crossings',len(np.unique(hit[:,0])),'new inward',np.count_nonzero((~hidden)&(sd< -1e-5)),'hidden preserved',np.count_nonzero(hidden&(sd< -1e-5)),'/',hidden.sum(),file=sys.stderr,flush=True)
    return x.astype(np.float32)


def finish_hidden(v,f,x,S,T):
    x=x.astype(float).copy()
    ss=closest_surface(v,S)[2];sourcecuts=np.unique(crossings(v[f],S)[:,0]);source_hidden=(ss[f]<-1e-5).all(1);hidden=np.zeros(len(v),bool);hidden[f[source_hidden].ravel()]=True
    # Source-authored entire hidden triangles (not only inward vertices) establish
    # which local regions are allowed to move inward.
    e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);adj=sparse.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(v),len(v))).tocsr()
    hids=np.flatnonzero(hidden);L=sparse.csgraph.laplacian(adj);Q=(sparse.eye(len(v))+.5*L)[hids][:,hids].tocsc();solve=factorized(Q)
    if not len(hids):return x.astype(np.float32)
    x0=x.copy()
    for it in range(12):
     cuts=np.unique(crossings(x[f],T)[:,0]);new=np.setdiff1d(cuts,sourcecuts);bad=new[source_hidden[new]];other=new[~source_hidden[new]]
     q,nn,sd,_,_=closest_surface(x,T)
     print('pass',it,'exposed hidden triangles',len(bad),'unexpected other',len(other),file=sys.stderr,flush=True)
     if not len(bad):break
     ids=np.unique(f[bad]);push=np.zeros_like(x)
     # We know these entire faces should remain hidden. Move all corners inside
     # along actual target surface normal; target interior depth validated each pass.
     need=np.maximum(.002+sd[ids],0)
     push[ids]=-nn[ids]*need[:,None]
     # Exact triangle interiors can cross a body peak even with all corners
     # inside. For each hidden-face contact, push offending corner behind the
     # actual target triangle plane, preserving source exterior.
     pp=crossings(x[f[bad]],T)
     if len(pp):
      rr=f[bad[pp[:,0]]].ravel();tri=T[pp[:,1]]
      bn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);bn/=np.maximum(np.linalg.norm(bn,axis=1,keepdims=True),1e-12)
      pen=(.0006+((x[rr].reshape(-1,3,3)-tri[:,:1])*bn[:,None]).sum(2)).ravel()
      order=np.argsort(pen);act=order[pen[order]>np.linalg.norm(push[rr[order]],axis=1)]
      _,first=np.unique(rr[act[::-1]],return_index=True);deep=act[::-1][first]
      push[rr[deep]]=-bn[deep//3]*pen[deep,None]
     x[hids]+=solve(push[hids]) if it<8 else push[hids]
     # Keep source exterior fixed exactly and no source-collision "exemption".
     if not np.array_equal(x[~hidden],x0[~hidden]):raise AssertionError('exterior moved')
    cuts=np.unique(crossings(x[f],T)[:,0]);ts=closest_surface(x,T)[2];print('new intersections',len(np.setdiff1d(cuts,sourcecuts)),'exterior inward',np.count_nonzero((ss>=-1e-5)&(ts< -1e-5)),'max move',1000*np.linalg.norm(x-x0,axis=1).max(),file=sys.stderr,flush=True)
    return x.astype(np.float32)

def follow_guide(v,f,x,gv,gf,gx,gy):
    def bary(tri,q):
     a,b,c=tri.transpose(1,0,2);u=b-a;v=c-a;r=q-a
     uu=(u*u).sum(1);vv=(v*v).sum(1);uv=(u*v).sum(1);ru=(r*u).sum(1);rv=(r*v).sum(1);den=uu*vv-uv**2
     j=(ru*vv-rv*uv)/np.maximum(den,1e-15);k=(rv*uu-ru*uv)/np.maximum(den,1e-15)
     return np.stack([1-j-k,j,k],1)
    q,_,_,dist,idx=closest_surface(v,gv[gf]);tri=gf[idx];b=bary(gv[tri],q)
    old=(gx[tri]*b[:,:,None]).sum(1);new=(gy[tri]*b[:,:,None]).sum(1)
    w=np.exp(-(dist/.008)**2);w[dist>.024]=0
    if not w.any():return x
    delta=new-old
    edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);u,j=edges.T;n=len(v)
    adj=sparse.coo_matrix((np.ones(2*len(u)),(np.r_[u,j],np.r_[j,u])),shape=(n,n)).tocsr();L=sparse.csgraph.laplacian(adj);D=sparse.diags(1/np.maximum(L.diagonal(),1.))@L
    M=sparse.diags(.15+12*w+1.5*(1-w))+2*D.T@D+.35*L
    d=factorized(M.tocsc())(12*w[:,None]*delta)
    return (x+d).astype(np.float32)


def guard_attachment(v,f,base,x,S,T):
    if np.array_equal(base,x):return x
    sourcecuts=np.unique(crossings(v[f],S)[:,0]);oldcuts=np.unique(crossings(base[f],T)[:,0]);allowed=np.union1d(sourcecuts,oldcuts);ss=closest_surface(v,S)[2]
    affected=np.linalg.norm(x-base,axis=1)>1e-6
    n=len(v);e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);u,j=e.T;A=sparse.coo_matrix((np.ones(2*len(u)),(np.r_[u,j],np.r_[j,u])),shape=(n,n)).tocsr();L=sparse.csgraph.laplacian(A);D=sparse.diags(1/np.maximum(L.diagonal(),1.))@L
    solve=factorized((sparse.eye(n)+3*D.T@D+.2*L+sparse.diags((~affected)*100.)).tocsc())
    x=x.astype(float)
    for it in range(12):
     h=crossings(x[f],T);h=h[~np.isin(h[:,0],allowed)];q,nn,sd,_,_=closest_surface(x,T)
     iv=affected&(ss>=-1e-5)&(sd< -1e-5)
     print('attachment step',it,'new cuts',len(np.unique(h[:,0])),'new inward',iv.sum(),file=sys.stderr,flush=True)
     if not len(h) and not iv.any():break
     push=np.zeros_like(x);push[iv]=nn[iv]*(.0005-sd[iv])[:,None]
     if len(h):
      ids=f[h[:,0]].ravel();tri=T[h[:,1]];bn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);bn/=np.maximum(np.linalg.norm(bn,axis=1,keepdims=True),1e-10)
      depth=(.0005-((x[ids].reshape(-1,3,3)-tri[:,:1])*bn[:,None]).sum(2)).ravel();order=np.argsort(depth);valid=order[(depth[order]>0)&affected[ids[order]]];_,first=np.unique(ids[valid[::-1]],return_index=True);sel=valid[::-1][first]
      push[ids[sel]]=bn[sel//3]*depth[sel,None]
     x+=solve(push) if it<8 else push
    return x.astype(np.float32)

def guard_guide(v,f,base,x,S,T):
    n=len(v);e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);u,j=e.T;A=sparse.coo_matrix((np.ones(2*len(u)),(np.r_[u,j],np.r_[j,u])),shape=(n,n)).tocsr();L=sparse.csgraph.laplacian(A);D=sparse.diags(1/np.maximum(L.diagonal(),1.))@L;nc,lab=connected_components(A,directed=False);fl=lab[f[:,0]]
    groups=[np.where(fl==c)[0]for c in np.unique(fl)]
    pairs=[]
    for ia,f0 in enumerate(groups):
     for f1 in groups[ia+1:]:
      if not len(f0) or not len(f1):continue
      sc=set(map(tuple,crossings(v[f[f0]],v[f[f1]])));bc=set(map(tuple,crossings(base[f[f0]],base[f[f1]])));pairs.append((f0,f1,sc|bc))
    def contact(y):
     hits=[]
     for f0,f1,allowed in pairs:
      c=set(map(tuple,crossings(y[f[f0]],y[f[f1]])))-allowed
      if c:
       cc=np.array(sorted(c));hits.append(np.c_[f0[cc[:,0]],f1[cc[:,1]]])
     return np.concatenate(hits) if hits else np.empty((0,2),int)
    sc=np.unique(crossings(v[f],S)[:,0]);ss=closest_surface(v,S)[2];start=x.copy().astype(float);current=start.copy();solve=factorized((sparse.eye(n)+4*D.T@D+.15*L).tocsc())
    def audit(y):
     cc=np.unique(crossings(y[f],T)[:,0]);sd=closest_surface(y,T)[2]
     return len(np.setdiff1d(cc,sc)),int(((ss>=-1e-5)&(sd< -1e-5)).sum())
    raw=audit(start);best=start;bestc=len(contact(start));print('initial',bestc,raw,file=sys.stderr,flush=True)
    for it in range(16):
     hits=contact(current)
     if not len(hits):break
     f0,f1=f[hits[:,0]],f[hits[:,1]]
     # Baseline-derived orientation: region pair does not overlap in baseline.
     d=base[f0].mean(1)-base[f1].mean(1);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-10)
     g0=(current[f0]*d[:,None]).sum(2).min(1);g1=(current[f1]*d[:,None]).sum(2).max(1);pen=np.maximum(.0004+g1-g0,0)
     push=np.zeros_like(current);cnt=np.zeros(n)
     for ff,sgn in [(f0,1),(f1,-1)]:
      np.add.at(push,ff.ravel(),np.repeat(d*pen[:,None]*sgn*.5,3,axis=0));np.add.at(cnt,ff.ravel(),1)
     push/=np.maximum(cnt,1)[:,None]
     q,nn,sd,_,_=closest_surface(current,T)
     # Prevent inward normal movement where original is exterior. Source
     # given hidden region is allowed original signed motion.
     dot=(push*nn).sum(1);clamp=(ss>=-1e-5)&(dot<0)&(sd<.003)
     push[clamp]+=nn[clamp]*np.maximum(-dot[clamp]-np.maximum(sd[clamp]-.0005,0),0)[:,None]
     delta=solve(push)
     for frac in (1,.5,.25):
      y=current+frac*delta;c=len(contact(y));b=audit(y)
      if c<bestc and b<=raw:
       current=y;best=y;bestc=c;break
     else:break
     print('pass',it,bestc,audit(best),file=sys.stderr,flush=True)
    return best.astype(np.float32)

def refit_signed_guides(src,dst,arrays,source,positions,progress=None):
    from .native_bridge import restore_meshes
    S=src.vertices[src.faces];T=dst.vertices[dst.faces]
    layers=[]
    for i in range(100):
        k=f'layer_{i}_'
        if k+'source' not in arrays:break
        v=arrays[k+'source'];f=arrays[k+'faces'];x=np.zeros_like(v)
        for name,(lo,hi) in zip(arrays[k+'meshes'],arrays[k+'ranges']):
            mask=((f>=lo)&(f<hi)).all(1);ids=f[mask].ravel();raw=arrays[k+'source_corners'][mask].ravel()
            x[ids]=positions[str(name)][raw]
        layers.append((k,v,f,x))
    selected=[]
    for i,(k,v,f,x) in enumerate(layers):
        loops=hidden_loops(v,f,S)
        if not loops:continue
        ss=closest_surface(v,S)[2];ts=closest_surface(x,T)[2];near=(ss>=0)&(ss<.01)
        if near.mean()<.25:continue
        drift=float(np.percentile((ts-ss)[near],95))
        # An actually authored near-skin guide that has expanded away from
        # the body triggers the same signed axial objective. Clean hidden
        # returns and unrelated compact ornament domains are left alone.
        if drift>.012:selected.append((i,loops,drift))
    if not selected:return positions,[]
    out={k:arrays[k]for k in arrays};result=[x.copy()for _,v,f,x in layers];reports=[]
    for i,loops,drift in selected:
        k,v,f,baseline=layers[i]
        if progress:progress(f'Signed anatomical guide: {loops} source hidden loops; p95 drift {drift*1000:.2f} mm')
        layer=build_layer(v,f,'all',1.0)
        r=solve(layer,src,dst,steps=1000,optimizer=partial(optimize_garment_deformer,source_contact_margin=True,axial_anchor=baseline))
        guide=finish_hidden(v,f,clear_guide(v,f,r.fitted.numpy(),S,T),S,T)
        # Original attachment propagation precedes source-disjoint guide guard.
        for j,(_,w,g,x) in enumerate(layers):
            if j==i or any(z[0]==j for z in selected):continue
            q=follow_guide(w,g,result[j],v,f,baseline,guide)
            result[j]=guard_attachment(w,g,result[j],q,S,T)
        result[i]=guard_guide(v,f,baseline,guide,S,T)
        reports.append({'layer':i,'source_hidden_boundary_loops':loops,'prior_drift_mm':drift*1000})
    for (k,v,f,x),q in zip(layers,result):out[k+'fitted']=q
    restored,_=restore_meshes(source,out)
    if set(restored)!=set(positions):raise ValueError('Signed guide changed native mesh domain')
    return restored,reports
