"""Source-anatomy construction constraint for the LoBoFit outfit pipeline.

The continuous cubic construction field maps the actual hidden source anatomy
to the target anatomy. The authored terminal structure is carried with its
source-relative shape, and adjacent supported garment charts share the field.
No outfit IDs, body families, or race/gender names determine the construction.

This module produces a geometry proposal only. The native export, garment
topology, sex/race bone retirement and motion safety gates remain with the
production caller. Never export the source/target support triangles.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import BSpline
from scipy.linalg import solve
from scipy.optimize import minimize
from surface_distance import closest_surface, crossings


class ConstructionUnavailable(ValueError):
    """Insufficient structural or anatomical evidence for a proposal."""


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray


def _unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def frame(rig, side):
    ankle = rig[f"j_asi_d_{side}"]
    toe = rig[f"j_asi_e_{side}"]
    knee = rig[f"j_asi_c_{side}"]
    up = np.array([0., 1., 0.])
    forward = toe-ankle
    forward = _unit(forward-up*(forward@up))
    right = _unit(np.cross(up, forward))
    forward = _unit(np.cross(right, up))
    axes = np.column_stack([right, up, forward])
    if abs(np.linalg.det(axes)-1.)>1e-7 or knee[1]-ankle[1]<=1e-5:
        raise ConstructionUnavailable("Incomplete native terminal landmarks")
    return ankle, axes, float(knee[1]-ankle[1])


def segments(T,y):
    lo=T[:,:,1].min(1);hi=T[:,:,1].max(1);T=T[(lo<y)&(hi>y)]
    E=np.stack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1);a=E[:,:,0,1];b=E[:,:,1,1];valid=(a-y)*(b-y)<0
    w=(y-a)/np.where(np.abs(b-a)>1e-15,b-a,1)
    P=E[:,:,0]+w[:,:,None]*(E[:,:,1]-E[:,:,0]);ok=valid.sum(1)==2
    return P[ok][valid[ok]].reshape(-1,2,3)[:,:,[0,2]]


def points(seg, cap=None):
 if cap is None:return seg.reshape(-1,2)
 vals=[]
 for a,b in seg:
  if a[1]<=cap:vals.append(a)
  if b[1]<=cap:vals.append(b)
  if (a[1]-cap)*(b[1]-cap)<0:vals.append(a+(b-a)*(cap-a[1])/(b[1]-a[1]))
 return np.asarray(vals).reshape(-1,2)

def cross_hull(pts,dirs):
 if len(pts)<4:return None
 try:h=ConvexHull(pts)
 except Exception:return None
 c=pts[h.vertices].mean(0);n=h.equations[:,:2];a=h.equations[:,2]
 den=dirs@n.T;r=np.min(np.where(den>1e-8,-(c@n.T+a)[None,:]/np.maximum(den,1e-8),np.inf),axis=1)
 if not np.isfinite(r).all() or r.min()<1e-6:return None
 return c+r[:,None]*dirs

def foot_extents(T):
 v=T.reshape(-1,3);v=v[v[:,1]<0.]
 if len(v)<4 or np.any(np.ptp(v,axis=0)<=1e-6):raise ConstructionUnavailable("Incomplete terminal anatomical reference")
 return v.min(0),v.max(0)

def platform_components(V,F,ankle,fr):
 # Source structural floor component: actual continuous low flat part with
 # extent far exceeding its thickness. No item names or target-specific rules.
 k=np.sign(ankle[0]);sel=np.flatnonzero(V[:,0]*k>0);v=(V[sel]-ankle)@fr
 _,iv=np.unique(np.round(V/1e-6),axis=0,return_inverse=True);wf=iv[F];e=np.concatenate([wf[:,[0,1]],wf[:,[1,2]],wf[:,[2,0]]])
 G=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(iv.max()+1,iv.max()+1));_,lab=connected_components(G,directed=False);lab=lab[iv[sel]]
 options=[]
 for j in np.unique(lab):
  mask=lab==j;p=v[mask];ext=np.ptp(p,axis=0)
  if len(p)>25 and ext[2]>2*ext[1] and p[:,1].max()<.008:
   options.append((float(ext[0]*ext[2]),p))
 return max(options,key=lambda x:x[0])[1] if options else np.empty((0,3))

def farthest(P,n):
 if len(P)<=n:return P
 sel=[np.argmin(P[:,1])];d=np.linalg.norm(P-P[sel[0]],axis=1)
 for _ in range(n-1):
  i=np.argmax(d);sel.append(i);d=np.minimum(d,np.linalg.norm(P-P[i],axis=1))
 return P[sel]

def build_map(S,T,Ls,Lt,plate,domain,contact_points,contact_triangles,retained_source,report,mode='balanced'):
 dirs=np.c_[np.cos(np.linspace(0,2*np.pi,24,endpoint=False)),np.sin(np.linspace(0,2*np.pi,24,endpoint=False))]
 ss0,ss1=foot_extents(S);tt0,tt1=foot_extents(T)
 # Full anatomical foot dimensions. Use the actual surface extrema, not the
 # skeleton bone lengths alone or previous boot dimensions.
 footscale=(tt1-tt0)/np.maximum(ss1-ss0,1.e-8);footcenter=(ss0+ss1)/2;tarcenter=(tt0+tt1)/2
 A=[];B=[];W=[];labels=[]
 def append(a,b,smooth,label):
  A.extend(a);B.extend(b);W.extend([smooth]*len(a));labels.extend([label]*len(a))
 # Actual foot cross-sections normal to native longitudinal axis. Correspond
 # heel->ankle->toe using actual skin range and native forward origin.
 for z in np.linspace(.025,.975,21):
  zs=ss0[2]+z*(ss1[2]-ss0[2]);zt=tt0[2]+z*(tt1[2]-tt0[2])
  # Above-ankle tissue belongs to the shin. Clip only for section
  # correspondence; complete body remains for later collision evaluation.
  a=cross_hull(points(segments(S[:,:,[0,2,1]],zs),(0.002/.408)*Ls),dirs)
  b=cross_hull(points(segments(T[:,:,[0,2,1]],zt),(0.002/.408)*Lt),dirs)
  if a is None or b is None:continue
  append(np.c_[a[:,0],a[:,1],np.full(len(a),zs)],np.c_[b[:,0],b[:,1],np.full(len(b),zt)],.002,'foot')
 # Source and target ankle/calf sampled from their ACTUAL native skin
 # contours, taking native source/target corresponding axial station.
 for y in np.linspace(.025,.96,22):
  ys=y*Ls;yt=y*Lt;a=cross_hull(points(segments(S,ys)),dirs);b=cross_hull(points(segments(T,yt)),dirs)
  if a is None or b is None:continue
  append(np.c_[a[:,0],np.full(len(a),ys),a[:,1]],np.c_[b[:,0],np.full(len(b),yt),b[:,1]],.002,'calf')
 # Native ankle correspondence: stabilizes the anatomical orientation.
 # Section samples set the real surface; the skeleton supplies the hinge.
 append(np.zeros((1,3)),np.zeros((1,3)),.0003,'ankle')
 # The author's sole is not anatomical skin. Preserve its source geometry
 # by expressing its construction relative to actual source foot footprint,
 # then scaling that independent shape to the target's actual footprint.
 # This fits platform height by horizontal body scale, retaining source design.
 if len(plate):
  P=farthest(plate,90)
  desired=tarcenter+(P-footcenter)*footscale
  desired[:,1]=tt0[1]+(P[:,1]-ss0[1])*np.sqrt(footscale[0]*footscale[2])
  append(P,desired,.0002 if mode=='balanced' else .00005,'sole')
 # One low-dimensional volumetric spline field over the *entire* native
 # source foot and calf. Unlike unconstrained RBF interpolation, neighboring
 # coefficients cannot create local spikes. Physical second differences
 # regularize the deformation, preserving folds, eyelets, and sole contours.
 A=np.asarray(A);B=np.asarray(B);labels=np.asarray(labels)
 if np.count_nonzero(labels=="foot")<72 or np.count_nonzero(labels=="calf")<72 or not len(plate):
  raise ConstructionUnavailable("Insufficient source/target measured anatomy or structural floor")
 bounds=np.stack([np.minimum(A.min(0),domain.min(0)),np.maximum(A.max(0),domain.max(0))])
 extent=bounds[1]-bounds[0];unit=float(ss1[2]-ss0[2])
 dims=np.clip(np.ceil(extent/(unit*.20)).astype(int)+3,4,11)
 def bmat(P):
  x=np.clip((P-bounds[0])/extent,0,1)
  mat=[]
  for axis,k in enumerate(dims):
   knots=np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
   mat.append(BSpline.design_matrix(x[:,axis],knots,3).toarray())
  return np.einsum("ij,ik,il->ijkl",*mat).reshape(len(P),-1)
 M=bmat(A);N=M.shape[1];weight=np.where(labels=='sole',10.,np.where(labels=='ankle',3.,1.))
 # Structured shape constraints: a smooth Jacobian across the entire
 # original garment, rather than floor patches or local crease imprints.
 I=np.arange(N).reshape(dims);reg=[]
 for axis in range(3):
  order=np.moveaxis(I,axis,0);diff=np.diff(np.eye(dims[axis]),n=2,axis=0)
  for other in np.ndindex(order.shape[1:]):
   ids=order[(slice(None),)+other]
   for dd in diff:
    row=np.zeros(N);row[ids]=dd;reg.append(row*(unit*.2/(extent[axis]/max(1,dims[axis]-3)))**2)
 # Penalize shear changes as well, particularly around the instep.
 for ax in range(3):
  for bx in range(ax+1,3):
   for ids in np.ndindex(tuple(np.array(dims)-np.eye(3,dtype=int)[ax]-np.eye(3,dtype=int)[bx])):
    i=np.array(ids);j=i+np.eye(3,dtype=int)[ax];k=i+np.eye(3,dtype=int)[bx];l=j+np.eye(3,dtype=int)[bx]
    row=np.zeros(N);row[I[tuple(i)]]=1;row[I[tuple(j)]]=-1;row[I[tuple(k)]]=-1;row[I[tuple(l)]]=1
    reg.append(row*.6)
 R=np.asarray(reg);lam=1.5 if mode=='balanced' else .5
 # Regularize *displacement* relative to the original coordinate field,
 # using a smooth volume fit with a weak affine prior.
 X=np.c_[A,np.ones(len(A))];aff=np.linalg.lstsq(X*weight[:,None],B*weight[:,None],rcond=None)[0]
 residual=B-X@aff
 H=M.T@(weight[:,None]*M)+lam*(R.T@R)+np.eye(N)*.005
 coef=solve(H,M.T@(weight[:,None]*residual),assume_a='pos')
 # Same cage, fixed original shape objective. Solve exact contact
 # constraints in its coefficients, jointly on every source-supported lower
 # garment surface. This is not a vertex-push or after-the-fact mesh patch.
 CP=np.asarray(contact_points)
 cp,_,sd,_,_=closest_surface(CP,S)
 ret=closest_surface(cp,retained_source)[3]<.004
 keep=(sd>=-1e-5)&ret
 CP=CP[keep];sd=sd[keep]
 if not len(CP):raise ConstructionUnavailable("No certified retained-source contact samples")
 G=csr_matrix(bmat(CP));affine=np.c_[CP,np.ones(len(CP))]@aff
 # A small source-relative clearance; rigid source foot shape remains
 # governed by the same high-weight sole/foot correspondence constraints.
 goal=np.clip(sd*.2,.00012,.0004)
 start=coef.copy();best=start.copy();best_score=np.inf
 # Physical displacement units: coefficient optimization in mm.
 for it in range(9):
  P=affine+G@coef;_,norm,d,_,_=closest_surface(P,T)
  score=float(np.maximum(goal-d,0).sum());num=int((d<0).sum())
  if score<best_score:best_score=score;best=coef.copy()
  report(dict(stage="sampled_contact",iteration=it,inward_vertices=num,total_depth_mm=round(score*1000,3)))
  if num==0:break
  near=(d<goal+.001)
  if not near.any():break
  J=G[near];N=norm[near];D=(d[near]-goal[near])*1000
  current=(coef-start)*1000
  # Linearize exact signed surface condition around current iteration.
  target=D-(J@current*N).sum(1)
  reg=H*.35
  def fun(x):
   X=x.reshape(-1,3);v=np.maximum(-(target+(J@X*N).sum(1)),0.)
   return .5*float(np.sum(X*(reg@X)))+15.*float(v@v)
  def jac(x):
   X=x.reshape(-1,3);v=np.maximum(-(target+(J@X*N).sum(1)),0.)
   return (reg@X-30.*J.T@(v[:,None]*N)).ravel()
  # Smooth local field, capped by measured target anatomical width rather
  # than a fixed garment/race adjustment.
  maxmove=max(3.,(tt1[0]-tt0[0])*1000*.18)
  bound=[(-maxmove,maxmove)]*(current.size)
  opt=minimize(fun,current.ravel(),jac=jac,method='L-BFGS-B',bounds=bound,options={'maxiter':90,'ftol':1e-8,'gtol':1e-4})
  proposed=start+opt.x.reshape(-1,3)/1000.
  # Evaluate actual new body contacts before committing the shape field.
  chosen=None
  for ratio in [1.,.5,.25]:
   trial=coef+ratio*(proposed-coef);dist=closest_surface(affine+G@trial,T)[2];sc=float(np.maximum(goal-dist,0).sum())
   if sc<score-1e-7:chosen=trial;break
  if chosen is None:break
  coef=chosen
 coef=best
 # Final exact triangle-contact constraints use barycentric samples of
 # *transformed original faces*, not the nonlinear field evaluated at
 # their centroids. This is the geometry that is actually rendered/exported.
 Tri=np.asarray(contact_triangles)
 raw,iv=np.unique(Tri.reshape(-1,3),axis=0,return_inverse=True);face=iv.reshape(-1,3)
 source_cross=np.unique(crossings(Tri,S)[:,0]);fc=Tri.mean(1)
 retained_face=closest_surface(closest_surface(fc,S)[0],retained_source)[3]<.004
 # The same coefficients are used for both domains; no independent garment
 # edits, and constraints are generated from the actual source witnesses.
 GB=csr_matrix(bmat(raw));Faff=np.c_[raw,np.ones(len(raw))]@aff
 bary=np.array([(i/8,j/8,1-(i+j)/8) for i in range(9) for j in range(9-i)])
 frozen=coef.copy()
 def exact_bad(value):
  q=(Faff+GB@value)[face];ids=np.unique(crossings(q,T)[:,0]);ids=np.setdiff1d(ids,source_cross);return ids[retained_face[ids]]
 for step in range(5):
  bad=exact_bad(coef);report(dict(stage='exact_contacts',iteration=step,crossing_faces=len(bad)))
  if not len(bad):break
  ii=face[bad];X=Tri[bad]
  srcP=np.einsum('bi,fij->fbj',bary,X).reshape(-1,3)
  ds=closest_surface(srcP,S)[2];eligible=ds>=-1e-5
  Z=(Faff+GB@coef)[ii]
  P=np.einsum('bi,fij->fbj',bary,Z).reshape(-1,3)
  _,norm,d,_,_=closest_surface(P,T);active=eligible&(d<.0008)
  if not active.any():break
  # Actual face basis: weighted sum of each original vertex stencil.
  G3=GB[ii.ravel()].toarray().reshape(len(ii),3,-1)
  J=csr_matrix(np.einsum('bi,fin->fbn',bary,G3).reshape(-1,G3.shape[-1])[active])
  N=norm[active];dist=d[active]*1000;target=(dist-.30)
  # Guard all already-clear sampled body points near boundary as well.
  allP=affine+G@coef;_,normal,dd,_,_=closest_surface(allP,T);near=dd<goal+.0006
  U=G[near];UN=normal[near];UD=(dd[near]-goal[near])*1000
  reg=H*.9
  def fun(x):
   C=x.reshape(-1,3);h=np.maximum(-(target+(J@C*N).sum(1)),0.);g=np.maximum(-(UD+(U@C*UN).sum(1)),0.)
   return .5*float(np.sum(C*(reg@C)))+95.*float(h@h)+15.*float(g@g)
  def jac(x):
   C=x.reshape(-1,3);h=np.maximum(-(target+(J@C*N).sum(1)),0.);g=np.maximum(-(UD+(U@C*UN).sum(1)),0.)
   return (reg@C-190.*J.T@(h[:,None]*N)-30.*U.T@(g[:,None]*UN)).ravel()
  cap=max(1.,(tt1[0]-tt0[0])*1000*.025)
  opt=minimize(fun,np.zeros(coef.size),jac=jac,method='L-BFGS-B',bounds=[(-cap,cap)]*coef.size,options={'maxiter':100,'ftol':1e-9})
  chosen=None
  for amt in [1.,.75,.5,.25]:
   trial=coef+amt*opt.x.reshape(-1,3)/1000.;n=len(exact_bad(trial))
   if n<len(bad): chosen=trial;break
  if chosen is None:break
  coef=chosen
 report(dict(stage='exact_final',crossing_faces=len(exact_bad(coef))))
 def model(P):
  P=np.asarray(P);return np.c_[P,np.ones(len(P))]@aff+bmat(P)@coef
 error=np.linalg.norm(model(A)-B,axis=1)*1000
 report(dict(stage='shape',source_extent_mm=((ss1-ss0)*1000).tolist(),target_extent_mm=((tt1-tt0)*1000).tolist(),control_shape=dims.tolist(),shape_residual_mm=np.percentile(error,[50,95,100]).tolist(),floor_residual_mm=np.percentile(error[labels=='sole'],[50,95]).tolist()))
 return model

def propose_terminal_construction(shells, adjacent, adjacent_baseline, source_body,
                                  target_body, source_landmarks, target_landmarks,
                                  retained_source, *, report=None):
    """Produce candidate coordinates in the original native vertex domains.

    The caller supplies the terminal structural domain and source-supported
    neighboring garment domains from its source geometry/anatomy analysis.
    The approved shape uses only untouched source positions, not the old
    fitted footwear. The earlier neighboring fit is retained outside the
    actual terminal region.
    """
    shell=list(shells);near=list(adjacent);old=list(adjacent_baseline)
    if not shell or len(near)!=len(old):
        raise ConstructionUnavailable("Missing original garment domains")
    for mesh in shell+near:
        v=np.asarray(mesh.vertices);f=np.asarray(mesh.faces)
        if (v.ndim!=2 or v.shape[1]!=3 or not len(v) or
                f.ndim!=2 or f.shape[1]!=3 or not len(f) or
                f.dtype.kind not in "iu" or np.min(f)<0 or np.max(f)>=len(v) or
                not np.isfinite(v).all()):
            raise ConstructionUnavailable("Invalid authored triangle domain")
    for mesh,coords in zip(near,old):
        if np.shape(coords)!=mesh.vertices.shape or not np.isfinite(coords).all():
            raise ConstructionUnavailable("Neighboring native vertex domain changed")
    S=np.asarray(source_body);T=np.asarray(target_body);skin=np.asarray(retained_source)
    for value in (S,T,skin):
        if value.ndim!=3 or value.shape[1:]!=(3,3) or not len(value) or not np.isfinite(value).all():
            raise ConstructionUnavailable("Incomplete anatomical surface")
    V=np.vstack([m.vertices for m in shell])
    off=np.r_[0,np.cumsum([len(m.vertices)for m in shell])]
    F=np.vstack([m.faces+off[i]for i,m in enumerate(shell)])
    Z=V.copy();ZL=[np.array(coords,copy=True)for coords in old]
    reports=[]
    covered=np.zeros(len(V),bool)
    for side in ("l","r"):
        sa,fs,Ls=frame(source_landmarks,side)
        ta,ft,Lt=frame(target_landmarks,side)
        sign=np.sign(sa[0]);idx=np.flatnonzero(V[:,0]*sign>0)
        if not len(idx):continue
        if np.sign(ta[0])!=sign or np.any(covered[idx]):
            raise ConstructionUnavailable("Ambiguous bilateral native frame")
        S0=(S[S.mean(1)[:,0]*sign>0]-sa)@fs
        T0=(T[T.mean(1)[:,0]*sign>0]-ta)@ft
        SS=(skin[skin.mean(1)[:,0]*sign>0]-sa)@fs
        plate=platform_components(V,F,sa,fs)
        local=(V[idx]-sa)@fs
        upper=local[:,1].max()
        BF=V[F];BF=BF[BF.mean(1)[:,0]*sign>0]
        C=[local,(BF.mean(1)-sa)@fs];CTR=[(BF-sa)@fs]
        for mesh in near:
            vv=mesh.vertices;ff=mesh.faces
            vlocal=(vv-sa)@fs;select=(vv[:,0]*sign>0)&(vlocal[:,1]<=upper+.03*Ls)
            if select.any():C.append(vlocal[select])
            tt=vv[ff].mean(1);x=(tt-sa)@fs;sel=(tt[:,0]*sign>0)&(x[:,1]<=upper+.03*Ls)
            if sel.any():
                C.append(x[sel]);CTR.append((vv[ff[sel]]-sa)@fs)
        def emit(event):
            event=dict(event,side=side)
            reports.append(event)
            if report is not None:report(event)
        mapper=build_map(S0,T0,Ls,Lt,plate,local,np.vstack(C),np.vstack(CTR),SS,emit)
        Z[idx]=ta+mapper(local)@ft.T
        covered[idx]=True
        for i,mesh in enumerate(near):
            v=mesh.vertices;ii=np.flatnonzero(v[:,0]*sign>0);x=(v[ii]-sa)@fs
            weight=np.clip((upper+.13*Ls-x[:,1])/(.13*Ls),0,1)
            weight=weight**3*(10-15*weight+6*weight*weight)
            good=weight>0
            if good.any():
                q=ta+mapper(x[good])@ft.T;ids=ii[good]
                ZL[i][ids]+=weight[good,None]*(q-ZL[i][ids])
    if not covered.all() or not np.isfinite(Z).all() or not all(np.isfinite(q).all() for q in ZL):
        raise ConstructionUnavailable("Not every original terminal vertex has a finite correspondence")
    return ([Z[off[i]:off[i+1]].astype(np.float32) for i in range(len(shell))],
            [q.astype(np.float32) for q in ZL],
            reports)
