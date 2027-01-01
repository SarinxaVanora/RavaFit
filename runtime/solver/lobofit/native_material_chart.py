"""Native anatomical chart: source/target region-certified cylindrical material charts.
Only original body-supported material with incompatible target anatomy is eligible.
No item, race or gender labels choose the correction.
"""
from pathlib import Path
import json,ast,numpy as np
from .rig import landmarks,reduce_weights,skeleton,KeyBonesNames
from surface_distance import closest_surface

def bary(point,tri):
 a,b,c=tri.transpose(1,0,2);u=b-a;v=c-a;r=point-a;uu=(u*u).sum(1);uv=(u*v).sum(1);vv=(v*v).sum(1);ru=(r*u).sum(1);rv=(r*v).sum(1);den=uu*vv-uv*uv
 w1=np.divide(vv*ru-uv*rv,den,out=np.zeros_like(ru),where=den>1e-20);w2=np.divide(uu*rv-uv*ru,den,out=np.zeros_like(rv),where=den>1e-20)
 w=np.clip(np.c_[1-w1-w2,w1,w2],0,1);return w/np.maximum(w.sum(1)[:,None],1e-12)
def surface(refs):
 vv,ff,ww=[],[],[];off=0
 for obj,name in refs:
  x=obj.data(name);v=x['V'];f=x['F'];w=reduce_weights(x['W'],x['joint_names'],landmarks(obj).parents)
  vv.append(v);ff.append(f+off);ww.append(w);off+=len(v)
 return np.vstack(vv),np.vstack(ff),np.vstack(ww)
def closest(P,X,F,W):
 point,norm,sign,dist,idx=closest_surface(P,X[F]);b=bary(point,X[F[idx]])
 return np.einsum('ni,nij->nj',b,W[F[idx]]),dist,point,norm,sign
def frame(B,r):
 return np.column_stack([B.lx_coord[r],B.ly_coord[r],B.lz_coord[r]])
def chart_world(V,B,r):
 f=frame(B,r);x=(V-B.headArray[r])@f
 return x[:,2],x[:,:2]/np.maximum(np.linalg.norm(x[:,:2],axis=1)[:,None],1e-12),np.linalg.norm(x[:,:2],axis=1)
def soft(x):x=np.clip(x,0,1);return x*x*(3-2*x)

class NativeRegionChart:
 def __init__(self,S,T,sp,tp):
  self.S=S;self.T=T;self.sb=skeleton(sp);self.tb=skeleton(tp);self.cache={}
 def build(self,r):
  sx,sf,sw=self.S;tx,tf,tw=self.T
  sz,sa,srad=chart_world(sx,self.sb,r);tz,ta,trad=chart_world(tx,self.tb,r)
  sm=(sw[:,r]>.75);tm=(tw[:,r]>.75)
  if sm.sum()<20 or tm.sum()<20:return None
  # Exact region-supported skin range; do not include adjacent pelvis or digits.
  sl,sh=np.quantile(sz[sm],[.005,.995]);tl,th=np.quantile(tz[tm],[.005,.995]);rad=np.median(trad[tm])
  if min(sh-sl,th-tl,rad)<.005:return None
  # Restrict finite target triangle support to the same anatomical region.
  keep=(tw[tf,r].min(1)>.60);faces=tf[keep]
  if len(faces)<20:return None
  # Determine whether the selected native region has a complete
  # circumference at its proximal axial extent. The target pelvis
  # cannot act as a substitute for an absent compatible limb ring.
  tc0=np.c_[ta*rad,tz]
  steps=np.linspace(tl,th,81);angle=np.linspace(-np.pi,np.pi,64,endpoint=False)
  probes=np.asarray([[rad*np.cos(t),rad*np.sin(t),q]for q in steps for t in angle])
  distances=closest_surface(probes,tc0[faces])[3].reshape(len(steps),-1)
  complete=np.flatnonzero(np.mean(distances<.004,axis=1)>.94)
  if not len(complete):return None
  tl=max(tl,float(steps[complete[0]]))
  if th-tl<.02:return None
  target_chart=np.c_[ta*rad,tz-tl]
  tri=tx[faces];fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);fn/=np.maximum(np.linalg.norm(fn,axis=1)[:,None],1e-12)
  return sl,sh,tl,th,rad,target_chart,faces,fn
 def query(self,r,P,signed):
  if r not in self.cache:self.cache[r]=self.build(r)
  model=self.cache[r]
  if model is None:return None
  sl,sh,tl,th,rad,tc,faces,fn=model;tx,tf,tw=self.T
  z,a,srad=chart_world(P,self.sb,r);qz=(z-sl)/(sh-sl)*(th-tl)
  srcchart=np.c_[a*rad,qz]
  hit,_,_,dist,ids=closest_surface(srcchart,tc[faces]);b=bary(hit,tc[faces[ids]])
  point=np.einsum('ni,nij->nj',b,tx[faces[ids]]);weights=np.einsum('ni,nij->nj',b,tw[faces[ids]])
  normal=fn[ids];_,_,tr=chart_world(point,self.tb,r);ratio=np.clip(tr/np.maximum(srad,.002),.35,3)
  # Correct signed radial gap, including the source's deliberate inward returns.
  anchor=point+normal*(signed*ratio)[:,None]
  confidence=soft((.020-dist)/.015)*soft((weights[:,r]-.52)/.08)
  return anchor,normal,confidence,weights
 def repair(self,v,Q,garment_w,active_regions=None):
  sx,sf,sw=self.S;tx,tf,tw=self.T
  srcw,sd,sp,sn,sg=closest(v,sx,sf,sw);tgtw,*_=closest(Q,tx,tf,tw)
  delta=np.zeros_like(Q);normal=np.zeros_like(Q);anchors=np.zeros_like(Q);conf=np.zeros(len(v));report=[]
  for r,n in enumerate(KeyBonesNames):
   # Cylindrical skeletal segments are an anatomical class. Hands and
   # feet have their own exact native distal/posed terminal charts.
   if not n.endswith(('UpLeg','Leg','Arm','ForeArm')) or n.endswith(('Crotch','Shoulder','Hand','Foot')):continue
   supported=(garment_w[:,r]>.80)&(srcw[:,r]>.80)&(sd<.025)
   if supported.sum()<15:continue
   mismatch=supported&(tgtw[:,r]<.55)
   if active_regions is None:
    if mismatch.sum()<8 or mismatch.sum()/supported.sum()<.06:continue
   elif n not in active_regions:continue
   # A single region coordinate field for all supported material. Never
   # snap just individual bad points onto a new nearest surface.
   compat=np.minimum(garment_w,srcw).sum(1)
   use=(garment_w[:,r]>.55)&(srcw[:,r]>.55)&(sd<.025)&(compat>.8)
   ids=np.flatnonzero(use);x=self.query(r,sp[ids],sg[ids])
   if x is None:continue
   a,no,co,wo=x
   w=soft((np.minimum(garment_w[ids,r],srcw[ids,r])-.50)/.08)*soft((compat[ids]-.80)/.15)*soft((.025-sd[ids])/.015)*co
   choose=w>conf[ids];ii=ids[choose];weights=w[choose]
   delta[ii]=(a[choose]-Q[ii])*weights[:,None];anchors[ii]=a[choose];normal[ii]=no[choose];conf[ii]=weights
   report.append((n,int(supported.sum()),int(mismatch.sum()),int((weights>.5).sum()),float(np.max(np.linalg.norm(delta[ii],axis=1),initial=0))*1000))
  return Q+delta,anchors,normal,conf,report

def coherent_prior(V,F,raw,confidence):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    U,inv,n=np.unique(np.round(V,7),axis=0,return_inverse=True,return_counts=True)
    d=np.zeros_like(U);np.add.at(d,inv,raw);d/=n[:,None]
    c=np.zeros(len(U));np.maximum.at(c,inv,confidence)
    f=inv[F];E=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);E=E[E[:,0]!=E[:,1]]
    dist=np.linalg.norm(U[E[:,0]]-U[E[:,1]],axis=1);w=1/np.maximum(dist,.0005)
    G=sparse.csr_matrix((np.r_[w,w],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(U),len(U)))
    _,lab=connected_components(G,directed=False)
    active=np.unique(lab[np.linalg.norm(d,axis=1)>.001]);ids=np.flatnonzero(np.isin(lab,active))
    if not len(ids):return raw
    G=G[ids][:,ids];norm=np.asarray(G.sum(1)).ravel();L=sparse.eye(len(ids))-sparse.diags(1/np.maximum(norm,1e-12))@G
    weight=.7+2.3*c[ids];M=sparse.diags(weight)+8.*(L.T@L);d[ids]=spsolve(M.tocsc(),weight[:,None]*d[ids])
    return d[inv]

def shape_support(V,F,face_offsets,Q,ratio):
    """Localised source-smooth curvature diagnosis on fitted material."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    from .source_hinge_authority import SourceHingeAuthority
    h=SourceHingeAuthority(V,F,face_offsets,ratio)
    all_ids=np.arange(len(h.pairs))
    if not len(all_ids):return np.zeros(len(V))
    a,*_=h._angle(Q*1000,all_ids);b,*_=h._angle(V*1000,all_ids)
    excess=(b<np.deg2rad(12))&(a>np.deg2rad(35))&(a-b>np.deg2rad(30))
    faces=h.pairs[excess].reshape(-1,3)
    if not len(faces):return np.zeros(len(V))
    # Group by connected source geometry, not by equipment names or render materials.
    U,inv=np.unique(np.round(V,7),axis=0,return_inverse=True);f=inv[F]
    e=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);e=e[e[:,0]!=e[:,1]]
    d=np.linalg.norm(U[e[:,0]]-U[e[:,1]],axis=1)
    G=sparse.csr_matrix((np.r_[d,d],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(U),len(U)))
    from scipy.sparse.csgraph import connected_components
    _,lab=connected_components(G,directed=False)
    selected=np.unique(np.sort(faces,axis=1),axis=0);tri=V[selected];area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);labels=lab[inv[selected[:,0]]]
    area_per=np.bincount(labels,weights=area,minlength=lab.max()+1)
    # Do not alter small isolated triangulation differences.
    select=area_per[labels]>.0005
    if not select.any():return np.zeros(len(V))
    seeds=np.unique(inv[selected[select].ravel()])
    dist=dijkstra(G,directed=False,indices=seeds,min_only=True,limit=.03)
    return soft((.03-dist[inv])/.03)

def continuation_input(z,domains,names,records,base,pose_owners,emit):
    if not records:return None
    src_names=list(names.values());V=np.vstack([z[n+'_V']for n in src_names]);Q=np.vstack([z[n+'_Q']for n in src_names]);base_Q=np.vstack([base[n]for n in src_names])
    offsets=np.r_[0,np.cumsum([len(z[n+'_V'])for n in src_names])];F=np.vstack([z[n+'_F']+i for n,i in zip(src_names,offsets)]);face_offsets=np.r_[0,np.cumsum([len(z[n+'_F'])for n in src_names])]
    result={k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in z.items()};raw=np.zeros_like(Q);conf=np.zeros(len(V));selected={};cache={}
    # Discover only current target miscorrespondence persisting after the
    # ordinary physical fit, with original skin/garment influence agreement.
    for j,(k,n) in enumerate(names.items()):
        owner=k[0]
        if owner in pose_owners or owner not in records:continue
        if owner not in cache:
            g,b,_,refs=records[owner]
            try:cache[owner]=(g,NativeRegionChart(surface([(g,m)for m in sorted(b)]),surface(refs),landmarks(g),landmarks(refs[0][0])) if b and refs else None)
            except (KeyError,ValueError,IndexError,np.linalg.LinAlgError):cache[owner]=(g,None)
        g,c=cache[owner]
        if c is None:continue
        try:
            d=domains[k];w=reduce_weights(d['W'],d['joint_names'],landmarks(g).parents)
            a,b=offsets[j:j+2];_,_,_,_,rep=c.repair(V[a:b],base_Q[a:b],w)
            selected.setdefault(owner,set()).update(r[0]for r in rep)
        except (KeyError,ValueError,IndexError,np.linalg.LinAlgError):continue
    for j,(k,n) in enumerate(names.items()):
        owner=k[0]
        if not selected.get(owner):continue
        g,c=cache[owner];d=domains[k]
        try:
            w=reduce_weights(d['W'],d['joint_names'],landmarks(g).parents)
            a,b=offsets[j:j+2];new,anchors,normals,weight,report=c.repair(V[a:b],Q[a:b],w,selected[owner])
        except (KeyError,ValueError,IndexError,np.linalg.LinAlgError):continue
        if not report:continue
        raw[a:b]=new-Q[a:b];conf[a:b]=weight
        ok=weight>.02
        for r in report:emit(f'Certified native anatomical material correspondence: {r[0]}, {r[2]}/{r[1]} incompatible anchor witnesses, {r[3]} corrected sites.')
        result[n+'_body_anchor'][ok]=anchors[ok];result[n+'_body_normal'][ok]=normals[ok]
        for label in ['body_confidence','local_contact_confidence','A']:
            result[n+'_'+label][ok]=np.maximum(result[n+'_'+label][ok],weight[ok])
    grid=z.get('grid_coordinates',V)
    if np.any(conf>.02):
        delta=coherent_prior(grid,F,raw,conf)
        authority=soft((np.linalg.norm(delta,axis=1)-.001)/.008)
        seeded=Q+delta
        # Same fit continuation starts from the already computed physically
        # fitted state outside the independently certified material chart.
        hybrid=base_Q+(seeded-base_Q)*authority[:,None]
        emit(f'Source-connected anatomical continuation: {int(np.count_nonzero(authority>.01))} sites; preserve unaffected material.')
    else:
        ratio=float(np.ptp(z['T'].reshape(-1,3),axis=0)[1]/np.ptp(z['S'].reshape(-1,3),axis=0)[1])
        authority=shape_support(V,F,face_offsets,base_Q,ratio)
        if not np.any(authority>.01):return None
        hybrid=base_Q.copy()
        emit(f'Source-authored curvature continuation: {int(np.count_nonzero(authority>.01))} sites; preserve unaffected material.')
    # Exact source seam authority is maintained throughout both phases.
    _,inv,counts=np.unique(np.round(grid,7),axis=0,return_inverse=True,return_counts=True)
    a=np.zeros(len(counts));np.maximum.at(a,inv,authority)
    structure=np.asarray(z.get('structural_groups',np.full(len(V),-1)))>=0
    a[inv[structure]]=0.
    authority=a[inv]
    q=np.zeros((len(counts),3));np.add.at(q,inv,hybrid);q/=counts[:,None];hybrid=q[inv]
    # Do not alter bytes outside the local continuation support.
    hybrid[authority<=.001]=base_Q[authority<=.001]
    for j,n in enumerate(src_names):
        a,b=offsets[j:j+2];result[n+'_Q']=hybrid[a:b].astype('f4')
    result['source_chart_authority']=authority;result['continuation_authority']=1-authority
    result['lock_accepted_continuation']=np.array(True);result['enable_material_continuation']=np.array(True)
    return result
