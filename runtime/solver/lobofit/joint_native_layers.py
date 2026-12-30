"""Source-visible, joint layer clearance candidate in native geometry domains.
No item/race/gender selection. The caller owns strict static/native motion gates.
"""
import numpy as np
from hashlib import blake2b
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import laplacian
from scipy.optimize import minimize
from numba import njit,prange,get_num_threads
from surface_distance import crossings,closest_surface,crossed_faces

@njit(cache=True)
def _trace(O,D,T,offset,ids,L):
 dist=np.full(len(O),np.inf);face=np.full(len(O),-1,np.int64);bary=np.zeros((len(O),3))
 for i in range(len(O)):
  for k in range(offset[i],offset[i+1]):
   f=ids[k];t=T[f];e=t[1]-t[0];g=t[2]-t[0];d=D[i];o=O[i];p=np.cross(d,g);det=np.dot(e,p)
   if abs(det)<1e-11:continue
   inv=1/det;s=o-t[0];u=np.dot(s,p)*inv
   if u<-1e-7 or u>1+1e-7:continue
   q=np.cross(s,e);v=np.dot(d,q)*inv
   if v<-1e-7 or u+v>1+1e-7:continue
   tt=np.dot(g,q)*inv
   if tt>1e-7 and tt<=L and tt<dist[i]:dist[i]=tt;face[i]=f;bary[i,0]=1-u-v;bary[i,1]=u;bary[i,2]=v
 return dist,face,bary
@njit(cache=True,parallel=True)
def _trace_parallel(O,D,T,offset,ids,L):
 dist=np.full(len(O),np.inf);face=np.full(len(O),-1,np.int64);bary=np.zeros((len(O),3))
 for i in prange(len(O)):
  for k in range(offset[i],offset[i+1]):
   f=ids[k];t=T[f];e=t[1]-t[0];g=t[2]-t[0];d=D[i];o=O[i];p=np.cross(d,g);det=np.dot(e,p)
   if abs(det)<1e-11:continue
   inv=1/det;s=o-t[0];u=np.dot(s,p)*inv
   if u<-1e-7 or u>1+1e-7:continue
   q=np.cross(s,e);v=np.dot(d,q)*inv
   if v<-1e-7 or u+v>1+1e-7:continue
   tt=np.dot(g,q)*inv
   if tt>1e-7 and tt<=L and tt<dist[i]:dist[i]=tt;face[i]=f;bary[i,0]=1-u-v;bary[i,1]=u;bary[i,2]=v
 return dist,face,bary
class Ray:
 def __init__(self,t):
  self.t=np.ascontiguousarray(t,dtype=np.float64);c=self.t.mean(1);self.tree=cKDTree(c);self.rad=float(np.linalg.norm(self.t-c[:,None,:],axis=2).max())
 def trace(self,O,D,L):
  O=np.ascontiguousarray(O,dtype=np.float64);D=np.ascontiguousarray(D,dtype=np.float64)
  js=self.tree.query_ball_point(O+D*L*.5,L*.5+self.rad);cnt=np.array([len(j)for j in js],int);off=np.r_[0,np.cumsum(cnt)]
  ids=np.concatenate(js).astype(np.int64)if off[-1]else np.empty(0,np.int64)
  query=_trace_parallel if len(O)>=256 and get_num_threads()>1 else _trace
  return query(O,D,self.t,off,ids,L)
@njit(cache=True,nogil=True)
def raster(xy,dep,W,H):
 depth=np.full((H,W),-1e20);ids=np.full((H,W),-1,np.int64)
 for i in range(len(xy)):
  x0,x1,x2=xy[i,:,0];y0,y1,y2=xy[i,:,1];den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
  if abs(den)<1e-10:continue
  for py in range(max(0,int(np.floor(min(y0,y1,y2)))),min(H-1,int(np.ceil(max(y0,y1,y2))))+1):
   for px in range(max(0,int(np.floor(min(x0,x1,x2)))),min(W-1,int(np.ceil(max(x0,x1,x2))))+1):
    x=px+.5;y=py+.5;u=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/den;v=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/den;w=1-u-v
    if u>=-1e-8 and v>=-1e-8 and w>=-1e-8:
     d=u*dep[i,0]+v*dep[i,1]+w*dep[i,2]
     if d>depth[py,px]:depth[py,px]=d;ids[py,px]=i
 return ids

def view(t,angle,frame=None):
 W=640;H=640;th=np.deg2rad(angle);right=np.array([np.cos(th),0,np.sin(th)]);d=np.array([-np.sin(th),0,np.cos(th)])
 xy=np.stack([t@right,t[:,:,1]],2)
 if frame is None:ctr=(xy.min((0,1))+xy.max((0,1)))/2;scale=min(W*.93/max(np.ptp(xy[:,:,0]),1.e-9),H*.93/max(np.ptp(xy[:,:,1]),1.e-9))
 else:scale,ctr=frame
 xy=(xy-ctr)*scale;xy[:,:,0]+=W/2;xy[:,:,1]=H/2-xy[:,:,1]
 return raster(xy,t@d,W,H),xy,d,(scale,ctr)

def propose_joint_native_layers(sources, fitted, source_skin, target_skin, *,
                                locked=(), locks=None, accept=None, iterations=2, progress=None, occlusion_skin=None, sanitize=None):
    if not sources or not target_skin:return {},{"status":"no_native_authority"}
    # Insertion order of actual original source domains is authoritative.
    md=[];Ss=source_skin;Ts=target_skin;termkeys=set(locked);locks=locks or {}
    for k,d in sources.items():
        v=d["V"];q=np.asarray(fitted[k]["V"],dtype=np.float32);f=d["F"]
        _,iv=np.unique(np.c_[v.astype("f4"),q.astype("f4"),d["W"].astype("f4")],axis=0,return_inverse=True)
        md.append(dict(slot=k[0],name=k[1],V=v,Q=q,F=f,iv=iv,groups=iv.max()+1))
    def emit(*a):
        if progress is not None:progress(" ".join(map(str,a)))
    S=[d['V'][d['F']]for d in md];src=np.concatenate(S);sz=np.r_[0,np.cumsum([len(f)for f in S])];skin=np.asarray(occlusion_skin) if occlusion_skin is not None else (np.vstack(list(Ts.values())) if Ts else np.empty((0,3,3)))
    Q=[d['Q'].copy()for d in md];initial=[q.copy()for q in Q]
    source_cross={};sbox=[(a.min((0,1)),a.max((0,1)))for a in S]
    source_rays={};target_rays={};target_pairs={}
    for i,a in enumerate(S):
     for j in range(i+1,len(S)):
      b=S[j];lo,hi=sbox[i];jl,jh=sbox[j]
      if np.any(hi<jl)or np.any(jh<lo):continue
      source_cross[i,j]=set(map(tuple,crossings(a,b)))
    def witnesses(Q,collect=True):
     T=[q[x['F']]for q,x in zip(Q,md)];tgt=np.concatenate(T);pairs=[]
     box=[(a.min((0,1)),a.max((0,1)))for a in T]
     signatures=[blake2b(np.ascontiguousarray(q).view(np.uint8),digest_size=16).digest()for q in Q]
     for i,a in enumerate(T):
      for j in range(i+1,len(T)):
       b=T[j];lo,hi=box[i];jl,jh=box[j]
       if np.any(hi<jl)or np.any(jh<lo):continue
       key=(signatures[i],signatures[j]);cached=target_pairs.get((i,j))
       if cached is not None and cached[0]==key:new=cached[1]
       else:
        new=set(map(tuple,crossings(a,b)))-source_cross.get((i,j),set());target_pairs[i,j]=(key,new)
       if not new:continue
       hits=np.array(sorted(new));pairs.extend([(i,j,np.unique(hits[:,0])+sz[i]),(j,i,np.unique(hits[:,1])+sz[j])])
     if not pairs:return {},[]
     # A domain may occur in many pairs. Build its exact source ray index
     # once and its current target ray index once per distinct geometry.
     sr={};tr={}
     for j in {j for _,j,_ in pairs}:
      if j not in source_rays:source_rays[j]=Ray(S[j])
      sr[j]=source_rays[j];cached=target_rays.get(j)
      if cached is None or cached[0]!=signatures[j]:cached=(signatures[j],Ray(T[j]));target_rays[j]=cached
      tr[j]=cached[1]
     scale=float(max(np.ptp(tgt[:,:,1]),1.e-6)/max(np.ptp(src[:,:,1]),1.e-6));counts={};W=[]
     for a in range(0,360,30):
      ids,xy,d,_=view(np.vstack([tgt,skin]),float(a));ids[ids>=len(tgt)]=-1
      flat=ids.ravel();pixel_domains={i:np.flatnonzero((flat>=sz[i])&(flat<sz[i+1]))for i in {i for i,_,_ in pairs}}
      for i,j,faces in pairs:
       visible=pixel_domains[i];pixel=visible[np.isin(flat[visible],faces)];py,px=np.divmod(pixel,ids.shape[1]);f=flat[pixel]
       if not len(f):continue
       tt=xy[f];x=px+.5;y=py+.5;x0,x1,x2=tt[:,:,0].T;y0,y1,y2=tt[:,:,1].T
       den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);u=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/den;v=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/den;ba=np.c_[u,v,1-u-v]
       P=np.einsum('ni,nij->nj',ba,src[f]);X=np.einsum('ni,nij->nj',ba,tgt[f]);D=np.broadcast_to(d,(len(f),3)).copy()
       sd,sf,sb=sr[j].trace(P,D,.025);ok=np.isfinite(sd)&(sd>.0001)
       X=X[ok];D=D[ok];sf=sf[ok];sb=sb[ok];sd=sd[ok];f=f[ok];ba=ba[ok]
       if not len(X):continue
       rev,tf,tb=tr[j].trace(X,-D,.009*scale);ok=np.isfinite(rev)&(rev>.0001)
       if not ok.any():continue
       exp=np.einsum('ni,nij->nj',sb[ok],S[j][sf[ok]]);act=np.einsum('ni,nij->nj',tb[ok],S[j][tf[ok]])
       good=np.linalg.norm(exp-act,axis=1)<.018;num=int(good.sum())
       if num:
        counts[i,j]=counts.get((i,j),0)+num
        if collect:
         # Keep signed source-order witness in terms of exact source triangle barycentric weights.
         W.append((i,j,md[i]['F'][f[ok][good]-sz[i]],ba[ok][good],md[j]['F'][tf[ok][good]],tb[ok][good],D[ok][good],rev[ok][good]+np.clip(sd[ok][good]*.15,.0001,.00035)))
     return counts,W
    def body_hits(i,q):
     x=md[i];s=x['slot']
     if s not in Ss or s not in Ts:return set()
     return set(crossed_faces(q[x['F']],Ts[s]).tolist())-x['source_cross']
    for x in md:
     s=x['slot'];iv=x['iv'];f=x['F'];e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);ee=iv[e];ee=np.unique(np.sort(ee,axis=1),axis=0);ee=ee[ee[:,0]!=ee[:,1]]
     x['G']=sparse.coo_matrix((np.ones(2*len(ee)),(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(x['groups'],x['groups'])).tocsr()
     if s in Ss and s in Ts:
      v=x['V'];ss=closest_surface(v,Ss[s]);x['source_cross']=set(crossed_faces(v[f],Ss[s]).tolist());x['valid']=(ss[2]>=-.00005)&(ss[3]<.014)
    baseline=[body_hits(i,q)for i,q in enumerate(Q)]
    def solve_joint(Q,W):
     seed=[[]for _ in md]
     for i,j,fa,ba,fb,bb,n,depth in W:seed[i].extend(fa.ravel());seed[j].extend(fb.ravel())
     num=0;maps=[];blocks=[]
     for i,x in enumerate(md):
      idx=np.unique(x['iv'][seed[i]])if seed[i]else np.empty(0,int);G=x['G']
      if (x['slot'],x['name'])in termkeys:idx=np.empty(0,int)
      fr=idx.copy()
      for _ in range(3):fr=np.unique(G[fr].indices);idx=np.union1d(idx,fr)
      idx=np.setdiff1d(idx,np.unique(x['iv'][np.asarray(locks.get((x['slot'],x['name']),[]),int)]))
      mp=np.full(x['groups'],-1,int);mp[idx]=np.arange(len(idx))+num;maps.append(mp[x['iv']]);num+=len(idx)
      if len(idx):
       L=laplacian(G).tocsr()[idx][:,idx];blocks.append(L*.8+sparse.eye(len(idx))*.12)
     if not num:return [np.zeros_like(q)for q in Q]
     H=sparse.block_diag(blocks,format='csr')
     def block(ids,bar,n,sign):
      m=len(ids);rr=np.repeat(np.arange(m),3);ii=ids.ravel();val=bar.ravel()*sign;valid=ii>=0
      A=sparse.coo_matrix((val[valid],(rr[valid],ii[valid])),shape=(m,num)).tocsr()
      return sparse.hstack([A.multiply(n[:,k,None])for k in range(3)],format='csr')
     matrices=[];D=[];Wg=[]
     for i,j,fa,ba,fb,bb,n,depth in W:
      J=block(maps[j][fb],bb,n,1)+block(maps[i][fa],ba,n,-1)
      use=np.asarray(np.abs(J).sum(1)).ravel()>1e-9
      if use.any():matrices.append(J[use]);D.append(depth[use]*1000);Wg.append(np.full(use.sum(),5.))
     # Body guard: signed inequalities on genuine source exterior points, don't
     # let correcting inner layers press them into already retained native skin.
     for i,x in enumerate(md):
      s=x['slot']
      if s not in Ss or s not in Ts:continue
      ids=np.flatnonzero((maps[i]>=0)&x['valid'])
      if not len(ids):continue
      _,n,d,_,_=closest_surface(Q[i][ids],Ts[s])
      # Protect the achieved current clearance, don't force a previously
      # permitted source contact to lift merely for this layer solve.
      required=np.minimum(d,.00018)-d
      near=d<.004
      if not near.any():continue
      a=maps[i][ids[near]];k=len(a);M=sparse.coo_matrix((np.ones(k),(np.arange(k),a)),shape=(k,num)).tocsr()
      J=sparse.hstack([M.multiply(n[near,j,None])for j in range(3)],format='csr')
      matrices.append(J);D.append(required[near]*1000);Wg.append(np.full(k,75.))
     A=sparse.vstack(matrices).tocsr();goal=np.concatenate(D);we=np.concatenate(Wg);H3=sparse.block_diag([H]*3,format='csr')
     def fun(z):
      v=np.maximum(goal-A@z,0);return .5*float(z@(H3@z))+float(np.dot(we*v,v))
     def jac(z):
      v=np.maximum(goal-A@z,0);return H3@z-2*A.T@(we*v)
     opt=minimize(fun,np.zeros(3*num),jac=jac,method='L-BFGS-B',bounds=[(-1.2,1.2)]*(3*num),options=dict(maxiter=100,ftol=1e-8,gtol=1e-5))
     Dlt=opt.x.reshape(3,-1).T/1000.;result=[]
     for i,x in enumerate(md):
      d=np.zeros_like(Q[i]);m=maps[i]>=0;d[m]=Dlt[maps[i][m]]
      result.append(d)
     emit('joint contact unknowns',num,'directional rows',len(goal));return result

    def fmt(c):
        return {f"{md[i]['slot']}:{md[i]['name']} over {md[j]['slot']}:{md[j]['name']}":n for (i,j),n in c.items()}
    base,W=witnesses(Q);cur=base;history=[]
    if not W:return {},{"status":"no_visible_source_witness","before":sum(base.values()),"after":sum(base.values())}
    for epoch in range(iterations):
        if not W:break
        D=solve_joint(Q,W);proposal=[q.copy()for q in Q]
        for i,d in enumerate(D):
            if not np.any(d):continue
            old=body_hits(i,Q[i])
            for alpha in (1.,.5,.25):
                cand=(Q[i]+alpha*d).astype("f4")
                if np.max(np.linalg.norm(cand-initial[i],axis=1))>.003:continue
                now=body_hits(i,cand)
                if now-baseline[i] or len(now)>len(old):continue
                proposal[i]=cand;break
        candidate={(x["slot"],x["name"]):v for x,v,b in zip(md,proposal,initial)if not np.array_equal(v,b)}
        if sanitize is not None:
            # Local rollback is an exact safety filter, not a relaxed
            # criterion. Recompute visual witnesses after every rollback;
            # the original strict acceptance callback remains mandatory.
            candidate=sanitize(candidate)
            proposal=[candidate.get((x["slot"],x["name"]),b)for x,b in zip(md,initial)]
        if not candidate:break
        after,newW=witnesses(proposal)
        emit("joint native visible layer witnesses",sum(cur.values()),"->",sum(after.values()))
        if sum(after.values())>=sum(cur.values()):break
        if accept is None or not accept(candidate):break
        Q=proposal;cur=after;W=newW;history.append(dict(epoch=epoch+1,before=sum(base.values()),after=sum(cur.values())))
    changed={(x["slot"],x["name"]):v for x,v,b in zip(md,Q,initial)if not np.array_equal(v,b)}
    return changed,dict(status="accepted" if changed else "strict_guard_rejected",before=sum(base.values()),after=sum(cur.values()),history=history,before_pairs=fmt(base),after_pairs=fmt(cur))
