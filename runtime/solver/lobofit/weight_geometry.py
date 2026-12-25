"""Local native weight and position active set from verified skin contacts."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface,crossings
from .prepared_pose import crossed_faces,changed_hits
from .packed_vector import packed_vector as _packed
from .motion_skin import posed,sample
from .motion_clearance import _chart_graph,_connectivity
from .local_check import check as _check
BARY=np.array([(i/4,j/4,(4-i-j)/4)for i in range(5)for j in range(5-i)],float)
def optimize_weights(source,P,W,src,dst,poses,source_hits,locked,capacity,uv=None):
 F=source['F'];sv,sf,sw=src;tv,tf,tw=dst
 sw0,sg=sample(source['V'],src);tw0,tg=sample(P,dst)
 align=np.abs(sw0-source['W']).sum(1);overlap=np.minimum(sw0,tw0).sum(1)
 eligible=(sg<.008)&(tg<.012)&(align<.08)&(overlap>.55)
 if uv is not None:
  _,_,gain,uvs,uvt=uv.predict(source['V'])
  tw0=np.where((gain>.3)[:,None],uvt,tw0)
 first,chart=_chart_graph(source['V'],P,W);eligible[np.isin(chart,chart[locked])]=False
 eligible[np.isin(chart,np.unique(chart[~eligible]))]=False
 graph=_connectivity(F,chart,P,first)
 old_tri=[posed(P,W,*p[1:])[F]for p,_ in poses]
 old=[crossed_faces(t,b)for t,(_,b) in zip(old_tri,poses)]
 orig=[len(np.setdiff1d(h,s))for h,s in zip(old,source_hits)]
 if not sum(orig):return P,W,None
 seeds=[]
 for (pr,body),h,s,tri in zip(poses,old,source_hits,old_tri):
  hit=np.setdiff1d(h,s)
  if not len(hit):continue
  pairs=crossings(tri[hit],body)
  if not len(pairs):continue
  vi=F[hit[pairs[:,0]]];ti=tf[pairs[:,1]]
  cm=W[vi][:,:,pr[2]].sum(2).mean(1);bm=tw[ti][:,:,pr[2]].sum(2).mean(1)
  ok=np.abs(cm-bm)<.4;seeds.extend(chart[vi[ok]].ravel())
 if not seeds:return P,W,None
 seed=np.unique(seeds);dist=dijkstra(graph,directed=False,indices=seed,min_only=True,limit=.010)
 local=np.flatnonzero((dist<.010)&eligible[first])
 if not len(local) or len(local)>256:return P,W,None
 var_to_group=[];var_bone=[];var_pivot=[];low=[];high=[];variable={}
 for g in local:
  i=first[g];w=W[i]
  fixed=(w>1e-8)&(sw0[i]<1e-8)&(tw0[i]<1e-8)
  support=np.flatnonzero(~fixed & ((w>1e-6)|(tw0[i]>.004)))
  if not len(support):continue
  existing=np.flatnonzero((w>1e-8)&~fixed)
  extra=np.setdiff1d(support,existing);extra=extra[np.argsort(-tw0[i,extra],kind='stable')[:max(0,capacity-np.count_nonzero(w>1e-8))]]
  support=np.r_[existing,extra];pivot=int(support[np.argmax(w[support])])
  ids=[]
  for b in support:
   if b==pivot:continue
   k=len(var_to_group);ids.append(k);var_to_group.append(g);var_bone.append(b);var_pivot.append(pivot)
   low.append(max(-30,-w[b]*255));high.append(min(30,(1-w[b])*255))
  if ids:variable[g]=np.asarray(ids,int)
 weight_dim=len(var_to_group);dim=weight_dim
 if not dim:return P,W,None
 bones=np.array(var_bone);pivots=np.array(var_pivot);groups=np.array(var_to_group);low=np.array(low);high=np.array(high)
 preference=(tw0[first[groups],bones]-sw0[first[groups],bones])*255
 preference=np.clip(preference,low,high)
 geo_local=np.asarray(list(variable),int);geo_var={g:weight_dim+3*i for i,g in enumerate(geo_local)}
 dim=weight_dim+3*len(geo_local);low=np.r_[low,np.full(3*len(geo_local),-2.)];high=np.r_[high,np.full(3*len(geo_local),2.)]
 preference=np.r_[preference,np.zeros(3*len(geo_local))]
 reg=np.r_[np.full(weight_dim,.004),np.full(3*len(geo_local),.5)]
 fidx=np.flatnonzero(np.isin(chart[F],list(variable)).any(1));verts=F[fidx]
 def reconstruct(x):
  delta=np.zeros((len(first),W.shape[1]))
  np.add.at(delta,(groups,bones),x[:weight_dim]/255);np.add.at(delta,(groups,pivots),-x[:weight_dim]/255)
  Q=W+delta[chart];out=_packed(Q,capacity,W)
  fixed=(W>1e-8)&(sw0<1e-8)&(tw0<1e-8);bad=np.any(fixed&(out!=W),axis=1);out[bad]=W[bad]
  shift=np.zeros((len(first),3));v=x[weight_dim:].reshape(-1,3)/1000;shift[geo_local]=v
  return P+shift[chart],out
 bestP=P.copy();best=W.copy();best_count=sum(orig);best_counts=orig;x=np.zeros(dim);best_explore_score=float(sum(orig));exploratory=None
 for iteration in range(8):
  Qpos,Q=reconstruct(x);ri=[];ci=[];av=[];rhs=[];importance=[];nrows=0
  for k in range(-1,len(poses)):
   if k<0:
    body=tv[tf];V=Qpos;v0=P;new=np.empty(0,int);target=np.zeros(len(fidx),bool);novel_target=np.zeros(len(fidx),bool);authored=np.zeros(len(fidx),bool)
    mass=np.zeros(len(P));R=np.eye(3);motion=np.zeros_like(P);influences=np.zeros(weight_dim)
   else:
    pr,body=poses[k];source_h=source_hits[k];old_h=old[k];old_t=old_tri[k]
    V=posed(Qpos,Q,*pr[1:]);v0=posed(P,W,*pr[1:]);new=changed_hits(old_t,V[F],body,old_h)
    target=np.isin(fidx,np.setdiff1d(new,source_h));novel_target=np.isin(fidx,np.setdiff1d(np.setdiff1d(new,source_h),np.setdiff1d(old_h,source_h)));authored=np.isin(fidx,source_h)
    mass=Q[:,pr[2]].sum(1);R=pr[3]
    motion=(Qpos-pr[1])@R.T+pr[1]-Qpos+(0 if pr[4] is None else pr[4])
    inbone=np.zeros(W.shape[1],bool);inbone[pr[2]]=True
    influences=inbone[bones].astype(float)-inbone[pivots].astype(float)
   pts=np.einsum('sv,fvc->fsc',BARY,V[verts]);pts0=np.einsum('sv,fvc->fsc',BARY,v0[verts])
   _,n,sd,dist,_=closest_surface(pts.reshape(-1,3),body);sd=sd.reshape(-1,len(BARY));dist=dist.reshape(-1,len(BARY));n=n.reshape(-1,len(BARY),3)
   sd0=closest_surface(pts0.reshape(-1,3),body)[2].reshape(-1,len(BARY))
   for i in range(len(fidx)):
    for j,bary in enumerate(BARY):
     if dist[i,j]>.006:continue
     t=target[i]and sd[i,j]<.0003 and sd[i,j]>-.004
     goal=.00025 if t else (min(sd0[i,j],0.)-.0004 if authored[i] else min(sd0[i,j],0.)-.00004)
     if sd[i,j]>goal+.001:continue
     off=0.;nn=n[i,j];used=False
     for v,coeff in zip(verts[i],bary):
      ids=variable.get(chart[v])
      if ids is None:continue
      der=coeff*np.dot(nn,motion[v])*1000/255*influences[ids]
      if np.any(np.abs(der)>1e-12):
       ri.extend([nrows]*len(ids));ci.extend(ids);av.extend(der);off+=np.dot(der,x[ids]);used=True
      gi=geo_var[chart[v]];inds=np.arange(gi,gi+3);g=coeff*((1-mass[v])*nn+mass[v]*(nn@R))
      ri.extend([nrows]*3);ci.extend(inds);av.extend(g);off+=np.dot(g,x[inds]);used=True
     if not used:continue
     rhs.append((goal-sd[i,j])*1000+off);importance.append((800. if novel_target[i] else 100.) if t else (100. if authored[i] else 400.));nrows+=1
  if not nrows:break
  A=csr_matrix((av,(ri,ci)),shape=(nrows,dim));b=np.array(rhs);iv=np.array(importance)
  constraints=[];bounds_pivot=[]
  for g,ids in variable.items():
   constraints.append((g,ids));bounds_pivot.append(W[first[g],pivots[ids[0]]]*255)
  def obj(q):
   residual=np.minimum(A@q-b,0.);z=q-preference
   loss=.5*np.dot(reg,z*z)+.5*np.dot(iv,residual**2);grad=reg*z+A.T@(iv*residual)
   for (_,ids),limit in zip(constraints,bounds_pivot):
    viol=max(q[ids].sum()-limit,0.)
    loss+=500*viol*viol;grad[ids]+=1000*viol
   return loss,grad
  res=minimize(obj,x,jac=True,method='L-BFGS-B',bounds=list(zip(low,high)),options={'maxiter':150,'ftol':1e-10})
  xnew=res.x;explore=None;explore_score=best_explore_score
  for frac in (1.,.875,.75,.625,.5,.25):
   q=x+frac*(xnew-x);trialP,trial=reconstruct(q)
   if np.max(np.linalg.norm(trialP-P,axis=1))>.002 or not _check(P,trialP,F,tv[tf]):continue
   if np.array_equal(trial,W) and np.array_equal(trialP,P):continue
   counts=[];tot=[];novel=[]
   for (pr,body),source_h,old_h,t0 in zip(poses,source_hits,old,old_tri):
    h=changed_hits(t0,posed(trialP,trial,*pr[1:])[F],body,old_h)
    rel=np.setdiff1d(h,source_h);prior=np.setdiff1d(old_h,source_h)
    counts.append(len(rel));tot.append(len(h));novel.append(len(np.setdiff1d(rel,prior)))
   score=sum(counts)+4*sum(novel)+5*sum(max(0,a-b)for a,b in zip(counts,orig))
   if score<explore_score:explore_score=score;explore=q.copy()
   if all(a<=b for a,b in zip(counts,orig)) and not any(novel) and sum(counts)<best_count:
    bestP=trialP;best=trial;best_count=sum(counts);best_counts=counts
  if explore is None:break
  exploratory=reconstruct(explore)
  if np.max(np.abs(explore-x))<.05:break
  x=explore;best_explore_score=explore_score
 if exploratory is not None:return exploratory[0],exploratory[1],{"exploratory":True}
 if best_count>=sum(orig):return P,W,None
 return bestP,best,{'max_displacement_mm':float(np.max(np.linalg.norm(bestP-P,axis=1))*1000),'source_relative_before':sum(orig),'source_relative_after':best_count,'per_probe_before':orig,'per_probe_after':best_counts,'changed_weights':int(np.count_nonzero(np.any(best!=W,axis=1)))}
