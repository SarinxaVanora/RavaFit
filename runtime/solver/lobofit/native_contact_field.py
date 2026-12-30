"""Shared source-space native skin correction, independent of outfit/race labels.

Operates on actual retained source/target triangle surfaces, not geometry
proxies. Returns a candidate; native export, layer, movement and shape gates
remain the caller's responsibility. A certified locked terminal domain can
preserve an approved physical shell while adjacent cloth moves coherently.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from surface_distance import closest_surface, crossings

def propose_native_skin_field(domains, source_skin, target_skin, *, locked=(), lock_surface=None, spacing=None, iterations=5, preserve_source_interior=False, progress=None):
    """Domains key (native model, mesh) -> original V, selected Q, F arrays.
    Actual retained source/target skin keyed by model. All arrays unchanged.
    """
    if not domains:return {}, {'initial':0,'selected':0,'history':[],'moved':[]}
    rows=[dict(slot=k[0], name=k[1], V=np.asarray(d['V'],dtype=np.float32), Q=np.asarray(d['Q'],dtype=np.float32), F=np.asarray(d['F'],dtype=np.int64)) for k,d in domains.items()]
    skinS=source_skin;skinT=target_skin;terminal_keys=set(locked);shell=lock_surface
    if set(skinS)!=set(skinT):raise ValueError('Actual retained source and target body regions do not match')
    def emit(*a):
        if progress is not None:progress(' '.join(map(str,a)))
    allV=np.vstack([x['V']for x in rows]);allQ=np.vstack([x['Q']for x in rows])
    scale=float(max(np.ptp(allQ[:,1]),1e-6)/max(np.ptp(allV[:,1]),1e-6))
    H=float(spacing) if spacing is not None else float(np.clip(np.ptp(allV[:,1])*.019,.008,.035))
    origin=allV.min(0)-3*H
    shape=(np.ceil((allV.max(0)-origin)/H).astype(int)+4)
    stride=np.array([shape[1]*shape[2],shape[2],1])
    offset=np.array([(i,j,k)for i in range(4) for j in range(4) for k in range(4)])
    def stencil(v):
     x=(v-origin)/H;base=np.floor(x).astype(int)-1;u=x-np.floor(x)
     w=np.stack(((1-u)**3,(3*u**3-6*u**2+4),(-3*u**3+3*u**2+3*u+1),u**3),axis=2)/6
     keys=((base[:,None,:]+offset[None,:,:])*stride).sum(2)
     W=(w[:,0,offset[:,0]]*w[:,1,offset[:,1]]*w[:,2,offset[:,2]])
     return keys,W
    def bad(x,q):
     if x['slot'] not in skinT:return set()
     ids=set(np.unique(crossings(q[x['F']],skinT[x['slot']])[:,0]).tolist())
     return ids-x['source_cross']
    # Seed only actual source-exterior native contact witnesses. Shared source-space
    # field is defined on these stencils; unrelated geometry has no active controls.
    seed=[];base_hits=0;base_inward=0;base_exposed=0
    for x in rows:
     s=x['slot'];v=x['V'];q=x['Q'];f=x['F']
     if s not in skinS:continue
     S,T=skinS[s],skinT[s];ss=closest_surface(v,S);ts=closest_surface(q,T)
     x['source_cross']=set(np.unique(crossings(v[f],S)[:,0]).tolist());x['base_bad']=bad(x,q)
     # Source actual retained skin, not catalogue approximation. Only near
     # exterior correspondence establishes pressure. The region is data-derived.
     valid=(ss[2]>=-.00005)&(ss[3]<.014)
     goal=np.clip(ss[2]*.75,.00018,.0015)
     x['valid']=valid;x['goal']=goal
     # A source-authored completely hidden closure must remain inside actual
     # native anatomy. This is not permission to conceal an exposed garment.
     inside_face=np.all((ss[2][f]<-.00005)&(ss[3][f]<.014),axis=1)
     if x['source_cross']:inside_face[list(x['source_cross'])]=False
     interior=np.zeros(len(v),dtype=bool)
     if preserve_source_interior and inside_face.any():
      interior[np.unique(f[inside_face])]=True
      interior[np.unique(f[~inside_face])]=False
     x['interior']=interior;x['inside_face']=inside_face if preserve_source_interior else np.zeros(len(f),bool)
     base_exposed+=int(np.count_nonzero(interior&(ts[2]>.00008)&(ts[3]<.035)))
     base_hits+=len(x['base_bad']);base_inward+=int(np.count_nonzero(valid&(ts[2]<-.00008)&(ts[3]<.035)))
     fail=np.flatnonzero(valid&(ts[2]<goal)&(ts[3]<.035))
     near=np.unique(f[list(x['base_bad'])]) if x['base_bad'] else np.empty(0,int)
     # Seed only the real crossing region and any corresponding inward vertices.
     ids=np.union1d(fail,near)
     ids=ids[valid[ids]|x['interior'][ids]]
     if preserve_source_interior:ids=np.union1d(ids,np.flatnonzero(interior&(ts[2]>-.0002)&(ts[3]<.035)))
     if preserve_source_interior and len(near):ids=np.union1d(ids,near[x['interior'][near]])
     if len(ids) and (s,x['name']) not in terminal_keys:seed.append(v[ids])
     if x['base_bad']:emit('base',s,x['name'],len(x['base_bad']),'seeds',len(ids))
    if not seed:
     return { (x['slot'],x['name']):x['Q'].copy() for x in rows }, {'initial':base_hits,'selected':base_hits,'initial_inward':base_inward,'selected_inward':base_inward,'initial_hidden_exposed':base_exposed,'selected_hidden_exposed':base_exposed,'terminal_preserved':True,'history':[],'moved':[]}
    active=np.unique(stencil(np.vstack(seed))[0]);N=len(active);emit('field nodes',N,'source grid',H,'target ratio',scale,'locked domains',len(terminal_keys))
    coord=np.column_stack(np.unravel_index(active,tuple(shape)))
    def matrix(v,fade):
     k,w=stencil(v);idx=np.searchsorted(active,k);valid=(idx<N)&(active[np.minimum(idx,N-1)]==k)
     vals=w*fade[:,None];rr=np.broadcast_to(np.arange(len(v))[:,None],k.shape)
     return sparse.csr_matrix((vals[valid],(rr[valid],idx[valid])),shape=(len(v),N))
    # Shared source-space field; any actual shell point of the approved terminal
    # geometry has zero influence. Nearby source layers fade at true fabric contact.
    for x in rows:
     v=x['V'];key=(x['slot'],x['name'])
     if key in terminal_keys:fade=np.zeros(len(v))
     elif shell is not None and len(shell) and np.any(v[:,1]<shell[:,:,1].max()+.025):
      dist=closest_surface(v,shell)[3]
      fade=np.clip((dist-.0006)/.008,0,1);fade=fade*fade*(3-2*fade)
     else:fade=np.ones(len(v))
     x['B']=matrix(v,fade);x['fade']=fade
    # Regularize displacement gradient and second differences to preserve creases
    # and prevent individual vertices from being pushed independently.
    E=[];E2=[]
    for aa in range(3):
     adj=active+stride[aa];ix=np.searchsorted(active,adj);ok=(ix<N)&(active[np.minimum(ix,N-1)]==adj)&(coord[:,aa]+1<shape[aa])
     ii=np.flatnonzero(ok);jj=ix[ok]
     E.extend(zip(ii,jj))
     adj2=active+2*stride[aa];ix2=np.searchsorted(active,adj2);ok2=ok&(ix2<N)&(active[np.minimum(ix2,N-1)]==adj2)&(coord[:,aa]+2<shape[aa])
     E2.extend(zip(np.flatnonzero(ok2),ix[ok2],ix2[ok2]))
    E=np.asarray(E,int);E2=np.asarray(E2,int)
    D=sparse.coo_matrix((np.tile([1.,-1.],len(E)),(np.repeat(np.arange(len(E)),2),E.ravel())),shape=(len(E),N)).tocsr()
    D2=sparse.coo_matrix((np.tile([1.,-2.,1.],len(E2)),(np.repeat(np.arange(len(E2)),3),E2.ravel())),shape=(len(E2),N)).tocsr()
    R=(D.T@D)*.6+(D2.T@D2)*3+sparse.eye(N)*.15
    bary=np.array([[1/3,1/3,1/3],[.5,.5,0],[.5,0,.5],[0,.5,.5],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    def positions(C):return [(x['Q']+x['B']@C/1000).astype('f4')for x in rows]
    def constraints(C):
     J=[];norm=[];distance=[];goal=[];ww=[];score=0.;num=0
     Q=positions(C)
     for x,q in zip(rows,Q):
      s=x['slot'];f=x['F'];v=x['V'];B=x['B']
      if s not in skinT:continue
      S,T=skinS[s],skinT[s]
      # Full source-certified, active vertex sample authority.
      ids=np.flatnonzero(x['valid']&(B.getnnz(axis=1)>0))
      if len(ids):
       _,n,d,_,_=closest_surface(q[ids],T);m=x['goal'][ids];deficit=np.maximum(m-d,0)
       k=d<m+.0015;score+=float((deficit**2).sum());num+=int((d<0).sum());J.append(B[ids[k]]);norm.append(n[k]);distance.append(d[k]*1000);goal.append(m[k]*1000);ww.append(np.full(k.sum(),1.))
      # Exact barycentric samples of the current piecewise-linear garment, not
      # field evaluated at centroid. Include old and current crossing witnesses.
      faces=np.array(sorted(x['base_bad']|bad(x,q)),int)
      if preserve_source_interior:
       ids=np.flatnonzero(x['interior']&(B.getnnz(axis=1)>0))
       if len(ids):
        _,n,d,_,_=closest_surface(q[ids],T);m=np.full(len(ids),.0002);k=(-d)<m+.001
        gap=np.maximum(m[k]+d[k],0);score+=float((gap**2).sum());num+=int((d[k]>0).sum())
        J.append(B[ids[k]]);norm.append(-n[k]);distance.append(-d[k]*1000);goal.append(m[k]*1000);ww.append(np.full(k.sum(),1.))
      if not len(faces):continue
      ii=f[faces];PP=np.einsum('bi,fij->fbj',bary,v[ii]).reshape(-1,3)
      X=np.einsum('bi,fij->fbj',bary,q[ii]).reshape(-1,3)
      ss=closest_surface(PP,S);ts=closest_surface(X,T)
      m=np.clip(ss[2]*.75,.00018,.0015);k=(ss[2]>=-.00005)&(ss[3]<.014)&(ts[2]<m+.0015)
      inside_k=np.repeat(x['inside_face'][faces],len(bary))&(ss[2]<-.00005)&(ss[3]<.014)&(ts[2]>-.0012)
      if not k.any() and not inside_k.any():continue
      # Efficient sparse interpolation at each barycentric witness.
      npc=len(ii)*len(bary)
      br=sparse.coo_matrix((np.tile(bary.ravel(),len(ii)),(np.repeat(np.arange(npc),3),np.repeat(ii,len(bary),axis=0).ravel())),shape=(npc,len(v))).tocsr()
      M=br@B; k&=(M.getnnz(axis=1)>0);inside_k&=(M.getnnz(axis=1)>0)
      if k.any():
       deficit=np.maximum(m[k]-ts[2][k],0);score+=float(2*(deficit**2).sum());num+=int((ts[2][k]<0).sum())
       J.append(M[k]);norm.append(ts[1][k]);distance.append(ts[2][k]*1000);goal.append(m[k]*1000);ww.append(np.full(k.sum(),2.))
      if inside_k.any():
       d=ts[2][inside_k];goal_inside=np.full(len(d),.0002);gap=np.maximum(goal_inside+d,0);score+=float(2*(gap**2).sum());num+=int((d>0).sum())
       J.append(M[inside_k]);norm.append(-ts[1][inside_k]);distance.append(-d*1000);goal.append(goal_inside*1000);ww.append(np.full(len(d),2.))
     if not J:return sparse.csr_matrix((0,N)),np.empty((0,3)),np.empty(0),np.empty(0),np.empty(0),score,num
     return sparse.vstack(J).tocsr(),np.vstack(norm),np.concatenate(distance),np.concatenate(goal),np.concatenate(ww),score,num
    def summary(C,tag):
     Q=positions(C);detail={};total=0;inside=0;exposed=0
     for x,q in zip(rows,Q):
      if x['slot'] not in skinT:continue
      b=bad(x,q);total+=len(b);detail[x['slot']+':'+x['name']]=len(b)
      ts=closest_surface(q,skinT[x['slot']]);inside+=int(np.count_nonzero(x['valid']&(ts[2]<-.00008)&(ts[3]<.035)));exposed+=int(np.count_nonzero(x['interior']&(ts[2]>.00008)&(ts[3]<.035)))
     emit(tag,'new exact crossing faces',total,detail)
     return total,inside,exposed,detail,Q
    C=np.zeros((N,3));initial,initial_inside,initial_exposed,orig,_=summary(C,'initial');best=C.copy();bestn=(initial,initial_inside,initial_exposed);history=[]
    cap=max(5.,H*scale*1000*.75)
    for epoch in range(iterations):
     J,n,d,m,w,score,num=constraints(C)
     if not len(w):break
     local=d-m-(J@C*n).sum(1)
     emit('epoch',epoch,'rows',len(w),'signed deficit',score,'inward samples',num,'coeff cap mm',cap)
     def fun(z):
      A=z.reshape(N,3);v=np.maximum(-(local+(J@A*n).sum(1)),0)
      return .5*float(np.sum(A*(R@A)))+12*float(np.dot(w*v,v))
     def jac(z):
      A=z.reshape(N,3);v=np.maximum(-(local+(J@A*n).sum(1)),0)
      return (R@A-24*J.T@((w*v)[:,None]*n)).ravel()
     opt=minimize(fun,C.ravel(),jac=jac,method='L-BFGS-B',bounds=[(-cap,cap)]*(3*N),options={'maxiter':75,'ftol':1e-8,'gtol':1e-4})
     cand=opt.x.reshape(N,3)
     # Evaluate actual transverse intersections at each epoch; raw can increase
     # transiently, but no trial is promoted merely on signed objective.
     chosen=None
     for alpha in (1.,.5,.25):
      trial=C+alpha*(cand-C)
      _,_,_,_,_,sc,nn=constraints(trial)
      if sc<score-1e-10:chosen=trial;break
     if chosen is None:break
     C=chosen;total,inside,exposed,detail,Q=summary(C,f'epoch {epoch+1}')
     history.append(dict(epoch=epoch+1,total=total,detail=detail,depth=sc,inside=nn))
     if (total,inside,exposed)<bestn:best=C.copy();bestn=(total,inside,exposed)
     if total==0 and inside==0 and exposed==0:break
    total,inside,exposed,detail,Q=summary(best,'selected')
    # No terminal shell shape changes by construction.
    assert all(np.array_equal(q,x['Q'])for x,q in zip(rows,Q)if (x['slot'],x['name']) in terminal_keys)
    moved=[dict(mesh=[x['slot'],x['name']],max_mm=float(np.linalg.norm(q-x['Q'],axis=1).max()*1000),vertices=int(np.count_nonzero(np.any(q!=x['Q'],axis=1))))for x,q in zip(rows,Q)if not np.array_equal(q,x['Q'])]
    report=dict(initial=int(initial),selected=int(total),initial_inward=int(initial_inside),selected_inward=int(inside),initial_hidden_exposed=int(initial_exposed),selected_hidden_exposed=int(exposed),source_grid_m=H,cap_mm=float(cap),history=history,initial_detail=orig,selected_detail=detail,moved=moved,terminal_preserved=True)
    return {(x['slot'],x['name']):q for x,q in zip(rows,Q)},report
