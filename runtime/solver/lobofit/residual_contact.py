"""Source-shape constrained repair of sparse residual target skin contacts.

Do not replace the fit or relax any clearance gate. A tiny connected vertex
patch may recover badly stretched edges left by the shared assembly field.
Only accept an exact zero-contact, unchanged-seam, non-regressive candidate.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface, crossed_faces
from .local_check import check
from .batch_seams import _no_new_layer_contacts
from .seams import cross_domain_edges


def _repair_one(data,p,body,source_body,locked,motion=None):
    v=np.asarray(data["V"],dtype=np.float32)
    p=np.asarray(p,dtype=np.float32)
    f=np.asarray(data["F"],dtype=np.int64)
    used=np.unique(f)
    hit=crossed_faces(p[f],body)
    signed=closest_surface(p[used],body)[2]
    inward=used[signed < -1e-5]
    if not len(hit) and not len(inward):return None
    # Broad failures require the full reference solve, not a post-process.
    if len(hit)>min(16,max(1,len(f)//100)) or len(inward)>16:return None
    contact=np.unique(np.r_[f[hit].ravel(),inward])
    if np.any(closest_surface(v[contact],source_body)[3]>.025):return None
    # Keep exact source/fitted UV splits welded, without joining separate shells.
    _,first,inv=np.unique(np.c_[v,p],axis=0,return_index=True,return_inverse=True)
    inv=inv.ravel();base=p[first].astype(float)*1000;rest=v[first].astype(float)*1000;F=inv[f]
    ids=np.unique(np.r_[F[hit].ravel(),inv[inward]])
    locked=np.unique(inv[np.asarray(list(locked),dtype=int)])
    if np.intersect1d(ids,locked).size:return None
    edges=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    ev=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    prev=np.linalg.norm(base[edges[:,0]]-base[edges[:,1]],axis=1)
    olderr=np.abs(prev-ev)
    graph=coo_matrix((np.r_[ev,ev],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(base),len(base))).tocsr()
    # Include progressively larger source-connected neighborhoods only when
    # the smaller repair cannot satisfy exact contact and shape checks.
    for radius in (8,15,25,40):
        dist=dijkstra(graph,directed=False,indices=ids,min_only=True,limit=radius)
        free=np.setdiff1d(np.flatnonzero(dist<radius),locked)
        if not len(free) or len(free)>min(256,max(8,len(base)//8)):continue
        affected=np.flatnonzero(np.isin(F,free).any(1));ei=np.flatnonzero(np.isin(edges,free).any(1));E=edges[ei]
        l0=ev[ei];lb=prev[ei];goal=np.clip(lb,.70*l0,1.5*l0)
        # This is specifically a source-shape recovery, not a large generic
        # clearance push. At least one local edge was stretched substantially.
        maxerr=float(olderr[ei].max(initial=0))
        if maxerr<3.:continue
        fids=F[affected]
        bary=np.array([[i/4,j/4,(4-i-j)/4] for i in range(5) for j in range(5-i)])
        fs=np.repeat(fids,len(bary),axis=0);bc=np.tile(bary,(len(fids),1))
        A,B,C=base[fids].transpose(1,0,2);n0=np.cross(B-A,C-A);area=np.linalg.norm(n0,axis=1)
        norm0=n0/np.maximum(area[:,None],1e-8);area=np.maximum(area,1e-5)
        cur=base.copy(); constraints=[]
        def objective(y,penalty):
            X=base.copy();X[free]=y.reshape(-1,3);grad=np.zeros_like(X)
            delta=X[free]-base[free];loss=.01*(delta**2).sum();grad[free]+=.02*delta
            ed=X[E[:,0]]-X[E[:,1]];length=np.linalg.norm(ed,axis=1);err=length-goal
            loss+=.7*(err**2).sum();ge=1.4*err[:,None]*ed/np.maximum(length[:,None],1e-8)
            np.add.at(grad,E[:,0],ge);np.add.at(grad,E[:,1],-ge)
            a,b,c=X[fids].transpose(1,0,2);u=b-a;v_=c-a
            dot=np.einsum('ni,ni->n',np.cross(u,v_),norm0);w=np.minimum(dot/area-.10,0)
            loss+=20*(w*w).sum();scale=40*w/area
            gb=scale[:,None]*np.cross(v_,norm0);gc=scale[:,None]*np.cross(norm0,u)
            for j,gg in enumerate((-gb-gc,gb,gc)):np.add.at(grad,fids[:,j],gg)
            pts=np.einsum('ni,nij->nj',bc,X[fs])
            _,normal,signed,_,_=closest_surface(pts/1000,body)
            q=np.minimum(signed*1000-.25,0);loss+=penalty*(q*q).sum()
            for k in range(3):np.add.at(grad,fs[:,k],2*penalty*q[:,None]*normal*bc[:,k,None])
            for cf,cb,mat,shift,tri in constraints:
                vertex=np.einsum('nkij,nkj->nki',mat,X[cf])+shift
                samples=np.einsum('nk,nki->ni',cb,vertex)
                _,nn,ss,_,_=closest_surface(samples/1000,tri)
                qq=np.minimum(ss*1000-.25,0);loss+=penalty*(qq*qq).sum()
                for k in range(3):
                    gg=np.einsum('ni,nij->nj',nn,mat[:,k])
                    np.add.at(grad,cf[:,k],2*penalty*qq[:,None]*gg*cb[:,k,None])
            return float(loss),grad[free].ravel()
        for penalty in (1,10,100,100,100):
            opt=minimize(objective,cur[free].ravel(),args=(penalty,),jac=True,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-7,'maxls':25})
            if not np.isfinite(opt.x).all():break
            cur[free]=opt.x.reshape(-1,3)
            x=(cur[inv]/1000).astype(np.float32)
            maxmove=float(np.linalg.norm(x-p,axis=1).max()*1000)
            if maxmove>min(35.,2*maxerr+1):continue
            if len(crossed_faces(x[f],body)) or np.any(closest_surface(x[used],body)[2]<-1e-5):continue
            # Whole-mesh strain must not regress materially and the worst
            # stretched edge of this patch must actually recover.
            err=np.abs(np.linalg.norm(cur[edges[:,0]]-cur[edges[:,1]],axis=1)-ev)
            if err.mean()>olderr.mean()+.005 or np.percentile(err,95)>np.percentile(olderr,95)+.15 or err[ei].max()>=maxerr*.95:continue
            if np.max(np.linalg.norm(x-v,axis=1))>np.max(np.linalg.norm(p-v,axis=1))+.0005:continue
            if not check(p,x,f,body):continue
            if motion is not None:
                failures=motion(data,p,x)
                if failures:
                    # Only constrain demonstrated new motion contacts. No
                    # arbitrary global padding or source-posed penetrations.
                    constraints=[]
                    for faces,matrix,shift,tri in failures:
                        cf=np.repeat(F[faces],len(bary),axis=0)
                        cb=np.tile(bary,(len(faces),1))
                        constraints.append((cf,cb,np.repeat(matrix[faces],len(bary),axis=0),
                                            np.repeat(shift[faces],len(bary),axis=0),tri))
                    continue
            return x,{"crossing_faces_removed":len(hit),"inward_vertices_removed":len(inward),
                      "changed_vertices":int(np.count_nonzero(np.linalg.norm(x-p,axis=1)>1e-7)),
                      "maximum_adjustment_mm":maxmove,"source_edge_error_max_before_mm":maxerr,
                      "source_edge_error_max_after_mm":float(err[ei].max()),"source_patch_radius_mm":radius}
    return None


def repair(original,positions,body,source_body,external=(),motion=None):
    # Preserve source-authored joins, including independently fitted models.
    data={n:original.data(n) for n in positions}
    domains={(0,n):d for n,d in data.items()}
    for i,g in enumerate(external,1):
        for n in g.mesh_names():domains[i,n]=g.data(n)
    pairs=cross_domain_edges(domains)
    locked={n:set() for n in data}
    for (a,n),i,(b,m),j in pairs:
        if a==0 and n in locked:locked[n].add(i)
        if b==0 and m in locked:locked[m].add(j)
    changed={};report={}
    for n,p in positions.items():
        trial=_repair_one(data[n],p,body,source_body,locked[n],motion)
        if trial is not None:changed[n],report[n]=trial
    if changed and not _no_new_layer_contacts(data,positions,changed):return positions,{}
    return {**positions,**changed},report


def motion_evidence(original,source_meshes,target_glbs):
    """Exact no-new-contact witnesses for the proposed local deformation.

    Use authentic native source/target skinning, with diagnostic wrist and
    thumb articulation in addition to the established whole-body probes.
    """
    from .motion_skin import surface,_remap,pose_probes,posed
    from scipy.spatial.transform import Rotation
    names=original.data(original.mesh_names()[0])["joint_names"]
    source=surface(original,source_meshes,names)
    if source is None:return None
    parts=[];off=0
    for g in target_glbs:
        part=surface(g,g.mesh_names(),names)
        if part is None:continue
        v,f,w=part;parts.append((v,f+off,w));off+=len(v)
    if not parts:return None
    sv,sf,sw=source;tv,tf,tw=[np.vstack([part[i] for part in parts]) for i in range(3)]
    probes=pose_probes(original,names)
    skin=original.js["skins"][0];nodes=original.js["nodes"]
    jn=[nodes[i]["name"] for i in skin["joints"]]
    mats=np.linalg.inv(original.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1,4,4).transpose(0,2,1))
    piv={n:m[:3,3] for n,m in zip(jn,mats)};by={o["name"]:i for i,o in enumerate(nodes) if "name" in o}
    def descendants(i):
        out={i}
        for j in nodes[i].get("children",[]):out.update(descendants(j))
        return out
    for side in ("l","r"):
        for bone in ("j_te_"+side,"j_oya_a_"+side):
            if bone not in piv:continue
            child=descendants(by[bone]);cols=[i for i,k in enumerate(names) if by.get(k) in child]
            for axis in range(3):
                for angle in (-30,30,-60,60):
                    r=np.zeros(3);r[axis]=np.deg2rad(angle)
                    probes.append((bone,piv[bone],cols,Rotation.from_rotvec(r).as_matrix(),np.zeros(3)))
    cache={}
    def qualify(data,before,after):
        f=data["F"];w=_remap(data,names);ids=np.flatnonzero(np.any(before[f]!=after[f],axis=(1,2)))
        if not len(ids):return []
        result=[]
        for k,(_,pivot,cols,R,offset) in enumerate(probes):
            if not np.any(w[:,cols]) and not np.any(tw[:,cols]):continue
            if k not in cache:
                cache[k]=(posed(sv,sw,pivot,cols,R,offset)[sf],posed(tv,tw,pivot,cols,R,offset)[tf])
                if len(cache)>8:cache.pop(next(iter(cache)))
            sb,tb=cache[k]
            new=crossed_faces(posed(after,w,pivot,cols,R,offset)[f[ids]],tb)
            if not len(new):continue
            source_hits=crossed_faces(posed(data["V"],w,pivot,cols,R,offset)[f[ids]],sb)
            old=crossed_faces(posed(before,w,pivot,cols,R,offset)[f[ids]],tb)
            novel=np.setdiff1d(new,np.union1d(source_hits,old))
            if not len(novel):continue
            mass=w[:,cols].sum(1)
            matrix=np.eye(3)[None]+mass[:,None,None]*(R-np.eye(3))[None]
            shift=1000*mass[:,None]*(pivot-pivot@R.T+offset)[None]
            result.append((ids[novel],matrix[f],shift[f],tb))
        return result
    return qualify
