"""Source-certified rigid multipart assemblies inside one garment fit.

Use actual welded source topology, compact closed components, and physical
surface contact. Never inspect garment names, materials or race labels.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from surface_distance import closest_surface

def source_assemblies(domains,body_height,emit=lambda m:None):
    components=[];offset=0
    for key,d in domains.items():
        V=np.asarray(d['V'],float);F=np.asarray(d['F'],int)
        _,weld=np.unique(np.round(V/1e-6).astype('i8'),axis=0,return_inverse=True)
        e=np.sort(weld[F[:,[0,1,1,2,2,0]]].reshape(-1,2),axis=1)
        _,cnt=np.unique(e,axis=0,return_counts=True)
        graph=sparse.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(int(weld.max())+1,)*2)
        _,label=connected_components(graph,directed=False);label=label[weld]
        for lab in np.unique(label):
            ids=np.flatnonzero(label==lab);v=V[ids]
            if len(ids)<8:continue
            extent=np.ptp(v,axis=0)
            if extent.max()>.09*body_height:continue
            ff=F[label[F[:,0]]==lab]
            if not len(ff):continue
            e0=np.sort(weld[ff[:,[0,1,1,2,2,0]]].reshape(-1,2),axis=1)
            _,counts=np.unique(e0,axis=0,return_counts=True)
            # A nearly closed compact construction; ordinary open fabric
            # and seam boundaries do not become rigid hardware.
            if np.mean(counts==1)>.15:continue
            center=(v.min(0)+v.max(0))/2
            components.append((ids+offset,v,center,float(np.linalg.norm(v-center,axis=1).max())))
        offset+=len(V)
    if len(components)<2:return []
    centers=np.stack([x[2]for x in components]);radius=np.array([x[3]for x in components]);tree=cKDTree(centers)
    tol=max(.0005,.0015*body_height);adj=[];trees={}
    for i,(ids,v,c,r) in enumerate(components):
        for j in tree.query_ball_point(c,r+radius.max()+tol):
            if j<=i or np.linalg.norm(c-centers[j])>r+radius[j]+tol:continue
            if j not in trees:trees[j]=cKDTree(components[j][1])
            if float(trees[j].query(v)[0].min())<=tol:adj.append((i,j))
    if not adj:return []
    a,b=np.asarray(adj,int).T
    _,lab=connected_components(sparse.csr_matrix((np.ones(len(a)),(a,b)),shape=(len(components),)*2),directed=False)
    groups=[]
    for i in np.unique(lab):
        idx=np.flatnonzero(lab==i)
        if len(idx)<2:continue
        v=np.vstack([components[j][1]for j in idx])
        if np.ptp(v,axis=0).max()>.12*body_height:continue
        groups.append(np.sort(np.concatenate([components[j][0]for j in idx])))
    emit(f'Source structural assemblies: {len(groups)} bounded connected multipart constructions, {sum(len(x)for x in groups)} vertices')
    return groups

def unit(v):
    return v/max(np.linalg.norm(v),1e-12)
def frame(normal,up,lateral,use_up=True):
    n=unit(normal);u=up if use_up else lateral;u=unit(u-n*np.dot(u,n))
    return np.stack([unit(np.cross(u,n)),u,n],axis=1)
def build_prior(V,Q,groups,S,T,source_points,target_points,anchors,normals,confidence,emit,feature_p=None,feature_q=None):
    Q=Q.copy();confidence=confidence.copy();labels=np.full(len(V),-1,dtype=np.int32);fixed=np.zeros(len(V),bool)
    sh=np.ptp(S.reshape(-1,3),axis=0)[1];th=np.ptp(T.reshape(-1,3),axis=0)[1]
    scale=float(np.clip(th/max(sh,1e-6),.35,2.5))
    sup=unit(source_points['j_kubi']-source_points['j_kosi']);tup=unit(target_points['j_kubi']-target_points['j_kosi'])
    sl=unit(source_points['j_sako_l']-source_points['j_sako_r']);tl=unit(target_points['j_sako_l']-target_points['j_sako_r'])
    for i,ids in enumerate(groups):
        v=V[ids];q=Q[ids];_,sn,sg,sd,_=closest_surface(v,S)
        # A body-encircling construction (e.g. a closed cuff) must adapt
        # to target circumference. Only a compact, localized attachment
        # on one actual surface patch is eligible for rigid transport.
        if np.ptp(v,axis=0).max()>.06*sh or sd.min()>.012:continue
        if np.linalg.norm(sn.mean(0))<.75:continue
        near=sd<=sd.min()+max(.0008,.001*sh);weights=np.exp(-sd[near]/max(.002,.004*sh));weights/=weights.sum()
        sroot=np.sum(v[near]*weights[:,None],axis=0)
        # Only a source-confirmed close body attachment gets an explicit
        # skin anchor. Free decoration follows the shared mapped fabric.
        troot=np.sum((anchors[ids][near] if sd.min()<.012 and confidence[ids[near]].max(initial=0)>.05 else q[near])*weights[:,None],axis=0)
        sN=unit(np.sum(sn[near]*weights[:,None],axis=0))
        tN=unit(np.sum(normals[ids][near]*weights[:,None],axis=0))
        if min(np.linalg.norm(sN),np.linalg.norm(tN))<.9:continue
        up_ok=min(np.linalg.norm(sup-sN*np.dot(sup,sN)),np.linalg.norm(tup-tN*np.dot(tup,tN)))>.3
        a=frame(sN,sup,sl,up_ok);b=frame(tN,tup,tl,up_ok)
        R=b@a.T
        if not np.allclose(R.T@R,np.eye(3),atol=1e-4)or np.linalg.det(R)<.99:continue
        prior=(v-sroot)@R.T*scale+troot
        # When a verified real skin feature anchors this compact structure,
        # preserve the original feature-relative position, not an arbitrary
        # nearest fitting point or a drifted body-map control.
        if feature_p is not None and len(feature_p):
            fd=np.linalg.norm(feature_p-sroot,axis=1);fidx=int(np.argmin(fd))
            if fd[fidx]<.012:
                ps=feature_p[fidx];qt=feature_q[fidx]
                _,an,_,_,_=closest_surface(ps[None,:],S);_,bn,_,_,_=closest_surface(qt[None,:],T)
                a0=frame(an[0],sup,sl);b0=frame(bn[0],tup,tl);rotation=b0@a0.T
                if np.allclose(rotation.T@rotation,np.eye(3),atol=1e-4)and np.linalg.det(rotation)>.99:
                    desired=(v-ps)@rotation.T*scale+qt
                    exterior=sg>=-.00005
                    # Find the minimum collective normal offset needed for
                    # the genuinely source-exterior geometry. A matched
                    # feature locks tangential location and orientation,
                    # without forcing new skin penetration.
                    def deficit(offset):
                        signed=closest_surface(desired+bn[0]*offset,T)[2]
                        return signed[exterior].min(initial=1.)
                    goal=max(.00025,min(.001,sd[near].min()*scale*.5))
                    if not exterior.any():goal=0
                    hi=.012
                    if deficit(hi)>=goal:
                        lo=0.
                        for _ in range(12):
                            mid=(lo+hi)/2
                            if deficit(mid)>=goal:hi=mid
                            else:lo=mid
                        prior=desired+bn[0]*hi
                        fixed[ids]=True
                        emit(f'Verified skin feature attachment: {len(ids)} vertices, normal clearance offset {hi*1000:.2f} mm')
        Q[ids]=prior
        labels[ids]=i
        # Let the attachment, not hanging components, govern the group's
        # body-location term. Every vertex remains collision constrained.
        confidence[ids[~near]]=0
    emit(f'Native structural source-frame prior: {len(np.unique(labels[labels>=0]))} rigid assemblies')
    return Q,confidence,labels,fixed

def shared_structure_rows(B,labels,fixed=None):
    # Eliminate independent deformation of a verified rigid assembly in
    # the actual common fit. It has one shared translation in the same
    # field and participates in every body/layer constraint.
    ids=np.flatnonzero(labels>=0)
    if not len(ids):return B
    _,inv=np.unique(labels[ids],return_inverse=True);count=np.bincount(inv)
    G=sparse.csr_matrix((1/count[inv],(inv,ids)),shape=(len(count),B.shape[0]))
    mapped=G@B
    # Replace only selected rows without constructing a sparse LIL matrix
    # for the enormous unselected garment field.
    keep=np.ones(B.shape[0]);keep[ids]=0
    E=sparse.csr_matrix((np.ones(len(ids)),(ids,inv)),shape=(B.shape[0],len(count)))
    result=B.multiply(keep[:,None]).tocsr()+E@mapped
    if fixed is not None and np.any(fixed):
        # A verified feature attachment is already fixed in its own
        # anatomical frame; surrounding fabric still solves all contacts.
        result=result.multiply((~np.asarray(fixed,bool))[:,None]).tocsr()
    result.eliminate_zeros()
    return result
