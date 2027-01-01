"""Source-certified exterior coverage of non-homologous body volume.

A target skin surface may protrude through a garment even when its nearest
point and homologous source controls look correct. Activate only on exact
new transverse intersections, then constrain the exterior garment plane at
real target body points. Never modifies vertices outside the common solve.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from surface_distance import closest_surface,crossings,crossings_selected


def _normals(tri):
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)


def _bary(tri,point):
    a=tri[:,0];u=tri[:,1]-a;v=tri[:,2]-a;w=point-a
    uu=np.sum(u*u,1);vv=np.sum(v*v,1);uv=np.sum(u*v,1);wu=np.sum(w*u,1);wv=np.sum(w*v,1);d=uu*vv-uv*uv
    b=np.divide(vv*wu-uv*wv,d,out=np.zeros_like(wu),where=d>1e-20);c=np.divide(uu*wv-uv*wu,d,out=np.zeros_like(wv),where=d>1e-20)
    raw=np.c_[1-b-c,b,c];clipped=np.clip(raw,0,1);clipped/=np.maximum(clipped.sum(1)[:,None],1e-12)
    return raw,clipped

class SourceExteriorVolume:
    def __init__(self,V,F,S,T,face_offsets,Q=None,local_confidence=None,body_anchor=None,body_normal=None,emit=None):
        self.V,self.F,self.T=V,F,T
        self.centers=V[F].mean(1);src_n=_normals(V[F]);_,body_n,src_signed,src_dist,_=closest_surface(self.centers,S)
        agree=np.einsum('ij,ij->i',src_n,body_n);self.orientation=np.where(agree<0,-1.,1.)
        source_pairs=crossings(V[F],S);self.certified=(src_signed>=-.00015)&(src_dist<.05)&(np.abs(agree)>.25)
        self.certified[source_pairs[:,0]]=False
        self.face_ids=np.flatnonzero(self.certified);self.domain=np.searchsorted(face_offsets[1:],np.arange(len(F)),side='right')
        # Pressure is transported along the source construction's preserved
        # exterior direction, never along a newly creased/rotating face.
        # Weld only geometrically coincident source points within one native
        # garment domain; do not connect unrelated nearby fabric layers.
        _,weld=np.unique(np.round(V/1e-7).astype(np.int64),axis=0,return_inverse=True)
        edges=np.sort(weld[F[:,[0,1,1,2,2,0]]].reshape(-1,2),axis=1)
        when=np.repeat(np.arange(len(F)),3)
        keys=np.c_[np.repeat(self.domain,3),edges]
        unique,inv,count=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
        order=np.argsort(inv,kind='stable');starts=np.r_[0,np.cumsum(count)[:-1]]
        paired=starts[count==2];a=when[order[paired]];b=when[order[paired+1]]
        edge_distance=np.maximum(np.linalg.norm(self.centers[a]-self.centers[b],axis=1),1e-7)
        from scipy.sparse.csgraph import dijkstra
        graph=sparse.csr_matrix((np.r_[edge_distance,edge_distance],(np.r_[a,b],np.r_[b,a])),shape=(len(F),len(F)))
        boundary=np.unique(when[order[starts[count==1]]]);self.boundary_distance=dijkstra(graph,directed=False,indices=boundary,min_only=True) if len(boundary) else np.full(len(F),np.inf)
        self.edge_scale=np.mean(np.linalg.norm(V[F[:,[1,2,0]]]-V[F],axis=2),axis=1)
        source_dir=src_n*self.orientation[:,None]
        agree_edge=np.einsum('ij,ij->i',source_dir[a],source_dir[b])>.5
        a,b=a[agree_edge],b[agree_edge];weight=np.ones(len(a))
        A=sparse.csr_matrix((np.r_[weight,weight],(np.r_[a,b],np.r_[b,a])),shape=(len(F),len(F)))
        n=_normals((V if Q is None else Q)[F])*self.orientation[:,None]
        seed=n.copy();
        for _ in range(3):
            # Smooth within a source-connected region, preserving folds
            # and open construction instead of pushing a single triangle.
            n=seed+A@n;n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
        self.direction=n
        flat=T.reshape(-1,3);self.skin,self.skin_ids=np.unique(flat,axis=0,return_inverse=True);self.skin_ids=self.skin_ids.reshape(-1,3)
        self.local_confidence=local_confidence
        self.body_anchor=body_anchor
        self.body_normal=body_normal
        self.emit=emit or (lambda _:None)
        self.skin_normal=closest_surface(self.skin,T)[1] if local_confidence is not None and np.any(local_confidence>.8) else None
        self.tree=cKDTree(self.skin);self.active={};self.scale=float(np.clip(np.ptp(T.reshape(-1,3),axis=0)[1]/1.65,.45,2.0))

    def update(self,current,Q):
        F=self.F;tri=current[F];n=self.direction
        pairs=crossings_selected(tri,self.T,self.face_ids)
        if len(pairs):
            seed_faces=np.unique(pairs[:,0]);seed_skin=np.unique(self.skin_ids[pairs[:,1]])
            # Direct exact-intersection witnesses. Preserve source-visible
            # orientation, never mistake an exposed hem for a covered body.
            f=np.repeat(pairs[:,0],3);s=self.skin_ids[pairs[:,1]].ravel();p=self.skin[s]
            signed=np.einsum('ij,ij->i',p-tri[f,0],n[f]);use=signed>.00012
            _,bary=_bary(tri[f[use]],p[use])
            for a,b,w in zip(f[use],s[use],bary):self.active.setdefault((int(a),int(b)),(0.,w.copy()))
            # A non-homologous bulge can extend beyond the intersecting edge.
            # Inspect that connected local source coverage neighborhood, not
            # all nearby exposed skin or the nearest arbitrary body slot.
            nearby=np.unique(np.concatenate(self.tree.query_ball_point(self.skin[seed_skin],.045*self.scale))) if len(seed_skin) else np.empty(0,int)
            if len(nearby):
                cp,_,_,dist,face=closest_surface(self.skin[nearby],tri)
                raw,_=_bary(tri[face],cp)
                sgn=np.einsum('ij,ij->i',self.skin[nearby]-cp,n[face]);seed_tree=cKDTree(self.centers[seed_faces]);source_d,j=seed_tree.query(self.centers[face]);same=self.domain[face]==self.domain[seed_faces[j]]
                # A source edge/open cuff must never gain artificial coverage
                # from a nearby target point. Direct intersections still
                # receive a witness, but proximity alone is insufficient.
                interior=self.boundary_distance[face]>np.maximum(self.edge_scale[face]*1.5,.003)
                use=self.certified[face]&same&interior&(source_d<.035)&(dist<.065*self.scale)&(sgn>.00025)&(raw.min(1)>.01)
                ff=face[use];ss=nearby[use];depth=sgn[use]
                # Keep the most exterior actual point for a face, avoiding
                # multiplicity bias from dense body mesh tessellation.
                order=np.argsort(depth)[::-1];_,first=np.unique(ff[order],return_index=True);best=order[first]
                _,bar=_bary(tri[ff[best]],self.skin[ss[best]])
                for a,b,w in zip(ff[best],ss[best],bar):self.active.setdefault((int(a),int(b)),(0.,w.copy()))
        if not self.active:return sparse.csr_matrix((0,len(self.V))),np.empty((0,3)),np.empty(0),np.empty(0),[]
        k=np.asarray(list(self.active),int);f,s=k.T;p=self.skin[s];dual=np.asarray([x[0]for x in self.active.values()]);bary=np.asarray([x[1]for x in self.active.values()])
        norm=n[f].copy();valid_chart=np.ones(len(f),bool)
        if self.skin_normal is not None:
            local=np.einsum('ij,ij->i',bary,self.local_confidence[F[f]])>.8
            if local.any():
                # The volume witness must belong to the same source-certified
                # anatomical chart as the cloth. A neighbouring finger (or
                # other unrelated body surface) is not an outward coverage
                # direction for this face; exact facet collision remains active.
                anchor=np.einsum('ij,ijk->ik',bary,self.body_anchor[F[f]])
                cn=np.einsum('ij,ijk->ik',bary,self.body_normal[F[f]])
                cn/=np.maximum(np.linalg.norm(cn,axis=1)[:,None],1e-12)
                sn=self.skin_normal[s]
                dd=p-anchor; tangent=dd-cn*(dd*cn).sum(1)[:,None]
                agree=(cn*sn).sum(1)>.5
                # A finite material chart uses the physically local source
                # face scale, with the already-certified native skin anchor.
                radius=np.maximum(self.edge_scale[f]*2*self.scale,.010*self.scale)
                near=np.linalg.norm(tangent,axis=1)<radius
                valid_chart[local]=agree[local]&near[local]
                # For the chart-supported true body point the actual skin
                # outward normal defines the exterior, not a flipped seed face.
                choose=local&valid_chart
                norm[choose]=sn[choose]
                self.emit(f'Native volume chart: {int((local&~valid_chart).sum())} unrelated body witnesses retired; {int(choose.sum())} outward normals derived from target skin')
        side=np.einsum('ij,ij->i',p-np.einsum('ni,nij->nj',bary,tri[f]),norm)
        keep=valid_chart&(np.linalg.norm(p-tri[f].mean(1),axis=1)<.09*self.scale)&((side>-.002)|(dual>0))
        for key,ok in zip(self.active.copy(),valid_chart):
            if not ok:self.active.pop(key,None)
        f,s,bary,norm,p,dual=f[keep],s[keep],bary[keep],norm[keep],p[keep],dual[keep]
        P=sparse.csr_matrix((bary.ravel(),(np.repeat(np.arange(len(f)),3),F[f].ravel())),shape=(len(f),len(self.V)))
        base=np.einsum('ij,ij->i',P@Q-p,norm)*1000-.15
        return P,norm,base,dual,[(int(a),int(b))for a,b in zip(f,s)]

    def update_dual(self,keys,gap,rho):
        for k,d in zip(keys,gap):
            alpha,bary=self.active[k];self.active[k]=(max(0.,alpha-rho*float(d)),bary)
