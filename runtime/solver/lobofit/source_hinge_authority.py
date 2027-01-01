"""Source-conditioned material fold constraints on genuine adjacent triangles.

Only smooth source hinges are constrained; source-created creases, ambiguous
non-manifold edges and independent layers are not replaced or smoothed.
Current active hinges are re-evaluated during the same shared geometry solve.
"""
import numpy as np

class SourceHingeAuthority:
    def __init__(self,V,F,face_offsets,ratio):
        pairs=[];heights=[];limits=[];counts=[]
        for lo,hi in zip(face_offsets[:-1],face_offsets[1:]):
            fs=F[lo:hi]
            if not len(fs):continue
            used,local=np.unique(fs,return_inverse=True)
            uv,inv=np.unique(np.round(V[used],7),axis=0,return_inverse=True)
            a=inv[local].reshape(-1,3)
            ed=np.sort(np.concatenate([a[:,[0,1]],a[:,[1,2]],a[:,[2,0]]]),axis=1)
            own=np.tile(np.arange(len(fs)),3)
            ue,ei,cnt=np.unique(ed,axis=0,return_inverse=True,return_counts=True)
            order=np.argsort(ei,kind='stable');off=np.r_[0,np.cumsum(cnt)]
            ix=np.flatnonzero(cnt==2)
            left,right=own[order[off[ix]]],own[order[off[ix]+1]]
            e=ue[ix];tri=V[fs];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area2=np.linalg.norm(normal,axis=1)
            n=normal/np.maximum(area2[:,None],1e-15)
            dot=np.clip(np.einsum('ij,ij->i',n[left],n[right]),-1,1)
            angle=np.arccos(dot);length=np.linalg.norm(uv[e[:,1]]-uv[e[:,0]],axis=1)
            # Legitimately curved source material can curve in the target.
            # Only source-smooth, manifold, useful facets certify this bound.
            keep=(left!=right)&(length>.0001)&(area2[left]>2e-9)&(area2[right]>2e-9)&(angle<np.deg2rad(25))
            l,r,e,angle,length=left[keep],right[keep],e[keep],angle[keep],length[keep]
            if not len(l):continue
            pairs.append(np.stack([fs[l],fs[r]],axis=1))
            h=(area2[l]+area2[r])/(2*length)*ratio*1000
            # Physical local scale: bending on a minuscule source facet is
            # not given the same leverage as a broad visible cloth patch.
            heights.append(np.clip(h,.25,12))
            limits.append(np.maximum(np.deg2rad(30),angle+np.deg2rad(23)))
        self.pairs=np.concatenate(pairs) if pairs else np.empty((0,2,3),int)
        self.height=np.concatenate(heights) if heights else np.empty(0)
        self.limit=np.concatenate(limits) if limits else np.empty(0)
        self.active=np.empty(0,int);self.dual=np.zeros(len(self.pairs));self.rho=12.
    @staticmethod
    def _normals(X,faces):
        tri=X[faces];u=tri[...,1,:]-tri[...,0,:];v=tri[...,2,:]-tri[...,0,:]
        normal=np.cross(u,v);norm=np.linalg.norm(normal,axis=-1);n=normal/np.maximum(norm[...,None],1e-9)
        return u,v,n,norm
    def _angle(self,X,ids):
        u,v,n,norm=self._normals(X,self.pairs[ids])
        dot=np.clip(np.einsum('ij,ij->i',n[:,0],n[:,1]),-1,1)
        angle=np.arccos(dot)
        return angle,u,v,n,norm,dot
    def update(self,X):
        all_ids=np.arange(len(self.pairs))
        angle,*_=self._angle(X,all_ids)
        self.active=np.flatnonzero((angle>self.limit-np.deg2rad(4))|(self.dual>0))
        excess=np.maximum(angle-self.limit,0)
        return int(np.count_nonzero(excess)), float(np.max(excess,initial=0)*180/np.pi)
    def loss(self,X):
        ids=self.active;faces=self.pairs[ids]
        g=np.zeros_like(X)
        if not len(ids):return 0.,g
        a,u,v,n,l,dot=self._angle(X,ids)
        h=self.height[ids];raw=(a-self.limit[ids])*h
        residual=np.maximum(raw+self.dual[ids]/self.rho,0)
        val=.5*self.rho*(residual@residual)
        # Chain rule angle -> unit face normal -> triangle vertices.
        # X is in millimetres, so gradients are in the same units as the
        # shared latent solve. Clip only division at degenerate triangles.
        sin=np.sqrt(np.maximum(1-dot*dot,1e-10))
        k=-(self.rho*residual*h/sin)
        gn0=(n[:,1]-dot[:,None]*n[:,0])*k[:,None]/np.maximum(l[:,0,None],1e-8)
        gn1=(n[:,0]-dot[:,None]*n[:,1])*k[:,None]/np.maximum(l[:,1,None],1e-8)
        gn=np.stack([gn0,gn1],axis=1)
        gb=np.cross(v,gn);gc=np.cross(gn,u);ga=-gb-gc
        whole=np.stack([ga,gb,gc],axis=2)
        for i in range(2):
            for j in range(3):np.add.at(g,faces[:,i,j],whole[:,i,j])
        return float(val),g
    def update_dual(self,X):
        ids=self.active
        a,*_=self._angle(X,ids)
        r=(a-self.limit[ids])*self.height[ids]
        self.dual[ids]=np.maximum(0,self.dual[ids]+self.rho*r)
        self.rho=min(self.rho*1.6,100.)
        return float(np.sqrt(np.mean(np.maximum(r,0)**2))) if len(r)else 0.
    def linearize(self,Q,delta):
        from scipy.sparse import csr_matrix
        X=Q+delta;ids=self.active;faces=self.pairs[ids]
        if not len(ids):
            self.J=csr_matrix((0,X.size));self.base=np.empty(0);return
        a,u,v,n,l,dot=self._angle(X,ids)
        h=self.height[ids];raw=(a-self.limit[ids])*h
        sin=np.sqrt(np.maximum(1-dot*dot,1e-10));k=-h/sin
        gn0=(n[:,1]-dot[:,None]*n[:,0])*k[:,None]/np.maximum(l[:,0,None],1e-8)
        gn1=(n[:,0]-dot[:,None]*n[:,1])*k[:,None]/np.maximum(l[:,1,None],1e-8)
        gn=np.stack([gn0,gn1],axis=1);gb=np.cross(v,gn);gc=np.cross(gn,u);ga=-gb-gc
        grad=np.stack([ga,gb,gc],axis=2)
        # Degenerate local Jacobians cannot be permitted to dominate
        # physical clearance. Equilibrate the residual and its row.
        size=np.linalg.norm(grad.reshape(len(ids),-1),axis=1)
        balance=np.minimum(1.,8/np.maximum(size,1e-9))
        grad*=balance[:,None,None,None];raw*=balance
        col=(faces[...,None]*3+np.arange(3)).reshape(len(ids),-1)
        self.J=csr_matrix((grad.reshape(-1),(np.repeat(np.arange(len(ids)),18),col.reshape(-1))),shape=(len(ids),X.size))
        self.base=raw-self.J@delta.ravel()
        self.balance=balance
    def linear_loss(self,delta):
        r=self.base+self.J@delta.ravel()
        r=np.maximum(r+self.dual[self.active]/self.rho,0)
        return .5*self.rho*(r@r),(self.J.T@(self.rho*r)).reshape(delta.shape)
    def linear_dual(self,delta,X):
        ids=self.active
        if not len(ids):return 0.
        # Dual updates use real post-step angle residual, not a stale
        # linearized residual, keeping this a source-angle constraint.
        a,*_=self._angle(X,ids)
        r=(a-self.limit[ids])*self.height[ids]*self.balance
        self.dual[ids]=np.maximum(0,self.dual[ids]+self.rho*r)
        self.rho=min(self.rho*1.6,100.)
        return float(np.sqrt(np.mean(np.maximum(r,0)**2)))
    def mass(self,shape):
        A=abs(self.J);return np.asarray(A.T@(self.rho*np.asarray(A.sum(axis=1)).ravel())).reshape(shape,3).sum(1)
