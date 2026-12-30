"""Source differential transport from the accepted curvature stage."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.sparse.csgraph import connected_components

def source_fit(V,Q,F,k=32,passes=2):
    # Weld duplicated mesh seam positions. Average original target only where
    # seam target is already coincident to avoid silently fusing loose layers.
    a=np.c_[np.rint(V/1e-6),np.rint(Q/1e-5)]
    _,inv,cnt=np.unique(a,axis=0,return_inverse=True,return_counts=True)
    n=len(cnt);v=np.zeros((n,3));q=v.copy()
    np.add.at(v,inv,V);v/=cnt[:,None];np.add.at(q,inv,Q);q/=cnt[:,None]
    f=inv[F];e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    g=sparse.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()
    _,lab=connected_components(g); out=q.copy()
    for label in np.unique(lab):
        ii=np.flatnonzero(lab==label)
        if len(ii)<8:continue
        # Source connected component avoids smoothing across loose layers.
        x=v[ii];tree=cKDTree(x);d,j=tree.query(x,k=min(k,len(ii)))
        h=np.maximum(d[:,-1],1e-6);o=(x[j]-x[:,None,:])/h[:,None,None]
        # Gaussian local regression; source wrinkles in x remain in result.
        w=np.exp(-4*(d/h[:,None])**2)
        A=np.concatenate([np.ones((*j.shape,1)),o],axis=2)
        At=(A*w[:,:,None]).transpose(0,2,1);H=At@A
        H[:,1:,1:]+=np.eye(3)[None]*1e-6
        coef=np.linalg.solve(H,At)[:,0,:]
        for _ in range(passes):
            disp=out[ii]-x
            fit=x+np.einsum('ij,ijk->ik',coef,disp[j])
            out[ii]=fit
    return Q+(out-q)[inv]