"""One shared geometry solve, with independent region-certified material DOFs.

Exact source seam copies remain identical; close but disconnected anatomy or
fabric cannot be dragged by the local chart's correction through a common grid.
"""
import numpy as np
from scipy import sparse


def extend(B,R,vertices,faces,authority):
    V=np.asarray(vertices);a=np.asarray(authority,dtype=float)
    if len(a)!=len(V)or not np.any(a>.001):return B,R,np.zeros(len(V))
    _,ids,cnt=np.unique(np.round(V,7),axis=0,return_inverse=True,return_counts=True)
    aa=np.zeros(len(cnt));np.maximum.at(aa,ids,a);a=aa[ids];used=np.flatnonzero(aa>.001);N=len(used)
    lookup=np.full(len(aa),-1,dtype=int);lookup[used]=np.arange(N)
    rows=np.flatnonzero(a>.001)
    local=sparse.csr_matrix((a[rows],(rows,lookup[ids[rows]])),shape=(len(V),N))
    # Preserve shared coarse motion away from independent certified material.
    B=sparse.hstack([sparse.diags(1-a)@B,local],format='csr')
    F=lookup[ids[faces]]
    edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
    edges=edges[(edges[:,0]>=0)&(edges[:,1]>=0)&(edges[:,0]!=edges[:,1])]
    i,j=edges.T if len(edges)else (np.empty(0,int),np.empty(0,int))
    A=sparse.csr_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(N,N));deg=np.asarray(A.sum(1)).ravel()
    L=sparse.eye(N)-sparse.diags(1/np.maximum(deg,1))@A
    D=sparse.csr_matrix((np.tile([-1.,1.],len(edges)),(np.repeat(np.arange(len(edges)),2),edges.ravel())),shape=(len(edges),N))
    regular=.3*sparse.eye(N)+.4*(D.T@D)+3.*(L.T@L)
    return B,sparse.block_diag([R,regular],format='csr'),a
