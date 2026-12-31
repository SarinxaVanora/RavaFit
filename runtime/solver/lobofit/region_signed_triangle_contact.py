"""Source-signed exact face contacts as an opt-in LoBoFit diagnostic objective."""
import sys
import numpy as np
import torch
from surface_distance import closest_surface,crossings

class SignedTriangleContact:
    def __init__(self,v,f,src,dst,hidden):
        self.v=v;self.f=f;self.T=dst.vertices[dst.faces];S=src.vertices[src.faces]
        self.ss=closest_surface(v,S)[2];self.hidden=hidden
        known=np.unique(crossings(v[f],S)[:,0])
        self.authorized=np.zeros(len(f),bool)
        self.authorized[known]=hidden[f[known]].any(1)
        self.inside=(self.ss[f]<-1e-5).all(1)&hidden[f].any(1)
        self.bary=np.array([(i,j,4-i-j) for i in range(5) for j in range(5-i)],np.float32)/4
        self.rows=[]
    @torch.no_grad()
    def refresh(self,p):
        x=p.detach().cpu().numpy();tri=x[self.f]
        cuts=np.unique(crossings(tri,self.T)[:,0])
        cuts=cuts[~self.authorized[cuts]]
        self.rows=[]
        for sign,ids in [(1,cuts[~self.inside[cuts]]),(-1,cuts[self.inside[cuts]])]:
            if not len(ids):continue
            sample=np.einsum('si,nij->nsj',self.bary,tri[ids])
            q,n,sd,_,_=closest_surface(sample.reshape(-1,3),self.T)
            k=(sd.reshape(len(ids),len(self.bary))*sign).argmin(1)
            sel=k+np.arange(len(ids))*len(self.bary)
            self.rows.append((torch.as_tensor(self.f[ids],device=p.device,dtype=torch.long),torch.as_tensor(self.bary[k],device=p.device),torch.as_tensor(q[sel],device=p.device,dtype=p.dtype),torch.as_tensor(n[sel]*sign,device=p.device,dtype=p.dtype)))
        print('[Signed contacts]',len(cuts), 'concealed',int(self.inside[cuts].sum()),file=sys.stderr,flush=True)
    def __call__(self,p):
        loss=p.sum()*0
        for f,b,q,n in self.rows:
            sdf=(((p[f]*b[:,:,None]).sum(1)-q)*n).sum(1)
            loss=loss+torch.relu(.00035-sdf).mean()
        return loss
