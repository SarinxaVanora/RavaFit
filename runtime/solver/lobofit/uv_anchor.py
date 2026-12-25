"""Anatomically corroborated source skin UV attachment."""
import numpy as np
from surface_distance import closest_surface
from multi_primitive_glb import ProductionGLB
from .motion_skin import _remap
import torch
def surface_uv(glb,names,joints):
 vs=[];fs=[];ws=[];uvs=[];ns=[];off=0
 for name in names:
  d=glb.data(name)
  if d.get('UV') is None or any(x in d.get('material','').casefold() for x in ('pierc','pube','nail')):continue
  W=_remap(d,joints);f=d['F'];f=f[(W.sum(1)[f]>.999).all(1)]
  if not len(f):continue
  vs.append(d['V']);fs.append(f+off);ws.append(W);uvs.append(d['UV'][:,:2]);ns.append(d['N']);off+=len(W)
 return np.vstack(vs),np.vstack(fs),np.vstack(ws),np.vstack(uvs),np.vstack(ns)
def barycentric(p,tri):
 a,b,c=tri.transpose(1,0,2);e=b-a;j=c-a;d=p-a
 ee=(e*e).sum(1);jj=(j*j).sum(1);ej=(e*j).sum(1);ed=(e*d).sum(1);jd=(j*d).sum(1)
 den=np.maximum(ee*jj-ej*ej,1e-30)
 u=(jj*ed-ej*jd)/den;v=(ee*jd-ej*ed)/den
 b=np.maximum(np.c_[1-u-v,u,v],0);return b/np.maximum(b.sum(1)[:,None],1e-12)
def uv_map(src,tgt):
 sv,sf,sw,suv,sn=src;tv,tf,tw,tuv,tn=tgt
 def keys(uv,faces):
  q=np.round(uv[faces]*1e6).astype(np.int64)
  order=np.lexsort((q[:,:,1],q[:,:,0]),axis=1)
  return np.take_along_axis(q,order[:,:,None],axis=1),order
 sk,so=keys(suv,sf);tk,to=keys(tuv,tf);index={}
 for i,k in enumerate(tk):index.setdefault(tuple(k.ravel()),[]).append(i)
 result=np.full((len(sf),3),-1,dtype=np.int64)
 for i,key in enumerate(sk):
  candidates=index.get(tuple(key.ravel()),[])
  if not candidates:continue
  sids=sf[i,so[i]];tids=tf[candidates][:,:]
  tids=np.take_along_axis(tids,to[candidates],axis=1)
  v=sv[sids];w=sw[sids];n=sn[sids]
  distance=np.linalg.norm(tv[tids]-v[None],axis=-1).max(1)
  overlap=np.minimum(tw[tids],w[None]).sum(-1).min(1)
  normal=np.sum(tn[tids]*n[None],axis=-1).min(1)
  valid=(distance<.25)&(overlap>.55)&(normal>.1)
  if not valid.any():continue
  score=distance+.05*(1-overlap)+.02*(1-normal);score[~valid]=np.inf
  result[i,so[i]]=tids[np.argmin(score)]
 return result
class UVAnchor:
 def __init__(self,source_file,target_file,body_names,garment_names):
  self.names=list(garment_names)
  a=ProductionGLB(source_file);b=ProductionGLB(target_file);joints=a.data(garment_names[0])['joint_names']
  self.src=surface_uv(a,body_names,joints);self.tgt=surface_uv(b,b.mesh_names(),joints)
  self.map=uv_map(self.src,self.tgt)
  vv=[];ff=[];ww=[];off=0
  for n in garment_names:
   d=a.data(n);vv.append(d['V']);ff.append(d['F']+off);ww.append(_remap(d,joints));off+=len(d['V'])
  self.cloth=(np.vstack(vv),np.vstack(ff),np.vstack(ww))
 def predict(self,P):
  P=np.asarray(P,dtype=float)
  sv,sf,sw,suv,sn=self.src;tv,tf,tw,tuv,tn=self.tgt
  q,n,signed,dist,fid=closest_surface(P,sv[sf]);b=barycentric(q,sv[sf[fid]])
  src_n=np.einsum('ni,nij->nj',b,sn[sf[fid]]);src_n/=np.maximum(np.linalg.norm(src_n,axis=1,keepdims=True),1e-12)
  clothv,clothf,clothw=self.cloth
  cq,_,_,cd,ci=closest_surface(P,clothv[clothf]);cb=barycentric(cq,clothv[clothf[ci]]);W=np.einsum('ni,nij->nj',cb,clothw[clothf[ci]])
  sourceW=np.einsum('ni,nij->nj',b,sw[sf[fid]]);align=np.abs(sourceW-W).sum(1)
  valid=(self.map[fid,0]>=0)&(cd<.005)&(dist<.016)&(align<.12)&(signed>0)
  target_vertices=np.maximum(self.map[fid],0)
  target_q=np.einsum('ni,nij->nj',b,tv[target_vertices]);target_n=np.einsum('ni,nij->nj',b,tn[target_vertices]);target_n/=np.maximum(np.linalg.norm(target_n,axis=1,keepdims=True),1e-12)
  targetW=np.einsum('ni,nij->nj',b,tw[target_vertices]);overlap=np.minimum(sourceW,targetW).sum(1)
  valid&=(overlap>.65)&(np.sum(src_n*target_n,axis=1)>.3)
  def rotate(v,a,b):
   x=np.cross(a,b);c=np.sum(a*b,axis=1)
   return v+np.cross(x,v)+np.cross(x,np.cross(x,v))/np.maximum(1+c,1e-8)[:,None]
  offset=rotate(P-q,src_n,target_n);targetP=target_q+offset
  strength=np.clip((.016-dist)/.010,0,1)*np.clip((.12-align)/.08,0,1)*np.clip((overlap-.65)/.25,0,1)
  strength*=valid
  return targetP,target_n,strength,sourceW,targetW
 def prepare(self,src_verts):
  target,n,w,_,_=self.predict(src_verts.detach().numpy());idx=np.flatnonzero(w>1e-4)
  self.idx=torch.from_numpy(idx).long();self.target=torch.from_numpy(target[idx]).float();self.norm=torch.from_numpy(n[idx]).float();self.w=torch.from_numpy(w[idx]).float()
 def loss(self,p):
  if not len(self.idx):return p.sum()*0
  diff=p[self.idx]-self.target
  tan=diff-(diff*self.norm).sum(1,keepdim=True)*self.norm
  return (self.w*(tan.square().sum(1))).sum()
