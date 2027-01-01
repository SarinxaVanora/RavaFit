"""Retain actual embedded source skin's native material-chart influences.

Catalogue bodies can share the exact source geometry with a different skin
revision (for example, an older body without terminal physics/digit joints).
Exact coincident anatomical surface points carry the original model's real
weights, not the catalogue's substitute weights. Missing or conflicting
points retain the catalogue support; no native vertex geometry is changed.
"""
import numpy as np
from scipy.spatial import cKDTree
from .native_contact_runtime import _cosmetic

def merge(reference,entries,rig_names,emit=print):
    names=list(rig_names);idx={k:i for i,k in enumerate(names)}
    old_names=reference['joint_names'];old=np.asarray(reference['W'],float)
    base=np.zeros((len(old),len(names)),float)
    for k,n in enumerate(old_names):
        if n in idx:base[:,idx[n]]+=old[:,k]
        elif np.any(old[:,k]>1e-7):return reference,0
    V=np.asarray(reference['V']);src=[];ws=[]
    for g,n in entries:
        d=g.data(n)
        if _cosmetic(d.get('material','')):continue
        w=d.get('W');source_names=d.get('joint_names')
        if w is None or source_names is None:continue
        v=np.asarray(d['V']);a=np.zeros((len(v),len(names)),float)
        valid=True
        for k,j in enumerate(source_names):
            if j in idx:a[:,idx[j]]+=w[:,k]
            elif np.any(w[:,k]>1e-7):valid=False;break
        if valid:src.append(v);ws.append(a)
    if not src:return reference,0
    p=np.vstack(src);w=np.vstack(ws);tree=cKDTree(p)
    # Native serialized precision: match positions to within one micrometre
    # and retain weight authority only when split/duplicated skin corners
    # agree, so joins and unrelated overlapping geometry cannot inject a rig.
    hits=tree.query_ball_point(V,1e-6);new=base.copy();accepted=0
    for i,ids in enumerate(hits):
        if not ids:continue
        donors=w[np.asarray(ids,int)]
        if np.any(np.abs(donors.sum(1)-1)>.005) or np.max(np.ptp(donors,axis=0))>.025:continue
        native=donors.mean(0);native/=native.sum()
        new[i]=native;accepted+=1
    if not accepted:return reference,0
    emit(f'Native embedded source material chart: {accepted}/{len(V)} exact coincident support vertices retain original joint influences')
    return dict(reference,W=new.astype(old.dtype),joint_names=names),accepted
