"""Source-authored, shared native body field.

The core used in the shape-first development passes: mutually certified
native anatomical rays, one smooth volumetric map, continuous regional
affine transport for incompletely supported construction. Every garment
domain starts from untouched source geometry. No race, gender, item,
material name or pre-fitted fixture chooses the deformation.
"""
from dataclasses import dataclass
import numpy as np
from .symmetric_rbf import thin_plate as RBFInterpolator
from scipy.spatial import cKDTree
from surface_distance import closest_surface
from .native_anatomical_guides import select, extend
from .native_terminal_guides import select as terminal_select, extend as terminal_extend
from .authored_region_ray import RegionRayAnchor
from .authored_region_weights import source_region_weights


def retained_mask(points, reference, native):
    if native is None or not len(native):
        return np.zeros(len(points),bool)
    q=closest_surface(points,reference)[0]
    return closest_surface(q,native)[3]<=.004


@dataclass
class AuthoredBodyField:
    source: object
    target: object
    smooth: object
    regional: list
    report: dict
    control_pairs: tuple

    def predict(self, vertices, detail):
        v=np.asarray(vertices,dtype=np.float32)
        if self.smooth is None:raise ValueError("This body field contains control pairs only")
        raw=self.smooth(v).astype(np.float32)
        rw=source_region_weights(v,self.source)
        affine=np.zeros_like(raw,dtype=float);mass=np.zeros(len(v))
        for k,transform in enumerate(self.regional):
            if transform is None:continue
            c,y,M=transform
            affine+=rw[:,k,None]*((v-c)@M+y);mass+=rw[:,k]
        affine/=np.maximum(mass[:,None],1e-12)
        # Underconstrained regional maps retain the certified smooth field.
        blend=(mass>=.95).astype(float)
        base=(raw+blend[:,None]*(affine-raw)).astype(np.float32)
        return (base+float(detail)*(raw-base)).astype(np.float32)


def build(source,target,progress=None,*,control_only=False):
    """Reproduce body controls from actual filtered body surfaces and rig."""
    def emit(message):
        if progress is not None:progress(message)
    sp,tp=source.native_points,target.native_points
    ss,ts=source.native_support_surfaces,target.native_support_surfaces
    guides=select(sp,tp,ss,ts)
    extend(source,sp,ss,guides);extend(target,tp,ts,guides)
    terminals=terminal_select(sp,tp,ss,ts,guides)
    terminal_extend(source,ss,terminals,'source');terminal_extend(target,ts,terminals,'target')
    def voxel(v,h):
        _,idx=np.unique(np.floor(v/h).astype(np.int64),axis=0,return_index=True)
        return np.sort(idx)
    def anchor(a,b):
        vv=a.vertices;ids=voxel(vv,.009)
        ray=RegionRayAnchor(vv,a.faces,ids,a,b,tangential=True,hidden=np.ones(len(vv),bool))
        return vv[ray.ids.numpy()].astype(float),ray.anchor.numpy().astype(float)
    p,q=anchor(source,target);t,s=anchor(target,source)
    forward,reverse=len(p),len(s)
    p=np.vstack([p,s]);q=np.vstack([q,t])
    if len(p)<20:raise ValueError("Insufficient certified native body correspondence")
    # Same voxel average and robust local affine discrepancy screen as the
    # approved source-field stage. No target race-specific parameters.
    keys=np.floor(p/.012).astype(int);_,inv=np.unique(keys,axis=0,return_inverse=True);inv=inv.reshape(-1)
    n=inv.max()+1;pp=np.zeros((n,3));qq=np.zeros((n,3));cnt=np.bincount(inv)
    np.add.at(pp,inv,p);np.add.at(qq,inv,q);pp/=cnt[:,None];qq/=cnt[:,None]
    tree=cKDTree(pp);_,nn=tree.query(pp,k=min(18,len(pp)));err=[]
    for i,rows in enumerate(nn):
        X=np.c_[pp[rows]-pp[i],np.ones(len(rows))]
        H=X.T@X;H[:3,:3]+=np.eye(3)*.00001
        pred=np.linalg.solve(H,X.T@qq[rows])[-1]
        err.append(np.linalg.norm(pred-qq[i]))
    err=np.asarray(err);keep=err<max(.007,np.quantile(err,.92));pp=pp[keep];qq=qq[keep]
    if len(pp)<20:raise ValueError("Insufficient robust native body controls")
    # The unified driver uses the certified controls to construct its own
    # coherent body spline; it never consumes this old predictor. Preserve
    # all controls, regional support and report evidence without building an
    # unused dense thin-plate interpolation system. Other predictor callers
    # retain the original behavior.
    smooth=None if control_only else RBFInterpolator(pp,qq,kernel='thin_plate_spline',smoothing=.001,degree=1)
    rw=source_region_weights(pp,source);regional=[]
    for k in range(rw.shape[1]):
        ww=rw[:,k];use=ww>.05
        if use.sum()<20:regional.append(None);continue
        X,Y,w=pp[use],qq[use],ww[use]
        c=np.average(X,axis=0,weights=w);yc=np.average(Y,axis=0,weights=w)
        xx=X-c;yy=Y-yc;H=xx.T@(w[:,None]*xx);G=xx.T@(w[:,None]*yy);ridge=np.trace(H)*.0005+1e-8
        A=source.Bones;B=target.Bones
        ratio=np.linalg.norm(B.tailArray[k]-B.headArray[k])/np.linalg.norm(A.tailArray[k]-A.headArray[k])
        a=np.stack([A.lx_coord[k],A.ly_coord[k],A.lz_coord[k]],axis=1)
        b=np.stack([B.lx_coord[k],B.ly_coord[k],B.lz_coord[k]],axis=1)
        regular=a@b.T*ratio
        M=np.linalg.solve(H+np.eye(3)*ridge,G+ridge*regular)
        U,S,V=np.linalg.svd(M);S=np.maximum(S,ratio*.25);M=U@np.diag(S)@V
        if np.linalg.det(M)<=0:M=regular
        regional.append((c,yc,M))
    report=dict(driver='authored_shared_native_field',forward_controls=forward,reverse_controls=reverse,
        retained_controls=len(pp),rejected_controls=int((~keep).sum()),native_guides=len(guides),
        native_terminal_guides=len(terminals),regions=sum(x is not None for x in regional))
    emit(f"Paired native body field: {len(pp)} certified controls, {len(guides)+len(terminals)} terminal guides.")
    return AuthoredBodyField(source,target,smooth,regional,report,(pp,qq))


def fit_domains(field, domains, native_source):
    """Source skin visibility controls fine-vs-structural field, not labels."""
    S=field.source.vertices[field.source.faces]
    area_total=retained_total=0.
    for data in domains.values():
        v,f=data['V'],data['F'];tri=v[f]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/6
        mass=np.bincount(f.ravel(),weights=np.repeat(area,3),minlength=len(v))
        rm=retained_mask(v,S,native_source)
        area_total+=float(mass.sum());retained_total+=float(mass[rm].sum())
    fraction=retained_total/max(area_total,1e-12)
    detail=float(np.clip((fraction-.95)/.05,0,1));detail=detail*detail*(3-2*detail)
    result={n:field.predict(data['V'],detail)for n,data in domains.items()}
    return result,{**field.report,'retained_source_area_fraction':fraction,'surface_detail_blend':detail}
