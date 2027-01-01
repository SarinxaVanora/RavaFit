"""Source/target skin feature landmarks, not garment or race names.
Conservative sagittal surface profiles on verified bilateral native rigs.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks,peak_widths
import open3d as o3d
from surface_distance import closest_surface
from .anatomical_symmetry import rig_plane,project,is_symmetric_surface

def profiles(tri,points):
    plane=rig_plane(points)
    if plane is None:return []
    spine=np.asarray([points[k]for k in ('j_kosi','j_sebo_b','j_sebo_c','j_kubi')],float)
    spine=project(spine,plane);origin=spine[0];up=spine[-1]-origin;up/=np.linalg.norm(up)
    front=np.cross(plane[0],up);front/=np.linalg.norm(front)
    # Common spine segment intervals independent of body scale, including
    # adjacent axial skin where a landmark straddles a segment boundary.
    segments=(spine-origin)@up;length=segments[-1]
    if length<=.08:return []
    lo=segments[0]-.35*(segments[1]-segments[0]);hi=segments[-1]-.015*length
    ts=np.linspace(lo,hi,max(300,int((hi-lo)/.00045)))
    offset=float(np.ptp(tri.reshape(-1,3),axis=0).max()+.1)
    scene=o3d.t.geometry.RaycastingScene();v=np.asarray(tri,'f4').reshape(-1,3)
    scene.add_triangles(o3d.core.Tensor(v),o3d.core.Tensor(np.arange(len(v),dtype='u4').reshape(-1,3)))
    features=[]
    for side in (1,-1):
        n=front*side;start=origin+ts[:,None]*up+offset*n
        ray=scene.cast_rays(o3d.core.Tensor(np.c_[start,np.repeat(-n[None,:],len(ts),axis=0)].astype('f4')))
        t=ray['t_hit'].numpy();valid=np.isfinite(t)
        if valid.sum()<.8*len(t):continue
        z=offset-t;z[~valid]=np.interp(ts[~valid],ts[valid],z[valid])
        # Scale profile smoothing to anatomical length. A local concavity
        # is geometric, not a named anatomical or clothing feature.
        sigma=max(3,.014*length/(ts[1]-ts[0]))
        depth=gaussian_filter1d(z,sigma)-z
        step=ts[1]-ts[0];threshold=max(.00065,.0020*length)
        peaks,prop=find_peaks(depth,height=threshold,prominence=threshold*.65,distance=max(4,int(.014*length/step)))
        widths=peak_widths(depth,peaks,rel_height=.5)[0]*step if len(peaks)else []
        for i,k in enumerate(peaks):
            if k<8 or k>len(ts)-9 or not valid[k-6:k+7].all():continue
            # Ignore extreme sharp surface boundaries or disconnected
            # profile jumps. Native skin features must occupy a patch.
            width=widths[i]
            if not .0015<width<.05*length:continue
            if np.ptp(np.diff(z[max(0,k-5):k+6]))>.008:continue
            xyz=origin+ts[k]*up+z[k]*n
            features.append(dict(side=side,u=float(ts[k]/length),depth=float(depth[k]),prom=float(prop['prominences'][i]),width=float(width/length),point=xyz))
    return features

def match_features(src,tgt):
    pairs=[]
    for a in src:
        cand=[]
        for b in tgt:
            if a['side']!=b['side'] or abs(a['u']-b['u'])>.15:continue
            if not .45<b['depth']/a['depth']<2.6:continue
            if not .45<b['width']/a['width']<2.4:continue
            ratio=abs(np.log(b['depth']/a['depth']))+abs(np.log(b['width']/a['width']))
            # Salience/shape plus axial position, not position alone.
            cand.append((ratio+.6*abs(a['u']-b['u'])/.15,b))
        if not cand:continue
        cand.sort(key=lambda x:x[0]);cost,b=cand[0]
        if cost>1.05 or (len(cand)>1 and cand[1][0]-cost<.18):continue
        # Need reverse unique choice as well, avoid accidental symmetry
        # or arbitrary local minima on different body topologies.
        rev=[]
        for x in src:
            if x['side']!=b['side'] or abs(x['u']-b['u'])>.15:continue
            if not .45<b['depth']/x['depth']<2.6 or not .45<b['width']/x['width']<2.4:continue
            rev.append((abs(np.log(b['depth']/x['depth']))+abs(np.log(b['width']/x['width']))+.6*abs(x['u']-b['u'])/.15,x))
        rev.sort(key=lambda x:x[0])
        if rev[0][1] is not a or (len(rev)>1 and rev[1][0]-rev[0][0]<.18):continue
        pairs.append((a,b))
    return pairs

def align_feature_controls(p,q,S,T,source_points,target_points,emit):
    src=profiles(S,source_points);tgt=profiles(T,target_points)
    pairs=match_features(src,tgt)
    from scipy.spatial import cKDTree
    tree=cKDTree(p);height=np.ptp(S.reshape(-1,3),axis=0).max()
    out=q.copy();xp=[];xq=[]
    for a,b in pairs:
        ps=a['point'];qt=b['point']
        # Estimate existing anatomical map at this surface feature from
        # nearby actual controls. Affine extrapolation is bounded.
        dd,ix=tree.query(ps,k=min(16,len(p)))
        if dd[0]>.015:continue
        W=1/np.maximum(dd,.002)**2;W/=W.sum();pred=np.sum(out[ix]*W[:,None],axis=0)
        delta=qt-pred
        if not .0015<np.linalg.norm(delta)<.08*height:continue
        # Both local skin features must have actual bilateral geometrical
        # support; never impose central landmarks on asymmetric anatomy.
        sp=rig_plane(source_points);tp=rig_plane(target_points)
        if sp is None or tp is None:continue
        if not (is_symmetric_surface(ps[None,:],S,sp,.001)[0] and is_symmetric_surface(qt[None,:],T,tp,.001)[0]):continue
        # Local source-space correction of correspondence observations;
        # projected onto actual target skin, not a garment adjustment.
        radius=.045*height;dist=np.linalg.norm(p-ps,axis=1)
        w=np.clip(1-dist/radius,0,1);w=w*w*(3-2*w)
        affected=np.flatnonzero(w>0)
        if len(affected):
            new=out[affected]+w[affected,None]*delta
            cp,_,_,_,_=closest_surface(new,T);out[affected]=cp
        xp.append(ps);xq.append(qt)
        emit(f'Native surface feature control: source axis {a["u"]:.3f}, target {b["u"]:.3f}, local correspondence correction {np.linalg.norm(delta)*1000:.2f} mm')
    return out,np.asarray(xp).reshape(-1,3),np.asarray(xq).reshape(-1,3),src,tgt
