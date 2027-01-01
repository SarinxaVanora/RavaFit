"""Conservative motion-aware skinning for body-supported garment vertices.

A source garment must independently demonstrate that its authored weighting
tracks the actual source skin. A target surface witness proposes only an
anatomical weight delta, preserving loose cloth and custom garment bones.
Accept a candidate only against sampled articulated target poses, not merely
an improvement to a weight-distance score.
"""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from surface_distance import closest_surface,crossed_faces
from .production_spec import excluded_anatomical_material

def _remap(data,names):
    out=np.zeros((len(data["V"]),len(names)),dtype=float)
    for i,n in enumerate(data["joint_names"]):
        if n in names:out[:,names.index(n)]=data["W"][:,i]
    return out

def native_donor_weights(weights, source_names, target_names, retired=None):
    """Project source-native influence mass into the target donor basis.

    This is only a comparison basis for sampling the target anatomy. Original
    native source weights must still be used to articulate source motion.
    The caller supplies the hierarchy-certified retirement plan; never guess
    a donor or silently renormalize a missing source joint.
    """
    weights=np.asarray(weights,dtype=float)
    if (weights.ndim!=2 or weights.shape[1]!=len(source_names)
            or len(set(source_names))!=len(source_names)
            or len(set(target_names))!=len(target_names)
            or not np.isfinite(weights).all() or np.any(weights<0)):
        raise ValueError("Invalid native weight basis")
    dest={n:i for i,n in enumerate(target_names)}
    retired=retired or {}
    out=np.zeros((len(weights),len(target_names)),dtype=float)
    for i,n in enumerate(source_names):
        j=dest.get(n if n in dest else retired.get(n))
        if j is None:
            if np.any(weights[:,i]>1e-8):
                raise ValueError(f"Unmapped active native source joint {n}")
            continue
        out[:,j]+=weights[:,i]
    if not np.allclose(out.sum(1),weights.sum(1),rtol=0,atol=1e-7):
        raise ValueError("Native source influence mass changed")
    return out


def native_pose_pairs(source_glb, source_names, target_glb, target_names, *, distal=False):
    """Match common articulation probes; each preserves its own native pivot
    and descendant column indices. Missing source or target controls do not
    manufacture a counterpart. Synthetic diagnostics, not game playback.
    """
    def key(p):
        return p[0],p[3].tobytes(),p[4].tobytes()
    source={key(p):p for p in (pose_probes(source_glb,source_names,distal=True) if distal else pose_probes(source_glb,source_names))}
    target={key(p):p for p in (pose_probes(target_glb,target_names,distal=True) if distal else pose_probes(target_glb,target_names))}
    return [(source[k],target[k]) for k in sorted(source.keys() & target.keys())]


def surface(glb,mesh_names,names,body_suppression=None):
    from .source_body_cutaway import body_faces
    vs=[];fs=[];ws=[];offset=0
    for name in mesh_names:
        d=glb.data(name)
        # Native decorative surfaces are not a skin-weight authority.
        material=d.get("material","").casefold()
        if excluded_anatomical_material(material) or any(x in material for x in ("pierc","pube","nail")):continue
        w=_remap(d,names)
        f=body_faces(body_suppression,name,d["F"]);f=f[(w.sum(1)[f]>.999).all(1)]
        if not len(f):continue
        vs.append(d["V"]);ws.append(w);fs.append(f+offset);offset+=len(w)
    if not vs:return None
    return np.vstack(vs),np.vstack(fs),np.vstack(ws)

def sample(p,body):
    v,f,w=body;tri=v[f]
    q,_,_,dist,index=closest_surface(p,tri);x=tri[index].astype(float)
    e=x[:,1]-x[:,0];j=x[:,2]-x[:,0];d=q-x[:,0]
    ee=(e*e).sum(1);jj=(j*j).sum(1);ej=(e*j).sum(1);ed=(e*d).sum(1);jd=(j*d).sum(1)
    den=np.maximum(ee*jj-ej*ej,1e-30)
    b=(jj*ed-ej*jd)/den;c=(ee*jd-ej*ed)/den
    bary=np.maximum(np.stack([1-b-c,b,c],1),0);bary/=bary.sum(1)[:,None]
    return np.einsum("ni,nij->nj",bary,w[f[index]]),dist

def candidate(orig,fit,W,src,tgt,capacity):
    sw,sd=sample(orig,src);tw,td=sample(fit,tgt)
    align=np.abs(sw-W).sum(1);delta=tw-sw
    scale=np.clip((.008-sd)/.004,0,1)*np.clip((.045-align)/.025,0,1)*np.clip((.012-td)/.006,0,1)
    # A nearest witness from an unrelated body region or another limb is
    # not a basis for reweighting. Require shared influence evidence.
    overlap=np.minimum(sw,tw).sum(1)
    scale*=np.clip((overlap-.55)/.25,0,1)
    changed=np.flatnonzero(scale>1e-4)
    out=W.copy()
    for i in changed:
        row=np.maximum(W[i]+scale[i]*delta[i],0)
        # Preserve any garment-only bone exactly; do not evict it to make
        # room for a body donor.
        fixed=(W[i]>1e-8)&(sw[i]<1e-8)&(tw[i]<1e-8)
        row[fixed]=W[i,fixed]
        donors=np.flatnonzero(~fixed)
        keep=donors[np.argsort(-row[donors],kind="stable")[:capacity-int(fixed.sum())]]
        ix=np.ones(len(row),dtype=bool);ix[keep]=False;ix[fixed]=False;row[ix]=0
        mass=row[keep].sum()
        if mass<=1e-12:continue
        row[keep]*=(1-row[fixed].sum())/mass
        # Keep only weight changes larger than one native weight quantum.
        if np.abs(W[i]-row).sum()>2/255:
            # Audit the same 8-bit influence total the native MDL encodes.
            scaled=row*255;whole=np.floor(scaled).astype(int)
            remainder=255-int(whole.sum())
            if remainder>0:
                order=np.argsort(-(scaled-whole),kind="stable")[:remainder]
                whole[order]+=1
            out[i]=whole/255.
    return out

def pose_probes(glb,names,*,distal=False):
    """Single-joint, descendant-coherent diagnostic sweeps (not game playback)."""
    skin=glb.js["skins"][0];nodes=glb.js["nodes"]
    jnames=[nodes[i]["name"] for i in skin["joints"]]
    mats=np.linalg.inv(glb.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1,4,4).transpose(0,2,1))
    pivots={n:m[:3,3] for n,m in zip(jnames,mats)}
    by_name={n["name"]:i for i,n in enumerate(nodes) if "name" in n}
    def children(i):
        out={i}
        for j in nodes[i].get("children",[]):out.update(children(j))
        return out
    # Moderate hip/knee flexion, ankle motion and upper-body bends. Both
    # directions avoid fitting a specific authored motion or clothing item.
    probes=[]
    articulations=[("j_asi_a",0,(-35,35)),("j_asi_a",2,(-20,20)),
                   ("j_asi_b",0,(-45,45)),("j_asi_d",0,(-20,20)),
                   ("j_ude_a",2,(-30,30)),("j_ude_b",0,(-45,45)),
                   ("j_sako",2,(-15,15)),("j_mune",0,(-12,12)),
                   ("j_sebo_b",0,(-25,25)),("j_sebo_c",1,(-25,25))]
    # Final whole-outfit qualification also exercises actual wrist, finger
    # and toe controls wherever present in both native rigs. These are not
    # new local geometry/weight objectives or race-specific rules.
    if distal:articulations.extend([("j_te",0,(-25,25)),("j_te",2,(-20,20)),
                                   ("j_naka_a",0,(-25,25)),("j_oya_a",2,(-20,20)),
                                   ("j_asi_e",0,(-15,15)),("j_mune",1,(-12,12)),
                                   ("j_mune",2,(-12,12)),("j_ude_a",1,(-25,25)),
                                   ("j_ude_b",1,(-20,20))])
    for base,axis,angles in articulations:
        for side in (("",) if base.startswith("j_sebo") else ("_l","_r")):
            n=base+side
            if n not in pivots or n not in by_name:continue
            descendant=children(by_name[n])
            cols=[i for i,name in enumerate(names) if by_name.get(name) in descendant]
            if not cols:continue
            for angle in angles:
                vec=np.zeros(3);vec[axis]=np.deg2rad(angle)
                probes.append((n,pivots[n],cols,Rotation.from_rotvec(vec).as_matrix(),np.zeros(3)))
    # Soft-tissue skeletal controls can translate or scale, not only rotate.
    # Exercise both directions at modest magnitudes wherever those body
    # controls exist; these are synthetic stress poses, not game animations.
    for n in names:
        standard=(n.startswith(("j_mune_","iv_kyokin_phys_","iv_shiri_","iv_daitai_phys_")) or n=="iv_fukubu_phys")
        extended=distal and (n.startswith(("iv_c_mune_","ya_daitai_phys_","ya_shiri_phys_")) or n=="ya_fukubu_phys")
        if not (standard or extended):continue
        if n not in pivots or n not in by_name:continue
        descendant=children(by_name[n])
        cols=[i for i,name in enumerate(names) if by_name.get(name) in descendant]
        if not cols:continue
        for axis in range(3):
            for amount in (-.006,.006):
                offset=np.zeros(3);offset[axis]=amount
                probes.append((n,pivots[n],cols,np.eye(3),offset))
        for scale in (.94,1.06):
            probes.append((n,pivots[n],cols,np.eye(3)*scale,np.zeros(3)))
        if distal and n.startswith(("iv_c_mune_","iv_kyokin_phys_")):
            for axis in (1,2):
                for angle in (-12,12):
                    vec=np.zeros(3);vec[axis]=np.deg2rad(angle)
                    probes.append((n,pivots[n],cols,Rotation.from_rotvec(vec).as_matrix(),np.zeros(3)))
    return probes

def posed(v,w,pivot,cols,R,offset=None):
    mass=w[:,cols].sum(1)[:,None]
    return v+mass*((v-pivot)@R.T+pivot-v+(0 if offset is None else offset))

def audit_fit(orig,positions,skinning,source_glb,target_glb,src_body,tgt_body,capacity,diagnostics=None,candidate_cache=None):
    names=next(iter(skinning.values()))["joint_names"]
    if any(s["joint_names"]!=names for s in skinning.values()):return {}
    probes=pose_probes(target_glb,names)
    if not probes:return {}
    tv,tf,tw=tgt_body
    proposed={}
    for name,pos in positions.items():
        d=orig.data(name);W=skinning[name]["weights"]
        sw=_remap(d,names)
        # If a separate body-joint retirement has already changed the input,
        # do not conflate that proven transfer with this optional candidate.
        if not np.allclose(sw,W,rtol=0,atol=1e-7):continue
        proposal=candidate(d["V"],pos,W,src_body,tgt_body,capacity(name))
        if candidate_cache is not None:candidate_cache[name]=proposal.copy()
        # Keep the original weights at physical part boundaries, even if
        # this invocation does not know a complementary equipment model.
        # This also prevents two independently fitted slots from tearing
        # open in animation after their spatial join has been restored.
        from .seams import boundary_edges
        boundary=np.unique(boundary_edges(d))
        if len(boundary):
            _,raw=np.unique(d["V"].astype(np.float32),axis=0,return_inverse=True)
            proposal[np.isin(raw,raw[boundary])]=W[np.isin(raw,raw[boundary])]
        if not np.array_equal(proposal,W):proposed[name]=proposal
    if not proposed:return {}
    stats={name:{"before":0,"after":0,"worse":False,"probes":0} for name in proposed}
    for bone,pivot,cols,R,offset in probes:
        if not np.any(tw[:,cols]>1e-7):continue
        body=posed(tv,tw,pivot,cols,R,offset)[tf]
        for name,weights in proposed.items():
            W=skinning[name]["weights"];p=positions[name];f=orig.data(name)["F"]
            if not np.any((weights[:,cols]-W[:,cols])!=0):continue
            a=posed(p,W,pivot,cols,R,offset)[f];b=posed(p,weights,pivot,cols,R,offset)[f]
            before=len(crossed_faces(a,body));after=len(crossed_faces(b,body))
            st=stats[name];st["before"]+=before;st["after"]+=after;st["probes"]+=1
            if after>before:st["worse"]=True
    # Whole joined garment parts are selected as one physical component.
    # Avoid a changed/unchanged boundary by requiring the same selection.
    from .seams import cross_domain_edges
    joined=cross_domain_edges({n:orig.data(n) for n in positions})
    eligible={n for n,s in stats.items() if s["probes"] and not s["worse"] and s["after"]<s["before"]}
    again=True
    while again:
        again=False
        for a,i,b,j in joined:
            aw=proposed[a][i] if a in eligible else skinning[a]["weights"][i]
            bw=proposed[b][j] if b in eligible else skinning[b]["weights"][j]
            if (a in eligible or b in eligible) and np.abs(aw-bw).sum()>2/255+1e-8:
                eligible.discard(a);eligible.discard(b);again=True
    if diagnostics is not None:diagnostics.update(stats)
    return {n:{"weights":proposed[n],"pose_audit":stats[n]} for n in eligible}


def compound_pose_pairs(source_glb,source_names,target_glb,target_names,*,extended=False):
    """Matched multi-joint diagnostic movements in each rig's own bind frame.
    These deterministic motions cover coupled arm/spine and leg/hip articulation;
    no outfit, race, game animation or user pose is embedded in the solver.
    """
    pairs=native_pose_pairs(source_glb,source_names,target_glb,target_names)
    groups={}
    for a,b in pairs:
        if np.allclose(a[4],0) and np.isclose(np.linalg.det(a[3]),1):groups.setdefault(a[0],[]).append((a,b))
    def combinations_for(actors,flip):
        selected=[]
        for n,choice in actors:
            pool=groups.get(n,[])
            if pool:selected.append(pool[(choice+flip)%len(pool)])
        return selected
    def matrices(probes,N):
        mats=np.repeat(np.eye(4)[None],N,axis=0)
        # An ancestor's bind-space motion is composed first; descendants then
        # retain their own pivots and receive their own relative rotation.
        for _,pivot,cols,R,offset in sorted(probes,key=lambda p:-len(p[2])):
            A=np.eye(4);A[:3,:3]=R;A[:3,3]=pivot-R@pivot+offset;mats[cols]=mats[cols]@A
        return mats
    actions=[
       [('j_sebo_b',0),('j_sebo_c',1),('j_sako_l',1),('j_ude_a_l',1),('j_ude_b_l',0),('j_sako_r',0),('j_ude_a_r',0),('j_ude_b_r',1)],
       [('j_sebo_b',1),('j_asi_a_l',0),('j_asi_b_l',1),('j_asi_d_l',0),('j_asi_a_r',1),('j_asi_b_r',0),('j_asi_d_r',1)],
       [('j_sebo_c',0),('j_sako_l',1),('j_ude_a_l',0),('j_ude_b_l',1),('j_asi_a_r',1),('j_asi_b_r',1)],
       [('j_sebo_c',1),('j_sako_r',0),('j_ude_a_r',1),('j_ude_b_r',0),('j_asi_a_l',0),('j_asi_b_l',0)],
       [('j_sebo_b',0),('j_asi_a_l',2),('j_asi_b_l',0),('j_asi_a_r',3),('j_asi_b_r',1),('j_ude_a_l',1),('j_ude_a_r',0)],
    ]
    # Cross-arm, twist and reach motions require rotation around multiple
    # axes; they aren't represented by the isolated elbow/flexion probes.
    from .rig import landmarks
    def anatomical_probe(glb,names,name,axis,angle):
        rest=landmarks(glb)
        if name not in rest:return None
        def descendant(j):
            while j in rest.parents:
                if j==name:return True
                j=rest.parents[j]
            return j==name
        cols=[i for i,j in enumerate(names)if descendant(j)]
        if not cols:return None
        v=np.zeros(3);v[axis]=np.deg2rad(angle)
        return (name,rest[name],cols,Rotation.from_rotvec(v).as_matrix(),np.zeros(3))
    reaches=[
        [('j_sebo_c',1,25),('j_sako_l',2,12),('j_ude_a_l',1,-55),('j_ude_b_l',2,-55),('j_sako_r',2,-12),('j_ude_a_r',1,55),('j_ude_b_r',2,55)],
        [('j_sebo_b',1,-20),('j_ude_a_l',1,-40),('j_ude_b_l',0,65),('j_ude_a_r',1,45),('j_ude_b_r',0,-65),('j_asi_a_l',1,-20),('j_asi_b_l',0,40)],
        [('j_sebo_c',1,30),('j_ude_a_l',1,-65),('j_ude_b_l',1,30),('j_ude_a_r',2,-25),('j_ude_b_r',0,45),('j_asi_a_r',1,25),('j_asi_b_r',0,40)],
    ]
    if extended:
        # Source-valid upper-body reach and lateral soft-tissue motion
        # happen together. Each rig retains its own native pivots.
        reaches.extend([
            [("j_sebo_c",1,15),("j_sako_l",2,12),("j_ude_a_l",1,-40),("j_ude_b_l",0,45),("j_mune_l",1,12),("j_mune_r",2,-12),("iv_c_mune_l",1,12),("iv_c_mune_r",2,-12)],
            [("j_sebo_b",0,12),("j_sako_r",2,-12),("j_ude_a_r",1,40),("j_ude_b_r",0,-45),("j_mune_r",1,-12),("j_mune_l",2,12),("iv_c_mune_r",1,-12),("iv_c_mune_l",2,12)],
        ])
    R=[]
    for config in reaches:
        for flip in (1,-1):
            p=[]
            for name,axis,degrees in config:
                a=anatomical_probe(source_glb,source_names,name,axis,degrees*flip);b=anatomical_probe(target_glb,target_names,name,axis,degrees*flip)
                if a is not None and b is not None:p.append((a,b))
            if len(p)>=3:R.append((('compound',matrices([a for a,_ in p],len(source_names))),('compound',matrices([b for _,b in p],len(target_names)))))
    for config in actions:
        for flip in (0,1):
            p=combinations_for(config,flip)
            if len(p)>=3:R.append((('compound',matrices([a for a,_ in p],len(source_names))),('compound',matrices([b for _,b in p],len(target_names)))))
    return R


@njit(cache=True,nogil=True)
def _blend_nonzero_native(w,mat):
    """Same ascending joint accumulation as dense einsum, omitting exact zeros."""
    out=np.zeros((len(w),mat.shape[1],mat.shape[2]),dtype=np.float64)
    for i in range(len(w)):
        for j in range(w.shape[1]):
            a=w[i,j]
            if a==0.:continue
            for x in range(mat.shape[1]):
                for y in range(mat.shape[2]):
                    out[i,x,y]+=a*mat[j,x,y]
    return out


def blend_native_matrices(w,mat):
    # Native donor weights and transform matrices are float64. Preserve
    # NumPy's original behaviour for other dtypes or non-finite matrices;
    # zero times NaN/Inf is not safe to omit.
    w=np.asarray(w);mat=np.asarray(mat)
    if (w.dtype==np.float64 and mat.dtype==np.float64 and w.ndim==2 and
        mat.ndim==3 and w.shape[1]==mat.shape[0] and np.isfinite(mat).all()):
        return _blend_nonzero_native(w,mat)
    return np.einsum('vj,jni->vni',w,mat)


def posed_native(v,w,probe):
    if probe[0]!='compound':return posed(v,w,*probe[1:])
    h=np.c_[v,np.ones(len(v))];mat=probe[1]
    return np.einsum('vni,vi->vn',blend_native_matrices(w,mat),h)[:,:3]
