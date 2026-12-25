"""Conservative motion-aware skinning for body-supported garment vertices.

A source garment must independently demonstrate that its authored weighting
tracks the actual source skin. A target surface witness proposes only an
anatomical weight delta, preserving loose cloth and custom garment bones.
Accept a candidate only against sampled articulated target poses, not merely
an improvement to a weight-distance score.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from surface_distance import closest_surface,crossed_faces

def _remap(data,names):
    out=np.zeros((len(data["V"]),len(names)),dtype=float)
    for i,n in enumerate(data["joint_names"]):
        if n in names:out[:,names.index(n)]=data["W"][:,i]
    return out

def surface(glb,mesh_names,names):
    vs=[];fs=[];ws=[];offset=0
    for name in mesh_names:
        d=glb.data(name)
        # Native decorative surfaces are not a skin-weight authority.
        material=d.get("material","").casefold()
        if any(x in material for x in ("pierc","pube","nail")):continue
        w=_remap(d,names)
        f=d["F"];f=f[(w.sum(1)[f]>.999).all(1)]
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

def pose_probes(glb,names):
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
    for base,axis,angles in (("j_asi_a",0,(-35,35)),("j_asi_a",2,(-20,20)),
                             ("j_asi_b",0,(-45,45)),("j_asi_d",0,(-20,20)),
                             ("j_ude_a",2,(-30,30)),("j_ude_b",0,(-45,45)),
                             ("j_sako",2,(-15,15)),("j_mune",0,(-12,12)),
                             ("j_sebo_b",0,(-25,25)),("j_sebo_c",1,(-25,25))):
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
        if not (n.startswith("j_mune_") or n.startswith("iv_kyokin_phys_") or n.startswith("iv_shiri_") or n.startswith("iv_daitai_phys_") or n=="iv_fukubu_phys"):continue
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
