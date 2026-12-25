import numpy as np
from lobofit.seams import joined_layout


def test_join_only_reversed_unique_cross_part_edges():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,0,0],[0,0,0],[0,-1,0]],dtype=np.float32)
    f=np.array([[0,1,2],[3,4,5]])
    a,b,m,n=joined_layout(v,f,[(0,3),(3,6)])
    assert n==1 and len(a)==4 and m[0]==m[4] and m[1]==m[3]
    assert np.array_equal(a[m],v)
    a,b,m,n=joined_layout(v,f[:,::-1][[0,1]],[(0,3),(3,6)])
    assert n==1
    same=np.array([[0,1,2],[4,3,5]])
    assert joined_layout(v,same,[(0,3),(3,6)])[2] is None
    v2=np.vstack([v, v[3:]])
    f2=np.vstack([f,[[6,7,8]]])
    assert joined_layout(v2,f2,[(0,3),(3,6),(6,9)])[2] is None


def test_cross_boundary_matching_and_local_relaxation():
    from lobofit.seams import cross_domain_edges,seam_groups,relax_boundary
    a=dict(V=np.array([[0,0,0],[.01,0,0],[0,.01,0]],np.float32),F=np.array([[0,1,2]]))
    b=dict(V=np.array([[.01,0,0],[0,0,0],[0,-.01,0]],np.float32),F=np.array([[0,1,2]]))
    pairs=cross_domain_edges({'a':a,'b':b})
    assert len(pairs)==2 and len(seam_groups(pairs))==2
    p=np.array([0,0,.001])
    v=relax_boundary(a,a['V'],{0:p})
    assert np.allclose(v[0],p) and 0<v[1,2]<.001

def test_batch_membership_requires_shared_work_artifact(tmp_path):
    import json
    from lobofit.batch_seams import discover_batch
    root=tmp_path
    def make(name,refs,context=None):
        folder=root/("20260101-000000-outfit-"+name);folder.mkdir()
        d={"source_glb":str(folder/"source.glb"),"output_glb":str(folder/"solved.glb"),
           "source_race_code":"0201","target_race_code":"0201","support_context":context or {},
           "target_body_glbs":refs}
        p=folder/"conversion.json";p.write_text(json.dumps(d))
        return p,d
    a,ad=make("a",{})
    shared=str(a.parent/"target-body-legs.glb");ad["target_body_glbs"]={"Legs":shared};a.write_text(json.dumps(ad))
    b,bd=make("b",{"Legs":shared})
    c,cd=make("c",{"Legs":str(root/"20260101-000000-outfit-c"/"target-body-legs.glb")})
    e,ed=make("d",{"Legs":shared},{"different":True})
    assert set(discover_batch(a,ad))=={a,b}
    assert set(discover_batch(b,bd))=={a,b}
    assert set(discover_batch(c,cd))=={c}
    assert set(discover_batch(e,ed))=={e}


def test_motion_skin_preserves_nonbody_weights():
    from lobofit.motion_skin import candidate
    v=np.array([[0,0,0],[.05,0,0],[0,.05,0]])
    f=np.array([[0,1,2]])
    sw=np.tile([.8,.2,0.],(3,1));tw=np.tile([.6,.4,0.],(3,1))
    p=np.array([[.01,.01,.001],[.02,.01,.001],[.01,.02,.03]])
    w=np.vstack(([.8,.2,0.],[0,0,1.],[.8,.2,0.]))
    proposed=candidate(p,p,w,(v,f,sw),(v,f,tw),4)
    assert np.allclose(proposed[0],[.6,.4,0],atol=1/255)
    assert np.array_equal(proposed[1:],w[1:])


def test_soft_tissue_probe_translation_and_scale_are_weighted():
    from lobofit.motion_skin import posed
    p=np.array([[1.,0,0],[1.,0,0]])
    w=np.array([[0,1.],[.5,.5]])
    out=posed(p,w,np.zeros(3),[1],np.eye(3)*1.06,np.array([.006,0,0]))
    assert np.allclose(out[:,0],[1.066,1.033])


def test_pose_clearance_local_allowance_does_not_change_rest_topology():
    from lobofit.motion_clearance import clearance_candidate
    from lobofit.motion_skin import posed
    from surface_distance import crossings
    v=np.array([[-.03,-.03,0],[.03,-.03,0],[.03,.03,0],[-.03,.03,0]],float)
    f=np.array([[0,1,2],[0,2,3]],int)
    body_w=np.tile([0.,1.],(4,1))
    body=(v,f,body_w)
    p=np.array([[-.01,-.01,.0004],[.01,-.01,.0016],[0,.01,.0016]],float)
    w=np.tile([1.,0.],(3,1));faces=np.array([[0,1,2]])
    source={"V":p.copy(),"F":faces,"W":w}
    probe=("test",np.zeros(3),[1],np.eye(3),np.array([0,0,.001]))
    shifted=posed(v,body_w,probe[1],probe[2],probe[3],probe[4])[f]
    assert len(crossings(p[faces],shifted))
    candidate,report=clearance_candidate(source,p,w,body,body,[(probe,shifted)],[np.array([],dtype=int)],np.array([],dtype=int))
    assert report and report["source_relative_after"]==0
    assert not len(crossings(candidate[faces],shifted))
    assert not len(crossings(candidate[faces],v[f]))
    assert np.max(np.linalg.norm(candidate-p,axis=1))<=.00201


def test_incremental_pose_witnesses_equal_full_queries():
    from lobofit.motion_clearance import changed_hits,changed_pairs
    from surface_distance import crossings
    body=np.array([[[-1,-1,0],[1,-1,0],[1,1,0]],[[-1,-1,0],[1,1,0],[-1,1,0]]],float)
    old=np.array([[[-.4,-.3,-.1],[-.1,-.3,.1],[-.1,.2,.1]],[[.1,.1,.1],[.4,.1,.1],[.4,.4,.1]]])
    new=old.copy();new[0,:,2]+=.3;new[1,0,2]-=.2
    known=np.unique(crossings(old,body)[:,0])
    assert np.array_equal(changed_hits(old,new,body,known),np.unique(crossings(new,body)[:,0]))
    body2=body.copy();body2[1,:,2]+=.15
    pairs=set(map(tuple,crossings(old,body).tolist()))
    assert changed_pairs(old,body,new,body2,pairs)==set(map(tuple,crossings(new,body2).tolist()))


def test_local_source_supported_weight_refinement_resolves_pose_without_moving_cloth(monkeypatch):
    import lobofit.motion_clearance as mc
    from lobofit.motion_skin import posed
    from surface_distance import crossings
    v=np.array([[-.03,-.03,0],[.03,-.03,0],[.03,.03,0],[-.03,.03,0]],float)
    f=np.array([[0,1,2],[0,2,3]],int)
    src_body=(v,f,np.tile([.8,.2],(4,1)))
    tgt_body=(v,f,np.tile([.6,.4],(4,1)))
    p=np.array([[-.01,-.01,.0005],[.01,-.01,.0016],[0,.01,.0016]],float)
    cloth={"V":p,"F":np.array([[0,1,2]]),"W":np.tile([.8,.2],(3,1)),"joint_names":["root","body"]}
    class Model:
        def __init__(self,data):self._data=data
        def mesh_names(self):return ["authored"]
        def data(self,name):return self._data
    source=Model(cloth)
    external=Model(dict(cloth,V=p+1))
    skin={"authored":{"weights":cloth["W"].copy(),"joint_names":cloth["joint_names"],"stage":{}}}
    probe=("body",np.zeros(3),[1],np.eye(3),np.array([0,0,.006]))
    monkeypatch.setattr(mc,"pose_probes",lambda *args:[probe])
    out,records=mc.refine_contact_weights(source,{"authored":p.copy()},skin,source,src_body,tgt_body,lambda n:4,[external])
    assert records["authored"]["source_relative_before"]==1
    assert records["authored"]["source_relative_after"]==0
    assert records["authored"]["no_sampled_pose_worsened"]
    posed_body=posed(v,tgt_body[2],*probe[1:])[f]
    assert not len(crossings(posed(p,out["authored"],*probe[1:])[cloth["F"]],posed_body))
    # Without independent counterpart information, protected open edges
    # retain their source weights; do not introduce a possible seam split.
    locked,_=mc.refine_contact_weights(source,{"authored":p.copy()},skin,source,src_body,tgt_body,lambda n:4)
    assert locked=={}


def test_thigh_physics_pose_probes_cover_translation_and_scaling():
    from lobofit.motion_skin import pose_probes
    class GLB:
        js={"skins":[{"joints":[0],"inverseBindMatrices":0}],"nodes":[{"name":"iv_daitai_phys_l"}]}
        def accessor(self,i):return np.eye(4,dtype=np.float32).reshape(1,16)
    probes=pose_probes(GLB(),["iv_daitai_phys_l"])
    assert len(probes)==8
    assert sum(np.any(p[4]) for p in probes)==6
    assert sum(not np.array_equal(p[3],np.eye(3)) for p in probes)==2


def test_face_only_crossings_exactly_match_full_witnesses():
    from surface_distance import crossings,crossed_faces
    a=np.array([[[-.4,-.3,-.1],[-.1,-.3,.1],[-.1,.2,.1]],[[.1,.1,0],[.4,.1,0],[.1,.2,0]],[[.2,.2,.1],[.4,.2,.1],[.2,.4,.1]]])
    b=np.array([[[-1,-1,0],[1,-1,0],[1,1,0]],[[-1,-1,0],[1,1,0],[-1,1,0]]],float)
    assert np.array_equal(crossed_faces(a,b),np.unique(crossings(a,b)[:,0]))
    assert np.array_equal(crossed_faces(b,a),np.unique(crossings(b,a)[:,0]))
    assert not len(crossed_faces(a+8,b))


def test_face_only_crossings_matches_random_and_near_contact_cases():
    from surface_distance import crossings,crossed_faces
    rng=np.random.default_rng(281)
    for shift in (0.,.1,1.,1e-11):
        a=rng.normal(size=(53,3,3))
        b=rng.normal(size=(61,3,3))+shift
        assert np.array_equal(crossed_faces(a,b),np.unique(crossings(a,b)[:,0]))
    # A transverse edge within the original predicate's point tolerance
    # must not be dropped merely because the individual AABBs separate.
    a=np.array([[[0.,0.,-1.],[0.,0.,1.],[1.,0.,1.]]])
    b=np.array([[[1e-11,-1.,0.],[1.,-1.,0.],[1e-11,1.,0.]],[[0.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]])
    assert np.array_equal(crossed_faces(a,b),np.unique(crossings(a,b)[:,0]))


def test_batch_join_shrinks_neighborhood_when_broad_relaxation_hits_another_layer():
    from lobofit.seams import cross_domain_edges,seam_groups,relax_boundary
    from lobofit.batch_seams import _choose_join,_check,_no_new_layer_contacts
    def grid(xs,ys,z):
        v=np.array([[x,y,z] for y in ys for x in xs],np.float32)
        f=[]
        for y in range(len(ys)-1):
            for x in range(len(xs)-1):
                i=y*len(xs)+x;j=i+len(xs)
                f.extend(((i,i+1,j+1),(i,j+1,j)))
        return {"V":v,"F":np.array(f)}
    ys=np.linspace(-.02,.02,5)
    left=grid(np.linspace(-.05,0,11),ys,.01)
    right=grid(np.linspace(0,.05,11),ys,.01)
    # Separate thin layers lie outside the 20 mm join neighborhood.
    # Either broad anchor authority moves the opposite side into one.
    left_obstacle=grid([-.046,-.023],[-.025,.025],.0102)
    right_obstacle=grid([.023,.046],[-.025,.025],.0138)
    sources={("left","cloth"):left,("right","cloth"):right,
             ("left","trim"):left_obstacle,("right","trim"):right_obstacle}
    fitted={k:dict(d,V=d["V"].copy()) for k,d in sources.items()}
    fitted["right","cloth"]["V"][:,2]+=.004
    pairs=[q for q in cross_domain_edges(sources) if q[0][0]!=q[2][0]]
    groups=seam_groups(pairs,sources)
    body=grid([-.2,.2],[-.2,.2],-.02)
    body=body["V"][body["F"]]
    baseline={k:d["V"] for k,d in fitted.items()}
    anchors={}
    for group in groups:
        p=np.mean([baseline[k][i] for k,i in group],axis=0)
        for k,i in group:anchors.setdefault(k,{})[i]=p
    broad={k:relax_boundary(sources[k],baseline[k],v,.04) for k,v in anchors.items()}
    assert not _no_new_layer_contacts(sources,baseline,broad)
    checked=[]
    def motion_safe(proposal):
        checked.append(proposal)
        return True
    proposed,radius=_choose_join(sources,fitted,pairs,groups,{"left":body,"right":body},body,motion_safe)
    assert radius==.02 and checked
    assert all(np.array_equal(proposed[a][i],proposed[b][j]) for a,i,b,j in pairs)
    assert all(_check(baseline[k],v,sources[k]["F"],body) for k,v in proposed.items())
    assert _no_new_layer_contacts(sources,baseline,proposed)
    rejected,radius=_choose_join(sources,fitted,pairs,groups,{"left":body,"right":body},body,lambda proposed:False)
    assert rejected is None and radius is None
