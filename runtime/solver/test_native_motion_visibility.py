import numpy as np
from lobofit.native_motion_visibility import _source_visible,_view

def test_source_visibility_maps_same_authored_triangle_identity():
    t=np.array([[[-.1,0.,0.],[.1,0.,0.],[0.,.2,0.]]])
    ids,xy,d=_view(t,0.,64)
    py,px=np.where(ids==0);assert len(px)
    faces=np.zeros(len(px),int)
    assert _source_visible(faces,py,px,xy,xy,ids,64).all()

def test_source_hidden_face_is_not_a_visible_regression():
    t=np.array([[[-.1,0.,0.],[.1,0.,0.],[0.,.2,0.]],
                [[-.1,0.,.02],[.1,0.,.02],[0.,.2,.02]]])
    ids,xy,d=_view(t,0.,64);py,px=np.where(ids==1);assert len(px)
    faces=np.zeros(len(px),int)
    assert not _source_visible(faces,py,px,xy,xy,ids,64).any()

def test_visible_patch_moving_to_adjacent_faces_is_not_a_regression():
    from lobofit.native_motion_visibility import source_region_pixel_delta
    regions=np.array([0,0,1])
    before={0:20,2:1};after={1:8,2:5}
    assert source_region_pixel_delta(before,after,regions)=={0:-12,1:4}

def test_whole_anatomy_batched_witnesses_equal_independent_queries():
    from lobofit.native_motion_visibility import crossed_domains
    from surface_distance import crossed_faces
    skin=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    a=np.array([[[.2,.2,-1.],[.2,.2,1.],[.4,.2,1.]],[[2.,2.,-1.],[2.,2.,1.],[2.4,2.,1.]]])
    b=a[::-1].copy();x=('a','one');y=('b','two')
    assert crossed_domains({x:a,y:b},{'a':skin,'b':skin},[x,y])=={x:set(crossed_faces(a,skin).tolist()),y:set(crossed_faces(b,skin).tolist())}

def test_strict_visibility_ignores_only_adjacent_single_pixel_redistribution():
    from lobofit.native_motion_visibility import neighbouring_pixel_redistribution
    vox=np.array([[0,0,0],[1,0,0],[5,0,0]]);lookup={tuple(x):i for i,x in enumerate(vox)}
    assert neighbouring_pixel_redistribution(0,{0:1,1:-1},vox,lookup)
    assert not neighbouring_pixel_redistribution(0,{0:1,2:-1},vox,lookup)
    assert not neighbouring_pixel_redistribution(0,{0:2,1:-3},vox,lookup)

def test_actual_motion_guard_cache_uses_pose_value_keys(monkeypatch):
    from lobofit import native_motion_visibility as mv
    monkeypatch.setattr(mv,'representative_probes',lambda *a:[0])
    V=np.array([[0.,0.,-.001],[.1,0.,.002],[0.,.1,.002]],np.float32);F=np.array([[0,1,2]])
    skin_v=np.array([[0.,0.,0.],[.12,0.,0.],[0.,.12,0.]],np.float32)
    W=np.tile([0.,1.],(3,1));changed=W.copy();changed[0]=[1.,0.]
    key=('m','mesh');d={key:dict(V=V,Q=V.copy(),F=F,WS=W.copy(),WT=W.copy(),joint_names=['j0','j1'])}
    skin=(skin_v,F,W.copy());source={'m':skin};target={'m':skin}
    a=('j0',np.zeros(3),[0],np.eye(3),np.zeros(3));b=('j0',np.zeros(3),[0],np.eye(3),np.array([0.,0.,.004]));poses=[(a,b)]
    cache={};q,r=mv.guard(d,{key:changed},poses,source,target,source,target,None,lambda _:2,size=32,max_rounds=1,shared_context=cache)
    q2,r2=mv.guard(d,{key:changed},poses,source,target,source,target,None,lambda _:2,size=32,max_rounds=1,shared_context=cache)
    assert r==r2 and set(q)==set(q2)
    assert all(np.array_equal(q[k],q2[k])for k in q)

def test_native_domain_broad_phase_preserves_crossing_witnesses():
    from lobofit.native_motion_visibility import domain_bounds,possible_crossing
    from surface_distance import crossings
    a=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    b=np.array([[[.2,.2,-1.],[.2,.2,1.],[.4,.2,1.]]])
    c=b+3
    d={'a':a,'b':b,'c':c,'empty':np.empty((0,3,3))}
    box=domain_bounds(d)
    for k in d:
        for j in d:
            if not possible_crossing(box,k,j):assert not len(crossings(d[k],d[j]))

def test_geometry_motion_guard_checks_pose_without_changing_native_weights(monkeypatch):
    from lobofit import native_motion_visibility as mv
    monkeypatch.setattr(mv,'representative_probes',lambda *a:[0])
    source=np.array([[0.,0.,.01],[.1,0.,.01],[0.,.1,.01]],dtype=np.float32)
    before=source.copy();before[0,2]=-.01
    candidate=source.copy();f=np.array([[0,1,2]])
    skinv=np.array([[-.02,-.02,0.],[.15,-.02,0.],[-.02,.15,0.]],np.float32)
    W=np.ones((3,1));key=('m','mesh')
    d={key:dict(V=source,Q=before,F=f,WS=W.copy(),WT=W.copy(),joint_names=['j'])}
    body={'m':(skinv,f,W.copy())}
    a=('j',np.zeros(3),[0],np.eye(3),np.zeros(3))
    q,r=mv.guard(d,{},[(a,a)],body,body,body,body,None,lambda _:1,size=128,
                 strict=True,position_proposed={key:candidate})
    assert r['status']=='accepted' and r['visible_skin_improvement']>0
    np.testing.assert_array_equal(q[key],candidate)
    np.testing.assert_array_equal(d[key]['WT'],W)
    np.testing.assert_array_equal(d[key]['Q'],before)

def test_reuses_exact_preceding_weight_field_across_native_stages(monkeypatch):
    from lobofit import native_motion_visibility as mv
    V=np.array([[0.,0.,-.001],[.1,0.,.002],[0.,.1,.002]],np.float32);F=np.array([[0,1,2]])
    skin_v=np.array([[0.,0.,0.],[.12,0.,0.],[0.,.12,0.]],np.float32)
    W=np.tile([0.,1.],(3,1));changed=W.copy();changed[0]=[1.,0.]
    key=('m','mesh');d={key:dict(V=V,Q=V.copy(),F=F,WS=W.copy(),WT=W.copy(),joint_names=['j0','j1'])}
    body={'m':(skin_v,F,W.copy())};a=('j0',np.zeros(3),[0],np.eye(3),np.zeros(3));b=('j0',np.zeros(3),[0],np.eye(3),np.array([0.,0.,.004]));poses=[(a,b)]
    cache={};mv.guard(d,{key:changed},poses,body,body,body,body,None,lambda _:2,size=32,max_rounds=1,shared_context=cache,selected_probes=[0],witness_sink=lambda *args:None)
    assert 0 in cache['target_frames']
    stage={key:dict(d[key],WT=changed)}
    reports=[];calls=[];original=mv.crossed_domains
    def counted(*a,**kw):calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(mv,'crossed_domains',counted)
    for reuse in (True,False):
        if not reuse:cache.pop('target_frames',None)
        start=len(calls);q,r=mv.guard(stage,{key:W},poses,body,body,body,body,None,lambda _:2,size=32,max_rounds=1,shared_context=cache,selected_probes=[0],witness_sink=lambda *args:None)
        reports.append((q,r,len(calls)-start))
    assert reports[0][1]==reports[1][1]
    assert reports[0][2]<reports[1][2]
    assert set(reports[0][0])==set(reports[1][0])
    assert all(np.array_equal(reports[0][0][k],reports[1][0][k])for k in reports[0][0])


def test_original_crossing_face_does_not_exempt_new_visible_occlusion(monkeypatch):
    from lobofit import native_motion_visibility as mv
    from surface_distance import crossed_faces
    source=np.array([[-.05,-.05,-.01],[.1,-.05,.02],[-.05,.1,.02]],np.float32)
    before=source.copy();before[0,2]=-.045
    F=np.array([[0,1,2]]);W=np.ones((3,1));key=('m','mesh')
    skin=np.array([[-.1,-.1,0.],[.2,-.1,0.],[-.1,.2,0.]],np.float32)
    data={key:dict(V=source,Q=before,F=F,WS=W.copy(),WT=W.copy(),joint_names=['j'])};body={'m':(skin,F,W.copy())}
    assert list(crossed_faces(source[F],skin[F]))==[0] and list(crossed_faces(before[F],skin[F]))==[0]
    a=('j',np.zeros(3),[0],np.eye(3),np.zeros(3));poses=[(a,a)]
    q,r=mv.guard(data,{},poses,body,body,body,body,None,lambda _:1,size=128,
                 selected_probes=[0],strict=True,position_proposed={key:source})
    assert r['status']=='accepted' and r['visible_skin_improvement']>0
    assert r['remaining_visible_skin_samples']==0
    np.testing.assert_array_equal(q[key],source)


def test_sparse_native_compound_pose_is_exact_dense_einsum():
    from lobofit.motion_skin import posed_native,blend_native_matrices
    rng=np.random.default_rng(271)
    v=rng.normal(size=(1132,3)).astype('f4')
    w=np.zeros((len(v),172),dtype='f8')
    for i in range(len(w)):
        cols=rng.choice(w.shape[1],1+i%8,replace=False)
        w[i,cols]=rng.random(len(cols));w[i]/=w[i].sum()
    mat=rng.normal(size=(172,4,4))
    expected=np.einsum('vj,jni->vni',w,mat)
    assert np.array_equal(blend_native_matrices(w,mat),expected)
    assert np.array_equal(posed_native(v,w,('compound',mat)),np.einsum('vni,vi->vn',expected,np.c_[v,np.ones(len(v))])[:,:3])

def test_quick_rest_repair_reuses_exact_source_and_baseline_across_retries(monkeypatch):
    """Reuse immutable rest images/baseline, never a modified candidate's image."""
    from lobofit import native_motion_visibility as mv
    source=np.array([[-.05,-.05,-.004],[.1,-.05,.02],[-.05,.1,.02]],np.float32)
    candidate=source.copy();candidate[0,2]=.0003
    f=np.array([[0,1,2]]);w=np.ones((3,1));key=('m','mesh')
    domains={key:dict(V=source,Q=source.copy(),F=f,WS=w,WT=w,joint_names=['j'])}
    skin=np.array([[-.1,-.1,0.],[.2,-.1,0.],[-.1,.2,0.]],np.float32)
    body={'m':(skin,f,w.copy())}
    pose=('j',np.zeros(3),[0],np.eye(3),np.zeros(3))
    move=('j',np.zeros(3),[0],np.eye(3),np.array([0.,.025,0.]))
    poses=[(pose,pose),(move,move)]
    kw=dict(size=64,max_rounds=1,strict=True,selected_probes=[0,1],source_visibility_at_rest=True)
    context={};calls=[];real=mv.crossed_domains
    def counted(*args):calls.append(1);return real(*args)
    monkeypatch.setattr(mv,'crossed_domains',counted)
    def run(cache, fixed=False, target=None):
        return mv.guard(domains,{},poses,body,body if target is None else target,body,body,None,lambda _:1,
            shared_context=cache,position_proposed={key:candidate},allow_neutral_motion=True,contact_raster_margin=fixed,**kw)
    q,r=run(context)
    rest=context['repair_rest_frames']
    assert set(rest)==set(range(0,360,60))
    assert set(context['repair_baselines'])=={0,1}
    calls.clear();q2,r2=run(context,True);reused=len(calls)
    assert context['repair_rest_frames'] is rest
    calls.clear();q3,r3=run({},True);fresh=len(calls)
    assert r2==r3 and reused<fresh
    assert set(q2)==set(q3)
    for k in q2:np.testing.assert_array_equal(q2[k],q3[k])
    # Reference uses separate mappings so the exact-repair fast path cannot
    # trigger. Keep the same meshes and probes; output and report must agree.
    q4,r4=run({},False,dict(body))
    assert r==r4 and set(q)==set(q4)
    for k in q:np.testing.assert_array_equal(q[k],q4[k])


def test_fixed_original_camera_projection_is_bit_identical():
    from lobofit import native_motion_visibility as mv
    rng=np.random.default_rng(381)
    for dtype in (np.float32,np.float64):
        t=rng.normal(size=(101,3,3)).astype(dtype)
        for angle in range(0,360,60):
            xy,d,frame=mv._projection(t,angle,64)
            xy2,d2,_=mv._projection(t,angle,64,frame=frame)
            np.testing.assert_array_equal(xy,xy2)
            np.testing.assert_array_equal(d,d2)
            np.testing.assert_array_equal(mv.raster(xy,t@d,64,64),mv.raster(xy2,t@d2,64,64))


def test_changed_pose_face_queries_equal_complete_native_crossing_sets():
    from lobofit import native_motion_visibility as mv
    from surface_distance import crossings,crossed_faces
    rng=np.random.default_rng(16328);k=('m','one');j=('m','two')
    for iteration in range(20):
        a=rng.normal(size=(31,3,3));b=rng.normal(size=(37,3,3));skin=rng.normal(size=(39,3,3))
        a[0]=a[0,0]
        aa=a.copy();bb=b.copy()
        aa[1:4]+=rng.normal(size=(3,1,3))*.1
        if iteration%2:bb[4:7]+=rng.normal(size=(3,1,3))*.1
        if iteration%3==0:aa[0]+=.01
        old_pairs=set(map(tuple,crossings(a,b,stable_order=False)))
        new_pairs=set(map(tuple,crossings(aa,bb,stable_order=False)))
        assert mv.refresh_layer_crossings(aa,bb,a,b,old_pairs)==new_pairs
        old={k:set(crossed_faces(a,skin)),j:set(crossed_faces(b,skin))}
        new={k:set(crossed_faces(aa,skin)),j:set(crossed_faces(bb,skin))}
        assert mv.refresh_body_crossings({k:aa,j:bb},{k:a,j:b},{'m':skin},[k,j],old)==new


def test_projection_scalar_channels_preserve_original_pixels_and_camera():
    from lobofit import native_motion_visibility as mv
    def original(t,angle,size,frame=None):
        if frame is None:
            th=np.deg2rad(angle);right=np.array([np.cos(th),0,np.sin(th)]);d=np.array([-np.sin(th),0,np.cos(th)])
            xy=np.stack([t@right,t[:,:,1]],2);center=(xy.min((0,1))+xy.max((0,1)))/2
            scale=min(size*.93/max(np.ptp(xy[:,:,0]),1e-9),size*.93/max(np.ptp(xy[:,:,1]),1e-9))
            frame=(right,d,center,scale)
        else:
            right,d,center,scale=frame;xy=np.stack([t@right,t[:,:,1]],2)
        xy=(xy-center)*scale;xy[:,:,0]+=size/2;xy[:,:,1]=size/2-xy[:,:,1]
        return xy,d,frame
    rng=np.random.default_rng(709192)
    samples=[
        rng.normal(size=(301,3,3)),
        rng.normal(size=(1,3,3)),
        np.zeros((2,3,3)),
        np.array([[[-.2,0.,0.],[0.,0.,0.],[.2,0.,0.]]]),
        np.array([[[0.,-0.,0.],[-0.,0.,-0.],[0.,-0.,0.]]]),
        np.array([[[0.,0.,0.],[.2,.2,0.],[.2,0.,0.]],[[0.,0.,0.],[.2,.2,0.],[.2,0.,0.]]]),
        rng.normal(size=(32,3,3))*1e-15,
    ]
    def bits(a,b):
        a,b=np.asarray(a),np.asarray(b)
        assert a.dtype==b.dtype and a.shape==b.shape
        assert a.tobytes()==b.tobytes()
    for sample in samples:
        for dtype in (np.float32,np.float64):
            t=sample.astype(dtype)
            for angle in (0,1,60,90,120,180,240,270,300):
                for camera in (None,original(t,angle,64)[2]):
                    xy,d,frame=original(t,angle,64,camera)
                    q,e,other=mv._projection(t,angle,64,camera)
                    bits(xy,q);bits(d,e)
                    for a,b in zip(frame,other):bits(a,b)
                    np.testing.assert_array_equal(mv.raster(xy,t@d,64,64),mv.raster(q,t@e,64,64))
