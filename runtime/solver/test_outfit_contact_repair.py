import numpy as np
from lobofit import outfit_contact_repair as repair
from multi_primitive_glb import ProductionGLB
from glb_patch_legacy import GLBEditor
from test_outfit_weight_repair import fixture_glb
import server_core


def _surface():
    return np.array([[[-.1,-.1,0],[.2,-.1,0],[-.1,.2,0]]],dtype='f4')


def _domain(v, locked=()):
    v=np.asarray(v,dtype='f4')
    w=np.tile([230/255,25/255],(len(v),1))
    return dict(V=v,Q=v,F=np.array([[0,1,2]]),WS=w,WT=w,joint_names=['j_kosi','j_asi_a_l'],fixed_rows=locked)


def test_sparse_partial_crossing_can_be_corrected_but_not_authored_buried_or_readonly():
    k=(0,'mesh 0.0');d={k:_domain([[0,0,-.001],[.025,0,.001],[0,.025,.001]])}
    q=repair.propose(d,_surface())
    assert k in q
    evidence=repair.qualify(d,q,_surface())
    assert evidence[str(k)]['crossing_faces_removed']==1
    assert q[k][0,2]>0 and np.max(np.linalg.norm(q[k]-d[k]['V'],axis=1))<.003
    assert not repair.propose(d,_surface(),read_only={0})
    assert not repair.propose({k:_domain(d[k]['V'],(0,))},_surface())
    assert not repair.propose({k:_domain([[0,0,-.002],[.025,0,-.002],[0,.025,-.002]])},_surface())


def test_rpc_contact_mode_can_apply_positions_without_requiring_weight_changes(tmp_path):
    source=tmp_path/'source.glb';out=tmp_path/'out.glb';old_out=tmp_path/'old.glb'
    fixture_glb(source,bad=False)
    ed=GLBEditor(source)
    a=ed.js['meshes'][1]['primitives'][0]['attributes']['POSITION']
    ed.write_accessor(a,np.array([[0,.002,-.001],[.025,.002,.001],[0,.027,.001]],dtype='f4'))
    ed.save(source)
    before=source.read_bytes()
    deployment=dict(models=[dict(source_glb=str(source),output_glb=str(old_out),model_slot='Chest')])
    old=server_core.METHODS['correct_outfit_weights'](deployment)
    assert old['status']=='no_improvement',old
    deployment['models'][0]['output_glb']=str(out);deployment['repair_contact']=True
    result=server_core.METHODS['correct_outfit_weights'](deployment)
    assert result['status']=='accepted',result
    assert result['report']['geometry_unchanged'] is False
    assert result['report']['motion']['final_seam_witnesses']==0
    assert result['report']['contact']
    assert before==source.read_bytes()
    a,b=ProductionGLB(source),ProductionGLB(out)
    assert a.js==b.js
    np.testing.assert_array_equal(a.data('mesh 0.0')['V'],b.data('mesh 0.0')['V'])
    np.testing.assert_array_equal(a.data('mesh 1.0')['W'],b.data('mesh 1.0')['W'])
    np.testing.assert_array_equal(a.data('mesh 1.0')['F'],b.data('mesh 1.0')['F'])
    assert b.data('mesh 1.0')['V'][0,2]>0


def test_native_verified_model_bounds_expand_only_when_needed():
    import struct
    from lobofit import outfit_weight_native as native
    data=bytearray(152);struct.pack_into('<f',data,4,2.)
    for offset in (24,56):
        struct.pack_into('<8f',data,offset,0.,0.,0.,1.,1.,1.,1.,1.)
    model=dict(data=data,bone_set_end=16,model_data_offset=8,
        model_data=dict(FurnitureBBoxCount=0,BoneCount=0,Radius=2.,ShapeCount=0,ShapePartCount=0,ShapeDataCount=0),
        lods=[dict(voff=152)],infos=[[]])
    before=bytes(data);allowed=np.zeros(len(data),bool)
    native._expand_model_bounds(model,np.array([[0,0,0],[1,1,1]],dtype='f4'),np.array([[.4,1.001,.3]],dtype='f4'),allowed)
    after=bytes(data);diff=np.frombuffer(before,np.uint8)!=np.frombuffer(after,np.uint8)
    assert diff.any() and not np.any(diff&~allowed)
    assert set(np.flatnonzero(diff)).issubset(set(range(44,48))|set(range(76,80)))
    assert struct.unpack_from('<f',data,44)[0]>1
    assert struct.unpack_from('<f',data,76)[0]>1
    assert bytes(data[88:])==before[88:]


def test_contact_only_fallback_does_not_publish_rejected_weights(tmp_path,monkeypatch):
    from lobofit import outfit_weight_repair as entry
    source=tmp_path/'source.glb';out=tmp_path/'out.glb'
    fixture_glb(source,bad=False)
    ed=GLBEditor(source)
    a=ed.js['meshes'][1]['primitives'][0]['attributes']['POSITION']
    ed.write_accessor(a,np.array([[0,.002,-.001],[.025,.002,.001],[0,.027,.001]],dtype='f4'));ed.save(source)
    calls=[]
    real_guard=entry.guard
    def weight_attempt(domains,*args,**kwargs):
        k=next(iter(domains));w=domains[k]['WT'].copy()
        w[0]=[153/255,102/255]
        return {k:w},{}
    monkeypatch.setattr(entry,'_propose',weight_attempt)
    monkeypatch.setattr(entry,'_localize',lambda domains,proposed,*a,**kw:proposed)
    def guard(domains,proposed,*args,**kw):
        if kw.get('audit_only'):
            kw['witness_sink']([],[],[(0,0,0)])
            return {},dict(status='native_motion_inspected')
        calls.append((bool(proposed),kw.get('position_proposed') is not None))
        if proposed and kw.get('position_proposed'):
            return {},dict(status='visible_regression_not_qualified')
        return real_guard(domains,proposed,*args,**kw)
    monkeypatch.setattr(entry,'guard',guard)
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out),model_slot='Chest')],'repair_contact':True})
    assert calls==[(True,True),(False,True)]
    assert result['status']=='accepted',result
    assert result['report']['geometry_unchanged'] is False
    np.testing.assert_array_equal(ProductionGLB(source).data('mesh 1.0')['W'],ProductionGLB(out).data('mesh 1.0')['W'])


def test_native_split_variants_are_atomic_but_other_contact_components_are_independent():
    a=(0,'mesh 1.0');b=(0,'mesh 1.1');c=(1,'mesh 1.0')
    ad=_domain([[0,0,-.001],[.025,0,.001],[0,.025,.001]])
    bd={**ad,'V':ad['V'].copy()}
    cd=_domain([[.03,.03,-.001],[.055,.03,.001],[.03,.055,.001]])
    domains={a:ad,b:bd,c:cd}
    q={k:d['V'].copy()+np.array([0,0,.001],dtype='f4') for k,d in domains.items()}
    parts=repair.components(domains,q)
    assert {frozenset(p) for p in parts}=={frozenset((a,b)),frozenset((c,))}
