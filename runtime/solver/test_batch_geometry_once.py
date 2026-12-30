import numpy as np
from lobofit.batch_geometry_once import once

def test_transaction_exact_cache_reuses_only_valid_float32_payload(tmp_path):
    p=tmp_path/'cache.npz';key='verified-input';k=('model','a');calls=[];v=np.ones((5,3),np.float32)
    def solve():calls.append(1);return {k:v.copy()},{'status':'fresh'}
    a,r=once(p,key,{k:v.shape},solve);b,s=once(p,key,{k:v.shape},solve)
    assert calls==[1] and r==s
    np.testing.assert_array_equal(a[k],b[k]);assert b[k].dtype==v.dtype
    c,_=once(p,'new-input',{k:v.shape},solve);assert calls==[1,1]
    np.testing.assert_array_equal(c[k],v)

def test_corrupt_cache_is_recomputed(tmp_path):
    p=tmp_path/'cache.npz';p.write_bytes(b'bad');k=('model','a');v=np.zeros((2,3),np.float32)
    a,_=once(p,'key',{k:v.shape},lambda:({k:v},{'ok':True}))
    np.testing.assert_array_equal(a[k],v)

def test_input_index_only_reuses_same_prepared_bytes_and_actual_shared_body(tmp_path):
    from types import SimpleNamespace
    from lobofit.batch_geometry_once import input_fingerprint,read_input_index,write_input_index
    xyz=np.zeros((3,3),np.float32);faces=np.array([[0,1,2]])
    bones=SimpleNamespace(**{n:xyz.copy()for n in ('headArray','tailArray','lx_coord','ly_coord','lz_coord','bone_s')})
    body=SimpleNamespace(vertices=xyz.copy(),faces=faces,LBS_weight=np.ones((3,1),np.float32),Bones=bones,native_points={'j':xyz[0]})
    a=tmp_path/'a.glb';b=tmp_path/'b.glb';rb=tmp_path/'bodies.rbody'
    a.write_bytes(b'actual A');b.write_bytes(b'actual B');rb.write_bytes(b'actual body')
    rows=[{'source_glb':str(a),'slots':[{'source':{'rbody':str(rb)}}]},
          {'source_glb':str(b),'slots':[{'source':{'rbody':str(rb)}}]}]
    sig=input_fingerprint(body,body,rows,False)
    assert sig and sig==input_fingerprint(body,body,list(reversed(rows)),False)
    # Untrusted scheduler metadata doesn't change the actual input signature.
    assert sig==input_fingerprint(body,body,[dict(rows[0],_authored_batch_specs=[]),rows[1]],False)
    b.write_bytes(b'changed B')
    assert input_fingerprint(body,body,rows,False)!=sig
    b.write_bytes(b'actual B')
    rb.write_bytes(b'changed body')
    assert input_fingerprint(body,body,rows,False)!=sig
    rb.write_bytes(b'actual body')
    body.vertices[0,0]=.1
    assert input_fingerprint(body,body,rows,False)!=sig
    key='geometry-proof';cache=tmp_path/f'.ravafit-authored-{key}.npz';index=tmp_path/f'.ravafit-authored-input-{sig}.json'
    ka=(str(a),'a');kb=(str(b),'b');V=np.zeros((3,3),np.float32)
    once(cache,key,{ka:V.shape,kb:V.shape},lambda:({ka:V,kb:V+1},{'ok':True}))
    write_input_index(index,sig,cache)
    q,r=read_input_index(index,sig,{kb:V.shape});assert set(q)=={kb}
    np.testing.assert_array_equal(q[kb],V+1)
    assert read_input_index(index,'different-signature',{kb:V.shape}) is None
    cache.unlink()
    assert read_input_index(index,sig,{kb:V.shape}) is None
