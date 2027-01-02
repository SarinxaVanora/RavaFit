import struct,json
from pathlib import Path
import numpy as np
import pytest

from multi_primitive_glb import ProductionGLB
from glb_patch_legacy import GLBEditor
import server_core
from lobofit import outfit_weight_native as native


def fixture_glb(path,*,bad=True,body=True):
    blob=bytearray();views=[];accessors=[]
    def add(a,ct,typ,normalized=False):
        a=np.asarray(a);blob.extend(b'\0'*((-len(blob))%4));off=len(blob);raw=a.tobytes();blob.extend(raw)
        views.append(dict(buffer=0,byteOffset=off,byteLength=len(raw)))
        ac=dict(bufferView=len(views)-1,componentType=ct,count=len(a),type=typ)
        if normalized:ac['normalized']=True
        accessors.append(ac);return len(accessors)-1
    meshes=[];nodes=[dict(name='j_kosi',children=[1]),dict(name='j_asi_a_l')]
    skin=add(np.tile(np.eye(4,dtype='f4').reshape(1,16),(2,1)),5126,'MAT4')
    def mesh(v,w,material):
        i=len(meshes);V=np.array(v,'f4');W=np.tile(np.array(w,np.uint8),(len(V),1))
        J=np.tile(np.array([0,1,0,0],np.uint8),(len(V),1))
        attrs=dict(POSITION=add(V,5126,'VEC3'),NORMAL=add(np.tile([0.,0.,1.],(len(V),1)).astype('f4'),5126,'VEC3'),
                   TEXCOORD_0=add(np.array([[0,0],[1,0],[0,1]],'f4'),5126,'VEC2'),
                   JOINTS_0=add(J,5121,'VEC4'),WEIGHTS_0=add(W,5121,'VEC4',True))
        # A genuine morph target is present, and must remain unchanged.
        morph=add(np.zeros_like(V)+np.float32(.001),5126,'VEC3')
        faces=add(np.array([0,1,2],'<u2'),5123,'SCALAR')
        meshes.append(dict(name=f'mesh {i}.0',primitives=[dict(attributes=attrs,indices=faces,material=material,targets=[{'POSITION':morph}])]))
        nodes.append(dict(name=f'model {i}',mesh=i,skin=0))
    if body:mesh([[-.04,-.04,0],[.30,-.04,0],[-.04,.30,0]],[230,25,0,0],0)
    mesh([[0,.002,.005],[.12,.12,.005],[0,.12,.005]],[153,102,0,0] if bad else [230,25,0,0],1)
    js=dict(asset={'version':'2.0'},buffers=[{'byteLength':len(blob)}],bufferViews=views,accessors=accessors,
            materials=[dict(name='/mt_c0201b0001_b.mtrl'),dict(name='/mt_garment.mtrl')],meshes=meshes,nodes=nodes,
            skins=[dict(joints=[0,1],inverseBindMatrices=skin)],scenes=[{'nodes':[0,*range(2,len(nodes))]}],scene=0)
    jb=json.dumps(js,separators=(',',':')).encode();jb+=b' '*((-len(jb))%4);bb=bytes(blob);bb+=b'\0'*((-len(bb))%4)
    raw=bytearray(struct.pack('<4sII',b'glTF',2,12+8+len(jb)+8+len(bb)));raw+=struct.pack('<II',len(jb),0x4E4F534A)+jb;raw+=struct.pack('<II',len(bb),0x004E4942)+bb
    path.write_bytes(raw)


def test_real_rpc_can_weight_correct_existing_bad_motion_without_refit(tmp_path):
    import server_core
    source=tmp_path/'bad.glb';out=tmp_path/'corrected.glb';fixture_glb(source)
    original=source.read_bytes();before=ProductionGLB(source)
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out),model_slot='Chest')]})
    assert result['status']=='accepted',result
    assert result['changed_models']==[str(out)]
    assert result['report']['motion']['visible_skin_improvement']>0
    assert result['report']['motion']['final_seam_witnesses']==0
    assert source.read_bytes()==original
    # The weight-only patch preserves original JSON including material/morph
    # descriptors, and all geometry/body attributes byte-for-byte.
    after=ProductionGLB(out);assert before.js==after.js
    for n in before.mesh_names():
        np.testing.assert_array_equal(before.data(n)['V'],after.data(n)['V'])
        np.testing.assert_array_equal(before.data(n)['F'],after.data(n)['F'])
    np.testing.assert_array_equal(before.data('mesh 0.0')['W'],after.data('mesh 0.0')['W'])
    assert np.any(before.data('mesh 1.0')['W']!=after.data('mesh 1.0')['W'])


@pytest.mark.parametrize('read_only,good,body,status',[(True,False,True,'no_improvement'),(False,True,True,'no_improvement'),(False,False,False,'unavailable')])
def test_no_unproven_or_read_only_output(tmp_path,read_only,good,body,status):
    import server_core
    source=tmp_path/'source.glb';out=tmp_path/'out.glb';fixture_glb(source,bad=not good,body=body)
    before=source.read_bytes()
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out),model_slot='Chest',read_only=read_only)]})
    assert result['status']==status,result
    assert not result['changed_models'] and not out.exists()
    assert source.read_bytes()==before


def test_native_byte_patch_keeps_all_other_data_and_morph_tables(tmp_path):
    from test_native_body_graft import _write_mdl
    mdl=tmp_path/'source.mdl';glb=tmp_path/'source.glb';dest=tmp_path/'fixed.mdl'
    fixture_glb(glb,body=False)
    d=ProductionGLB(glb).data('mesh 0.0')
    _write_mdl(mdl,[dict(vcount=3,icount=3,mat=0,positions=d['V'],indices=[0,1,2])],
        ['mt_garment.mtrl'],joints=['j_kosi','j_asi_a_l'],bone_sets=[[0,1]],shapes={'shp_test':{0:[(0,1)]}})
    m=native._parse(mdl);raw=m['data'];lod=m['lods'][0];i=lod['voff'];j=lod['ioff']
    old_vertex=raw[i:j];new_vertex=bytearray()
    for n in range(3):new_vertex.extend(old_vertex[n*12:(n+1)*12]+bytes([153,102,0,0,0,1,0,0]))
    raw[i:j]=new_vertex;delta=len(new_vertex)-len(old_vertex)
    struct.pack_into('<I',raw,28,j+delta);struct.pack_into('<I',raw,40,len(new_vertex))
    struct.pack_into('<i',raw,lod['struct_off']+44,len(new_vertex));struct.pack_into('<i',raw,lod['struct_off']+56,j+delta)
    raw[m['infos'][0][0]['struct_off']+32]=20
    raw[68+8:68+13]=bytes([0,12,8,1,0]);raw[68+16:68+21]=bytes([0,16,5,2,0]);raw[68+24]=255
    mdl.write_bytes(raw);before=mdl.read_bytes();view=ProductionGLB(glb)
    model,maps,caps=native.prepare(mdl,view,view.mesh_names(),view.mesh_names())
    q=d['W'].copy();q[2]=[.8,.2]
    evidence=native.write(model,maps,view,{'mesh 0.0':q},dest)
    assert evidence['changed_native_vertices']==1 and evidence['rest_and_non_skin_bytes_preserved']
    assert mdl.read_bytes()==before
    after=dest.read_bytes();modified=np.flatnonzero(np.frombuffer(before,np.uint8)!=np.frombuffer(after,np.uint8))
    assert len(after)==len(before) and set(modified).issubset(set(range(i+52,i+60)))
    assert len(modified)>0
    # A morph-linked base vertex is not a permissible weight-only candidate.
    model,maps,_=native.prepare(mdl,view,view.mesh_names(),view.mesh_names())
    q=d['W'].copy();q[0]=[.8,.2]
    with pytest.raises(ValueError,match='morph replacement'):
        native.write(model,maps,view,{'mesh 0.0':q},tmp_path/'invalid.mdl')
    assert not (tmp_path/'invalid.mdl').exists()
    model,maps,_=native.prepare(mdl,view,view.mesh_names(),view.mesh_names())
    moved=d['V'].copy();moved[2,0]+=.001
    dest=tmp_path/'contact.mdl'
    evidence=native.write(model,maps,view,{},dest,{'mesh 0.0':moved})
    assert evidence['changed_native_positions']==1
    assert evidence['topology_and_other_bytes_preserved'] and not evidence['rest_and_non_skin_bytes_preserved']
    changed=np.flatnonzero(np.frombuffer(before,np.uint8)!=np.frombuffer(dest.read_bytes(),np.uint8))
    assert set(changed).issubset(set(range(i+40,i+52)))
    np.testing.assert_array_equal(native._position_array(native._parse(dest),0),moved.astype('f4'))
    model,maps,_=native.prepare(mdl,view,view.mesh_names(),view.mesh_names())
    moved=d['V'].copy();moved[0,2]+=.001
    with pytest.raises(ValueError,match='morph replacement position'):
        native.write(model,maps,view,{},tmp_path/'invalid-position.mdl',{'mesh 0.0':moved})



def _json_only_glb(path, doc=None):
    doc=doc if doc is not None else dict(asset={'version':'2.0'},scenes=[{'nodes':[]}],scene=0)
    encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*((-len(encoded))%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,20+len(encoded),len(encoded),0x4e4f534a)+encoded)


def test_empty_context_does_not_change_weight_result_or_original_indices(tmp_path):
    source=tmp_path/'source.glb';fixture_glb(source)
    empty=tmp_path/'empty.glb';_json_only_glb(empty)
    baseline_out=tmp_path/'baseline.glb'
    model=dict(source_glb=str(source),output_glb=str(baseline_out),model_slot='Chest')
    baseline=server_core.METHODS['correct_outfit_weights']({'models':[model]})
    assert baseline['status']=='accepted',baseline
    empty_out=tmp_path/'empty-out.glb';corrected=tmp_path/'corrected.glb'
    read_only=dict(source_glb=str(empty),output_glb=str(empty_out),model_slot='Accessory',read_only=True)
    result=server_core.METHODS['correct_outfit_weights']({'models':[read_only,dict(model,output_glb=str(corrected))],
           'body_glbs':{'Feet':str(empty)}})
    assert result['status']=='accepted',result
    assert result['models'][0]['skipped_empty'] and not result['models'][0]['changed']
    assert result['models'][1]['index']==1 and result['models'][1]['changed']
    assert result['report']['skipped_empty_exports']==[dict(index=0,model_slot='Accessory',read_only=True),dict(body_slot='Feet')]
    assert result['changed_models']==[str(corrected)]
    assert corrected.read_bytes()==baseline_out.read_bytes()
    assert not empty_out.exists()


def test_all_empty_outfit_reports_no_improvement(tmp_path):
    source=tmp_path/'empty.glb';_json_only_glb(source)
    out=tmp_path/'out.glb'
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out))]})
    assert result['status']=='no_improvement' and not out.exists()
    assert result['models'][0]['skipped_empty']


@pytest.mark.parametrize('doc',[
    dict(asset={'version':'2.0'},meshes=[dict(primitives=[dict(attributes={'POSITION':0})])]),
    dict(asset={'version':'2.0'},buffers=[dict(byteLength=36)]),
    dict(asset={'version':'2.0'},nodes=[dict(mesh=0)]),
])
def test_missing_geometry_is_not_mistaken_for_empty_context(tmp_path,doc):
    source=tmp_path/'broken.glb';_json_only_glb(source,doc)
    out=tmp_path/'out.glb'
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out),read_only=True)]})
    assert result['status']=='unavailable',result
    assert not result['models'][0].get('skipped_empty') and not out.exists()


def test_empty_mutable_export_cannot_hide_real_native_geometry(tmp_path):
    from test_native_body_graft import _write_mdl
    source=tmp_path/'empty.glb';_json_only_glb(source)
    mdl=tmp_path/'source.mdl';out=tmp_path/'out.glb';out_mdl=tmp_path/'out.mdl'
    _write_mdl(mdl,[dict(vcount=3,icount=3,mat=0,positions=[[0,0,0],[1,0,0],[0,1,0]],indices=[0,1,2])],['mt_garment.mtrl'])
    result=server_core.METHODS['correct_outfit_weights']({'models':[dict(source_glb=str(source),output_glb=str(out),source_mdl=str(mdl),output_mdl=str(out_mdl))]})
    assert result['status']=='unavailable',result
    assert not out.exists() and not out_mdl.exists()


def test_effective_native_rows_ignore_roundoff_but_preserve_real_packed_edits():
    from lobofit.outfit_weight_repair import _native_effective_changes
    original=np.array([[153/255,102/255],[153/255,102/255]],dtype=float)
    candidate=original.copy()
    candidate[0,0]+=1e-12;candidate[0,1]-=1e-12
    assert _native_effective_changes(original,candidate) is None
    candidate[1]=[152/255,103/255]
    actual=_native_effective_changes(original,candidate)
    np.testing.assert_array_equal(actual[0],original[0])
    np.testing.assert_array_equal(actual[1],candidate[1])
