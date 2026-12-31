"""Synthetic, SFW cross-race runtime acceptance. Never creates a game mod.

Uses public source/target body references and actual IVCS2 Lalafell rest
transforms with the reported optional controls absent in the stress rig.
"""
import argparse, json, os, struct, sys, subprocess, tempfile, zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for key in ("runtime","catalogue","rig","skeletons"):
    p.add_argument("--"+key,type=Path,required=True)
a=p.parse_args();runtime=a.runtime.resolve();catalogue=a.catalogue.resolve()
sys.path[:0]=[str(runtime/"solver"),str(runtime/"rbody"),str(runtime/"b14_frozen"/"scripts")]
import numpy as np
from scipy.spatial.transform import Rotation
from lobofit.sklb import _decode
from glb_patch_legacy import GLBEditor
from rbody_v3_loader import get_cached_rbody
from multi_primitive_glb import ProductionGLB
temp=tempfile.TemporaryDirectory(prefix="race-proxy-smoke-")
root=Path(temp.name)
with zipfile.ZipFile(a.skeletons) as z:
    variants=json.loads(z.read("catalogue.json"))["Variants"]
    ivcs=next(v for v in variants if v["Package"].startswith("Illusio Vitae Custom Skeletons V2_3"))
    actual=z.read(ivcs["RaceHashes"]["1201"]+".sklb")
names,parents,pose=_decode(actual,"1201")
world=np.repeat(np.eye(4)[None],len(names),axis=0)
world[:,:3,:3]=Rotation.from_quat(pose[:,4:8]).as_matrix()*pose[:,None,8:11];world[:,:3,3]=pose[:,:3]
world[0]=np.eye(4)
for i in range(1,len(parents)):world[i]=world[parents[i]]@world[i]
# Stress the exact logged missing-control set using real Lalafell rest matrices.
# The selected in-game vanilla target was unavailable in the provided work zip.
logged={'iv_c_mune_l','iv_c_mune_r','iv_daitai_phys_l','iv_daitai_phys_r','iv_nitoukin_l','iv_nitoukin_r','iv_shiri_l','iv_shiri_r','ya_daitai_phys_l','ya_daitai_phys_r','ya_shiri_phys_l','ya_shiri_phys_r'}
keep=[i for i,n in enumerate(names) if n not in logged];index={i:j for j,i in enumerate(keep)}
nodes=[]
for i in keep:
 p=parents[i]
 while p>=0 and p not in index:p=parents[p]
 local=world[i] if p<0 else np.linalg.inv(world[p])@world[i]
 nodes.append({'name':names[i],'matrix':local.T.flatten().tolist()})
 if p>=0:nodes[index[p]].setdefault('children',[]).append(index[i])
raw=np.linalg.inv(world[keep]).transpose(0,2,1).astype('<f4').tobytes()
js={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':nodes,'skins':[{'joints':list(range(len(nodes))),'inverseBindMatrices':0}],'buffers':[{'byteLength':len(raw)}],'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':len(raw)}],'accessors':[{'bufferView':0,'componentType':5126,'count':len(nodes),'type':'MAT4'}]}
b=json.dumps(js).encode();b+=b' '*((-len(b))%4);p=root/'target-stress.glb'
p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(b)+8+len(raw))+struct.pack('<II',len(b),0x4e4f534a)+b+struct.pack('<II',len(raw),0x004e4942)+raw)
lib=get_cached_rbody(catalogue);body=lib.reference('yab','Chest','Medium','0201')
V,F=body['V'],body['F'];tri=V[F];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(normal,axis=1);normal/=np.maximum(area[:,None],1e-12)
bone='iv_nitoukin_l'
mass=body['W'][F,body['joint_names'].index(bone)].mean(1) if bone in body['joint_names'] else np.zeros(len(F))
# A tiny neutral sleeve patch on the arm; source shape and weights come
# from untouched public body geometry, not a previous fitted garment.
chosen=int(np.argmax(np.where(area>1e-6,mass,-1)));idx=F[chosen]
v=V[idx]+normal[chosen]*.025
ed=GLBEditor(a.rig);skin=ed.js['skins'][0];nodes=ed.js['nodes'];names=[nodes[i]['name'] for i in skin['joints']]
dense=np.zeros((3,len(names)),float)
for i,n in enumerate(body['joint_names']):
 if n in names:dense[:,names.index(n)]=body['W'][idx,i]
j=np.argsort(-dense,axis=1)[:,:4];w=np.take_along_axis(dense,j,axis=1);w/=w.sum(1,keepdims=True)
# This is a synthetic test patch, not a production garment. Some native
# catalogue bodies have no positive weight on this optional physics control;
# explicitly author its influence for the regression instead of relying on
# incidental catalogue weights that can vary by platform or body.
if not np.any((j==names.index(bone))&(w>0)):
    j[:,0]=names.index(bone);w[:,0]=.6
    j[:,1]=names.index('j_ude_a_l');w[:,1]=.4
    j[:,2:]=0;w[:,2:]=0
assert np.any((j==names.index(bone))&(w>0))
def add(values,typ,component):
 values=np.ascontiguousarray(values);ed.bin.extend(b'\0'*((-len(ed.bin))%4));off=len(ed.bin);ed.bin.extend(values.tobytes());ed.js['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=values.nbytes));row=dict(bufferView=len(ed.js['bufferViews'])-1,componentType=component,count=len(values),type=typ)
 if typ=='VEC3':row.update(min=values.min(0).tolist(),max=values.max(0).tolist())
 ed.js['accessors'].append(row);return len(ed.js['accessors'])-1
attrs=dict(POSITION=add(v.astype('float32'),'VEC3',5126),NORMAL=add(np.tile(normal[chosen],(3,1)).astype('float32'),'VEC3',5126),TEXCOORD_0=add(np.array([[0.,0.],[1.,0.],[0.,1.]],'float32'),'VEC2',5126),JOINTS_0=add(j.astype('uint16'),'VEC4',5123),WEIGHTS_0=add(w.astype('float32'),'VEC4',5126))
roots=[i for i in ed.js['scenes'][0]['nodes'] if 'mesh' not in nodes[i]]
for node in nodes:node.pop('mesh',None);node.pop('skin',None)
ed.js['materials']=[dict(name='synthetic-sleeve')]
ed.js['meshes']=[dict(name='mesh 1.0',primitives=[dict(attributes=attrs,indices=add(np.array([0,1,2],'uint32'),'SCALAR',5125),material=0)])]
ed.js['skins']=[skin];nodes.append(dict(name='mesh 1.0',mesh=0,skin=0))
ed.js['scenes'][0]['nodes']=roots+[len(nodes)-1];ed.js['buffers'][0]['byteLength']=len(ed.bin)
rest=root/'neutral-source.glb';proxy=root/'neutral-proxy.glb';out=root/'neutral-output.glb';ed.save(rest)
server=runtime/'solver'/'server.py'
source_sel=dict(rbody=str(catalogue),body='yab',variant='Medium',slot='Chest',race_code='0201',support_surface='body')
def rpc(method,payload):
 proc=subprocess.run([sys.executable,*(['-I'] if os.name=='nt' else []),'-u',str(server)],input=json.dumps(dict(id=1,method=method,payload=payload))+'\n',stdout=subprocess.PIPE,text=True,timeout=900,check=True)
 assert len(proc.stdout.splitlines()) == 1, repr(proc.stdout[:2000])
 response=json.loads(proc.stdout);(root/(method+'.json')).write_text(json.dumps(response,indent=2));assert response['ok'],response;return response
r=rpc('prepare_race_proxy',dict(source_rest_glb=str(rest),target_rig_glb=str(root/'target-stress.glb'),output_glb=str(proxy),missing_bones=[bone],source_bodies=[source_sel]))
assert r['bone_map'][bone]=='j_ude_a_l',r
print('proxy result',r,flush=True)
rows=[dict(slot='Chest',source=dict(rbody=str(catalogue),body='yab',variant='Medium'),target=dict(rbody=str(catalogue),body='otopop',variant='otopop.chest.female-barbie-chest-slider-off'),source_race_code='0201',target_race_code='1201')]
spec=dict(game_path='chara/equipment/e0001/model/c1201e0001_top.mdl',source_glb=str(proxy),source_rest_glb=str(rest),target_proxy_bone_map=r['bone_map'],race_skeleton_retarget=True,source_race_code='0201',target_race_code='1201',model_slot='Chest',source_contains_body=False,fit_only=True,transplant_target_body=False,target_body_glbs={'Chest':str(root/'target-stress.glb')},slots=rows,output_glb=str(out))
p=root/'neutral-spec.json';p.write_text(json.dumps(spec))
result=rpc('convert',dict(spec=str(p)))
assert result['solver']=='lobofit' and not result['geometry_only']
assert all(not review['body_crossing_faces'] and not review['inward_vertices']
           for review in result['solve']['geometry_review']['meshes'].values())
native=ProductionGLB(out).data('mesh 1.0')
assert bone not in native['joint_names'] and np.allclose(native['W'].sum(1),1,atol=1e-6)
print('PACKAGED_LOBOFIT_RACE_PROXY_CONVERT_OK',r['bone_map'],out.stat().st_size,flush=True)
