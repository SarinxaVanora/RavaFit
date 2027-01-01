"""Native shared-payload rest alignment. Evidence-backed, no actor-specific transforms."""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import hashlib
import re
import numpy as np
from scipy.spatial import cKDTree
from multi_primitive_glb import ProductionGLB

_EPS=2e-6
_RACE=re.compile(r'^[0-9]{4}$')

def _stamp(path):
    p=Path(path).resolve();s=p.stat()
    return str(p),s.st_size,s.st_mtime_ns

@lru_cache(maxsize=24)
def _read_bind(stamp):
    glb=ProductionGLB(stamp[0]);skins=glb.js.get('skins',[]);nodes=glb.js['nodes']
    if not skins:raise ValueError('Shared payload alignment requires exported native bind matrices')
    first=skins[0];names=[nodes[i].get('name')for i in first['joints']]
    if not all(names)or len(set(names))!=len(names):raise ValueError('Ambiguous shared-payload skeleton names')
    inv=glb.accessor(first['inverseBindMatrices']).astype(float).reshape(-1,4,4).transpose(0,2,1)
    if len(inv)!=len(names)or not np.isfinite(inv).all()or not np.allclose(inv[:,3,:],[0,0,0,1],atol=1e-6):
        raise ValueError('Invalid native inverse-bind matrix')
    for skin in skins[1:]:
        other=[nodes[i].get('name')for i in skin['joints']]
        if other!=names or not np.allclose(glb.accessor(skin['inverseBindMatrices']),glb.accessor(first['inverseBindMatrices']),atol=1e-6):
            raise ValueError('Conflicting native bind frames')
    parents={}
    for i,node in enumerate(nodes):
        for c in node.get('children',[]):
            if c in parents or c<0 or c>=len(nodes):raise ValueError('Ambiguous native skeleton hierarchy')
            parents[c]=i
    by_node=dict(zip(first['joints'],names));ancestry={}
    for i,name in by_node.items():
        seen={i};p=parents.get(i);chain=[]
        while p is not None:
            if p in seen:raise ValueError('Cyclic native skeleton hierarchy')
            seen.add(p)
            if p in by_node:chain.append(by_node[p])
            p=parents.get(p)
        ancestry[name]=tuple(chain)
    world=np.linalg.inv(inv)
    if not np.isfinite(world).all()or np.any(np.linalg.det(world[:,:3,:3])<=1e-8):
        raise ValueError('Degenerate or reflected native bind frame')
    return dict(zip(names,world)),ancestry

def bind_matrices(canonical_glb,actor_glb,names):
    source,sp=_read_bind(_stamp(canonical_glb));target,tp=_read_bind(_stamp(actor_glb))
    missing=set(names)-(source.keys()&target.keys())
    if missing:raise ValueError('Shared payload missing verified weighted native joints: '+', '.join(sorted(missing)))
    if any(sp[n]!=tp[n]for n in names):raise ValueError('Shared payload canonical/actor weighted hierarchies differ')
    result=np.asarray([target[n]@np.linalg.inv(source[n])for n in names])
    if not np.isfinite(result).all():raise ValueError('Invalid native rest transform')
    return result

def alignments_equivalent(a,b):
    for key in ('canonical_glb','actor_glb'):
        left,_=_read_bind(_stamp(a[key]));right,_=_read_bind(_stamp(b[key]))
        if left.keys()!=right.keys():return False
        try:delta=bind_matrices(a[key],b[key],sorted(left))
        except ValueError:return False
        if not np.allclose(delta,np.eye(4),atol=1e-6,rtol=0):return False
    return True

def _directions(matrix,vectors,normal=False):
    vectors=np.asarray(vectors,dtype=float);m=np.linalg.inv(matrix).transpose(0,2,1)if normal else matrix
    out=np.einsum('nij,nj->ni',m,vectors);ln=np.linalg.norm(out,axis=1)
    if not np.isfinite(out).all():raise ValueError('Invalid transformed vertex direction')
    good=ln>1e-12;out[good]/=ln[good,None];return out

def transform_geometry(v,n,j,w,names,canonical_glb,actor_glb):
    v=np.asarray(v);j=np.asarray(j,dtype=np.int64);w=np.asarray(w,dtype=float)
    if j.shape!=w.shape or j.ndim!=2 or len(j)!=len(v)or not np.isfinite(w).all()or np.any(w<0):
        raise ValueError('Invalid shared native skin weights')
    active=w>1e-10
    if np.any(active&((j<0)|(j>=len(names))))or np.any(w.sum(1)<=1e-10):
        raise ValueError('Shared native vertex has invalid or missing influences')
    used=np.unique(j[active]);delta=bind_matrices(canonical_glb,actor_glb,[names[i]for i in used])
    if np.allclose(delta,np.eye(4),atol=1e-7,rtol=0):
        return v.copy(),None if n is None else np.asarray(n).copy(),np.broadcast_to(np.eye(3),(len(v),3,3)).copy()
    lookup=np.zeros((len(names),),int);lookup[used]=np.arange(len(used))
    ids=np.where(active,lookup[np.clip(j,0,len(names)-1)],0)
    w=w/w.sum(1,keepdims=True)
    blend=np.einsum('nk,nkij->nij',w,delta[ids]);linear=blend[:,:3,:3]
    if np.any(np.linalg.det(linear)<=1e-7):raise ValueError('Shared native rest alignment collapses or reflects vertices')
    p=(np.einsum('nij,nj->ni',linear,v)+blend[:,:3,3]).astype(np.float32)
    if not np.isfinite(p).all():raise ValueError('Non-finite aligned native positions')
    return p,None if n is None else _directions(linear,n,True).astype(np.float32),linear

def transform_parsed(parsed,pair):
    out=dict(parsed)
    out['positions'],out['normals'],_=transform_geometry(parsed['positions'],parsed['normals'],parsed['joints'],parsed['weights'],parsed['joint_names'],pair['canonical_glb'],pair['actor_glb'])
    return out

def _native_geometry(path):
    from rbody_v3_core import parse_rigged_mdl
    return parse_rigged_mdl(Path(path).read_bytes())

def matches_native_geometry(parsed,glb):
    # Match nondegenerate triangle multiplicities independent of exporter vertex duplication.
    all_v=[];all_f=[];offset=0
    for name in glb.mesh_names():
        data=glb.data(name);all_v.append(data['V']);all_f.append(data['F']+offset);offset+=len(data['V'])
    if not all_v:return False
    v=np.vstack(all_v);f=np.vstack(all_f)
    native=np.asarray(parsed['positions']);nf=np.asarray(parsed['indices']).reshape(-1,3)
    refs,idx=np.unique(native,axis=0,return_inverse=True)
    distances,ids=cKDTree(refs).query(v)
    def triangles(vertices,indices):
        result=Counter()
        for row in indices:
            if len(set(row))==3:result[tuple(sorted(map(int,row)))]+=1
        return result
    if np.any(distances[np.unique(f)]>_EPS):return False
    return triangles(refs,idx[nf])==triangles(refs,ids[f])

def align_native_mdl(raw_mdl,canonical_glb,actor_glb,output_mdl):
    from native_body_graft import _parse,_decode_attribute,_parse_decl_elements
    model=_parse(raw_mdl);data=model['data'];names=model['joint_names'];shifts=[]
    n_model=0
    dtypes={0:('<f4',1),1:('<f4',2),2:('<f4',3),3:('<f4',4),5:('u1',4),8:('u1',4),10:('<i2',4),14:('<f2',4),17:('u1',8)}
    def write(info,lod,decl,values,direction=False):
        stream,offset,typ,usage,_=decl
        if typ not in dtypes:raise ValueError(f'Unsupported native rest geometry storage type {typ}')
        dt,count=dtypes[typ];dt=np.dtype(dt);stride=info['stride'][stream];base=lod['voff']+info['vdo'][stream]+offset
        dest=np.ndarray((info['vcount'],count),dtype=dt,buffer=data,offset=base,strides=(stride,dt.itemsize))
        if usage in (5,6) and typ in (5,8):dest[:,:3]=np.rint(np.clip((values+1.)*.5,0,1)*255).astype(np.uint8)
        elif typ==10:dest[:,:3]=np.rint(np.clip(values,-1,1)*32767).astype(np.int16)
        elif typ in (2,3,14):dest[:,:3]=values
        else:raise ValueError(f'Unsupported native rest geometry semantic/storage {usage}/{typ}')
    for lod,infos in zip(model['lods'],model['infos']):
        if len(infos)!=lod['std_c']:raise ValueError('Shared payload special mesh LOD is not supported')
        if lod['std_c'] and lod['std_i'] not in (0,n_model):raise ValueError('Ambiguous shared native LOD mesh ordering')
        for local,info in enumerate(infos):
            if not info['vcount']:continue
            di=n_model+local
            if di>=len(model['declarations']):raise ValueError('Missing shared native mesh declaration')
            ds=_parse_decl_elements(model['declarations'][di]);by={}
            for d in ds:by.setdefault(d[3],[]).append(d)
            def read(d):
                b,o,t,_,_=d
                return _decode_attribute(data,lod['voff']+info['vdo'][b],info['stride'][b],o,t,info['vcount'])
            try:
                posd=by[0][0];nd=by[3][0]
                pos=read(posd)[:,:3];normal=read(nd)[:,:3]
                bones=np.concatenate([read(d)for d in by[2]],axis=1).astype(np.int64)
                weights=np.concatenate([read(d)for d in by[1]],axis=1).astype(float)
            except KeyError as ex:raise ValueError('Shared native mesh lacks weighted position/normal semantics')from ex
            if any(d[2] in (5,17)for d in by[1]):weights/=255
            bone_set=model['bone_sets'][info['bone_set']]
            if np.any((weights>1e-10)&((bones<0)|(bones>=len(bone_set)))):raise ValueError('Invalid local native bone index')
            joints=np.asarray(bone_set)[np.clip(bones,0,len(bone_set)-1)]
            p,n,linear=transform_geometry(pos,normal,joints,weights,names,canonical_glb,actor_glb)
            shifts.extend(np.linalg.norm(p-pos,axis=1))
            if np.array_equal(p,pos) and np.array_equal(n,normal):continue
            write(info,lod,posd,p);write(info,lod,nd,n)
            for usage in (5,6):
                for d in by.get(usage,[]):
                    value=read(d)[:,:3]
                    if d[2]==5:value=value.astype(float)/127.5-1
                    elif d[2]==8:value=value*2-1
                    transformed=_directions(linear,value)
                    write(info,lod,d,transformed,True)
        n_model+=len(infos)
    if not shifts:raise ValueError('Empty shared native body')
    Path(output_mdl).write_bytes(data)
    return dict(vertices=len(shifts),median_shift_mm=float(np.median(shifts)*1000),max_shift_mm=float(np.max(shifts)*1000),sha256=hashlib.sha256(data).hexdigest())

def prepare_shared_payload(raw_mdl,canonical_glb,actor_glb,output_mdl,payload_race,actor_race):
    if not _RACE.fullmatch(str(payload_race))or not _RACE.fullmatch(str(actor_race)):raise ValueError('Invalid shared payload race')
    if payload_race==actor_race:raise ValueError('Exact actor payloads do not require shared-payload surgery')
    original=_native_geometry(raw_mdl)
    if not matches_native_geometry(original,ProductionGLB(canonical_glb)):raise ValueError('Canonical bridge export does not match original native payload')
    report=align_native_mdl(raw_mdl,canonical_glb,actor_glb,output_mdl)
    aligned=_native_geometry(output_mdl);actor=ProductionGLB(actor_glb)
    is_aligned=matches_native_geometry(aligned,actor);is_raw=matches_native_geometry(original,actor)
    if not is_raw and not is_aligned:
        Path(output_mdl).unlink(missing_ok=True)
        raise ValueError('Actor bridge export matches neither pristine nor predicted native geometry')
    report.update(ok=True,reexport_required=not is_aligned,payload_race=str(payload_race),actor_race=str(actor_race),
                  bridge_input='already_aligned'if is_aligned and not is_raw else 'identity'if is_aligned else 'pristine')
    return report

def verify_shared_payload(native_mdl,aligned_glb,expected_actor_glb):
    parsed=_native_geometry(native_mdl)
    if not matches_native_geometry(parsed,ProductionGLB(aligned_glb)):raise ValueError('Aligned bridge GLB does not match aligned native payload')
    names=parsed['joint_names'];active=np.unique(parsed['joints'][parsed['weights']>1e-10]);names=[names[i]for i in active]
    delta=bind_matrices(expected_actor_glb,aligned_glb,names)
    if not np.allclose(delta,np.eye(4),atol=1e-6,rtol=0):raise ValueError('Actor bind frame changed after native rest alignment')
    return {'ok':True,'vertices':len(parsed['positions']),'triangles':int(len(parsed['indices'])//3)}
