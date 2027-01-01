"""Exact transaction-scoped geometry reuse for independent output workers.
Never reuse a previous conversion: all prepared model paths, native input
arrays, reference rigs and selected body context are part of the key.
"""
import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from filelock import FileLock


def _json(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def _hash_array(h,x):
    a=np.ascontiguousarray(x);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'))


def fingerprint(source,target,models,model_specs,native_source,native_target,posed_terminal):
    h=hashlib.sha256(b'ravafit-authored-universal-geometry-v5')
    h.update(str(bool(posed_terminal)).encode())
    for body in (source,target):
        for n in ('vertices','faces','LBS_weight'):_hash_array(h,getattr(body,n))
        for n in ('headArray','tailArray','lx_coord','ly_coord','lz_coord','bone_s'):_hash_array(h,getattr(body.Bones,n))
        for n,v in sorted(body.native_points.items()):h.update(n.encode());_hash_array(h,v)
    # Per-model explicit source and target selections, never per-worker flags.
    for model,parts in sorted(models.items()):
        h.update(model.encode());row=model_specs[model]
        meta={k:row.get(k)for k in ('source_race_code','target_race_code','model_slot','source_body_mode','slots','source_rest_glb','source_glb','target_rig_glb','target_skeleton','target_body_glbs','target_body_glb','mesh_filter','support_context')}
        h.update(json.dumps(meta,sort_keys=True,default=_json,allow_nan=False).encode())
        for n,d in sorted(parts.items()):
            h.update(n.encode())
            for field in ('V','F','W'):_hash_array(h,d[field])
        for maps in (native_source,native_target):
            if model in maps:_hash_array(h,maps[model])
    return h.hexdigest()


def input_fingerprint(source,target,rows,posed_terminal):
    """Certify a transaction's prepared input bytes before loading peers.

    The actual geometry fingerprint remains authoritative for the initial
    calculation. The input index only points to that verified transaction
    output when all explicitly prepared inputs and the derived shared body
    reference agree. It never points to an earlier conversion.
    """
    h=hashlib.sha256(b'ravafit-authored-transaction-input-v1')
    h.update(str(bool(posed_terminal)).encode())
    # The current worker already owns these actual derived body references.
    # Including them prevents any transient/reference-rig substitution.
    for body in (source,target):
        for n in ('vertices','faces','LBS_weight'):_hash_array(h,getattr(body,n))
        for n in ('headArray','tailArray','lx_coord','ly_coord','lz_coord','bone_s'):_hash_array(h,getattr(body.Bones,n))
        for n,v in sorted(body.native_points.items()):h.update(n.encode());_hash_array(h,v)
    files=set()
    extensions={'.glb','.mdl','.rbody','.sklb','.pap','.hkx','.json'}
    def paths(value,input_path=False):
        if isinstance(value,dict):
            for k,v in value.items():
                paths(v,input_path or k in ('source_glb','source_rest_glb','target_rig_glb',
                    'target_body_glbs','source_body_glbs','target_body_glb','source_body_glb',
                    'target_skeleton','source_skeleton','rbody','skeleton','canonical_glb','actor_glb','target_body_mdls','source_body_mdls'))
        elif isinstance(value,(list,tuple)):
            for v in value:paths(v,input_path)
        elif isinstance(value,str) and input_path:
            p=Path(value)
            if p.suffix.lower() in extensions and p.is_file():
                p=p.resolve();files.add(p)
                if p.suffix.lower()=='.glb' and p.with_suffix('.mdl').is_file():files.add(p.with_suffix('.mdl'))
    try:
        for row in sorted(rows,key=lambda r:r['source_glb']):
            # Strip only internal transaction scheduling metadata. The
            # explicit source selection, output policy, rig and slots are
            # included for every worker in deterministic row order.
            clean={k:v for k,v in row.items()if not k.startswith('_')}
            h.update(json.dumps(clean,sort_keys=True,default=_json,allow_nan=False).encode())
            paths(clean)
            if not Path(row['source_glb']).resolve().is_file():return None
        for p in sorted(files):
            h.update(str(p).encode())
            with p.open('rb')as f:
                for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    except (OSError,ValueError,TypeError):return None
    return h.hexdigest()


def read_input_index(index,signature,expected):
    """Read only the current native output from a verified shared fit."""
    try:
        index=Path(index);meta=json.loads(index.read_text(encoding='utf-8'))
        if meta.get('input_signature')!=signature:return None
        cache=Path(meta['cache']).resolve();fingerprint=meta['geometry_fingerprint']
        if cache.parent!=index.parent.resolve() or cache.name!=f'.ravafit-authored-{fingerprint}.npz':return None
        with np.load(cache,allow_pickle=False)as z:
            if str(z['fingerprint'].item())!=fingerprint:return None
            keys=[tuple(k)for k in json.loads(str(z['keys'].item()))]
            if len(set(keys))!=len(keys)or not set(expected).issubset(keys):return None
            result={k:z[f'p{keys.index(k)}']for k in expected}
            if any(v.shape!=expected[k]or v.dtype!=np.float32 or not np.isfinite(v).all()for k,v in result.items()):return None
            report=json.loads(str(z['report'].item()))
        report['transaction_geometry_cache']=str(cache);report['transaction_input_index']=str(index)
        return result,report
    except (OSError,ValueError,KeyError,TypeError):return None


def write_input_index(index,signature,cache):
    index=Path(index);cache=Path(cache).resolve()
    if cache.parent!=index.parent.resolve() or not cache.is_file():return
    with np.load(cache,allow_pickle=False)as z:fingerprint=str(z['fingerprint'].item())
    if cache.name!=f'.ravafit-authored-{fingerprint}.npz':return
    content=json.dumps({'input_signature':signature,'geometry_fingerprint':fingerprint,'cache':str(cache)})
    fd,tmp=tempfile.mkstemp(prefix=index.name+'.',dir=index.parent);os.close(fd)
    try:
        Path(tmp).write_text(content,encoding='utf-8');os.replace(tmp,index)
    finally:Path(tmp).unlink(missing_ok=True)


def once(path,key,expected,compute,progress=None):
    """Serialize one fresh geometry solve per certified outfit transaction."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    emit=progress or (lambda msg:None)
    def read():
        if not path.is_file():return None
        try:
            with np.load(path,allow_pickle=False)as z:
                if str(z['fingerprint'].item())!=key:return None
                keys=[tuple(x)for x in json.loads(str(z['keys'].item()))]
                if set(keys)!=set(expected):return None
                positions={k:z[f'p{i}']for i,k in enumerate(keys)}
                if any(v.shape!=expected[k]or v.dtype!=np.float32 or not np.isfinite(v).all()for k,v in positions.items()):return None
                return positions,json.loads(str(z['report'].item()))
        except (OSError,ValueError,KeyError,TypeError):return None
    with FileLock(str(path)+'.lock',timeout=1800):
        cached=read()
        if cached is not None:
            emit('Reusing the verified shared geometry from this same outfit transaction.')
            return cached
        result,report=compute()
        if set(result)!=set(expected):raise ValueError('Incomplete shared outfit geometry')
        result={k:np.asarray(v,dtype=np.float32)for k,v in result.items()}
        if any(v.shape!=expected[k]or not np.isfinite(v).all()for k,v in result.items()):raise ValueError('Invalid shared outfit geometry')
        keys=sorted(result);arrays={f'p{i}':result[k]for i,k in enumerate(keys)}
        fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent);os.close(fd)
        try:
            with open(tmp,'wb')as f:np.savez_compressed(f,fingerprint=np.array(key),keys=np.array(json.dumps(keys)),report=np.array(json.dumps(report,default=_json,allow_nan=False)),**arrays)
            os.replace(tmp,path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        emit('Saved the exact shared outfit geometry for the remaining native output workers.')
        return result,report
