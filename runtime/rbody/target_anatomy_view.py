"""Prepare the target's authored anatomy without redundant default clothing.

A view may hide skin behind its built-in garment. Restore only a same-payload,
same-shape authored skin view that is an exact superset of the selected skin.
Never borrow another body, change its shape, or remove unbacked clothing.
"""
from copy import deepcopy
import re
import numpy as np
from scipy.spatial import cKDTree
from rbody_v3_core import apply_model_view, ACCESSORY_MATERIAL_TOKENS


def default_clothing(material):
    base=str(material).replace('\\','/').rsplit('/',1)[-1].casefold()
    return re.fullmatch(r'mt_c[0-9]{4}e0000_.+\.mtrl',base) is not None


def skin_material(material):
    base=str(material).replace('\\','/').rsplit('/',1)[-1].casefold()
    return (re.fullmatch(r'mt_c[0-9]{4}b[0-9]{4}_.+\.mtrl',base) is not None
            and not base.endswith('_h.mtrl')
            and not any(t in base for t in (*ACCESSORY_MATERIAL_TOKENS,'pube','nail','hair')))


def triangles(ref,predicate):
    rows=[]
    for m,mat in zip(ref['mesh_records'],ref['materials']):
        if not predicate(mat) or not m['index_count']:continue
        a=m['index_offset'];f=ref['indices'][a:a+m['index_count']].reshape(-1,3)
        tri=ref['positions'][f]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
        rows.append(tri[area>1e-12])
    return np.vstack(rows) if rows else np.empty((0,3,3),np.float32)


def _keys(tri):
    # Same immutable payload, identical authored positions and winding.
    return {t.tobytes() for t in np.asarray(tri,dtype='<f4')}


def _shape_signature(raw,view):
    aliases=view.get('shape_aliases') or {}
    return tuple(sorted(x if x in raw.get('shapes',{}) else aliases.get(x,x)
                        for x in view.get('shapes',[])))


def _backing(cloth,skin):
    if not len(skin):return False,0.
    extent=float(np.ptp(skin.reshape(-1,3),axis=0).max())
    limit=float(np.clip(extent*.05,.009,.035))
    tree=cKDTree(np.unique(skin.reshape(-1,3),axis=0))
    areas=np.linalg.norm(np.cross(cloth[:,1]-cloth[:,0],cloth[:,2]-cloth[:,0]),axis=1)/2
    # Area weighted: interior closing/cap points should not outweigh a real
    # missing anatomical region. Check the full clothing extent as well.
    cent=cloth.mean(1);dist=tree.query(cent)[0]
    fraction=float(np.sum(areas[dist<=limit])/max(np.sum(areas),1e-12))
    a=cloth.reshape(-1,3);b=skin.reshape(-1,3)
    bounds=bool(np.all(a.min(0)>=b.min(0)-limit) and np.all(a.max(0)<=b.max(0)+limit))
    vertex_fraction=float(np.mean(tree.query(np.unique(a,axis=0))[0]<=limit))
    # Large internal closing triangles can span the space between limbs;
    # their vertices still prove the shell is anchored to the actual skin.
    return fraction>=.75 and vertex_fraction>=.985 and bounds,vertex_fraction


def plan(library,body,slot,variant,race):
    entry=library.entry(body,slot,variant);pid=library.resolve_payload_id(body,slot,variant,race)
    original=deepcopy(entry.get('model_view') or {})
    # Cheap early out for ordinary unclothed body payloads.
    if not any(default_clothing(m) for m in library.payload_meta(pid).get('materials',[])):
        return original,{'status':'no_target_clothing'}
    raw=library.parsed_payload(pid)
    clothes_ids=[int(m['mesh_index']) for m,mat in zip(raw['mesh_records'],raw['materials']) if default_clothing(mat)]
    skin_ids=[int(m['mesh_index']) for m,mat in zip(raw['mesh_records'],raw['materials']) if skin_material(mat)]
    selected=apply_model_view(raw,original)
    cloth=triangles(selected,default_clothing)
    if not len(cloth):return original,{'status':'no_target_clothing'}
    original_skin=triangles(selected,skin_material);required=_keys(original_skin)
    sig=_shape_signature(raw,original);choices=[]
    # Only same-payload sibling views with the exact original shape state.
    for candidate in library.body(body)['slots'][slot]:
        try:other=library.resolve_payload_id(body,slot,candidate['id'],race)
        except KeyError:continue
        cv=candidate.get('model_view') or {}
        if other!=pid or _shape_signature(raw,cv)!=sig:continue
        viewed=apply_model_view(raw,cv);skin=triangles(viewed,skin_material);keys=_keys(skin)
        if not required.issubset(keys):continue
        backed,coverage=_backing(cloth,skin)
        if backed:choices.append((len(keys),candidate['id']==entry['id'],candidate['id'],cv,keys,coverage))
    if not choices:
        return original,{'status':'retained_no_certified_skin_backing','reason':'selected native clothing has no exact same-shape authored skin backing'}
    choices.sort(key=lambda x:(-x[0],-int(x[1]),x[2]))
    _,_,candidate,view,keys,coverage=choices[0]
    # Incomparable maximal skin views are not interchangeable. Prefer the
    # original if sufficient, otherwise fail conservatively rather than
    # introduce a competing body option.
    if any(not row[4].issubset(keys) for row in choices):
        original_ok=next((row for row in choices if row[1]),None)
        if original_ok is None:return original,{'status':'retained_ambiguous_skin_backing'}
        _,_,candidate,view,keys,coverage=original_ok
    result=deepcopy(original)
    # Only the true skin meshes may use the richer authored attribute view.
    # Preserve selected adornments, shape substitutions and all other parts.
    overrides=dict(result.get('mesh_attributes') or {})
    for i in skin_ids:overrides[str(i)]=deepcopy((view.get('mesh_attributes') or {}).get(str(i),view.get('attributes') or {}))
    result['mesh_attributes']=overrides
    result['exclude_meshes']=sorted(set(result.get('exclude_meshes',[]))|set(clothes_ids))
    actual=apply_model_view(raw,result)
    assert not len(triangles(actual,default_clothing)) and required.issubset(_keys(triangles(actual,skin_material)))
    return result,{'status':'stripped','skin_view':candidate,'removed_meshes':clothes_ids,
                   'original_skin_faces':len(required),'restored_skin_faces':len(keys-required),
                   'backed_clothing_vertex_fraction':coverage}
