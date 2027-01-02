"""Weight-only native MDL editing with exact geometric correspondence.

Never reconstruct a model. The original per-mesh bone palette, vertex
declarations, all non-skin streams, index data, attributes, shape/morph data,
and non-LOD0 bytes remain untouched. An unproven mapping fails closed.
"""
from collections import Counter
from pathlib import Path
import struct
import numpy as np
from scipy.spatial import cKDTree
from native_body_graft import (_parse, _parse_mesh_name, _parse_decl_elements,
    _position_array, _bone_names, _mesh_material_key, _index_block, _read_shapes)


def _raw_view(m, mesh, usage):
    info = m['infos'][0][mesh]
    entries = [e for e in _parse_decl_elements(m['declarations'][mesh]) if e[3] == usage]
    if len(entries) != 1:
        raise ValueError('Native model has an unsupported skin declaration.')
    block, offset, typ, _, _ = entries[0]
    # Only packed native byte joint/weight streams can be safely patched.
    if typ not in (5, 8, 17) or block > 2:
        raise ValueError('Native model has unsupported packed skin storage.')
    width = 8 if typ == 17 else 4
    stride = int(info['stride'][block])
    start = int(m['lods'][0]['voff']) + int(info['vdo'][block]) + offset
    if stride < offset + width:
        raise ValueError('Invalid native skin stream stride.')
    return np.ndarray((info['vcount'], width), dtype=np.uint8, buffer=m['data'],
                      offset=start, strides=(stride, 1)), start, stride


def _faces_counter(f, identities):
    f = np.asarray(f, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3 or f.min(initial=0) < 0 or f.max(initial=0) >= len(identities):
        raise ValueError('Invalid native/GLB reference topology.')
    t = np.sort(identities[f], axis=1)
    # Penumbra may omit coincident-point triangles during export.
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])]
    return Counter(map(tuple, t.tolist()))


def _map_mesh(m, mesh, glb, names):
    """Map a native mesh to all exported GLB mesh-parts by exact rest evidence."""
    palette = _bone_names(m, mesh)
    if not palette or len(set(palette)) != len(palette):
        raise ValueError('Ambiguous native bone palette.')
    jv, js, jt = _raw_view(m, mesh, 2)
    wv, ws, wt = _raw_view(m, mesh, 1)
    if jv.shape != wv.shape:
        raise ValueError('Native joint and weight capacity differ.')
    pos = _position_array(m, mesh)
    unique, ni = np.unique(pos, axis=0, return_inverse=True)
    ni = ni.reshape(-1)
    tree = cKDTree(unique)
    data = {}
    all_names = list(names)
    for n in all_names:
        d = glb.data(n)
        if d['material'].replace('\\','/').rsplit('/',1)[-1].casefold() != _mesh_material_key(m, mesh):
            raise ValueError('Native and exported material identities differ.')
        dist, gi = tree.query(d['V'])
        if dist.max(initial=0) > 1e-7:
            raise ValueError('Exported rest positions do not match native model.')
        data[n] = (d, gi)
    native_f = np.frombuffer(_index_block(m, mesh), dtype='<u2').reshape(-1,3)
    nf = _faces_counter(native_f, ni)
    gf = Counter()
    for d, gi in data.values():
        gf.update(_faces_counter(d['F'], gi))
    if not nf or nf != gf:
        raise ValueError('Exported rendered triangle identities do not match native geometry.')
    native_w = np.zeros((len(pos), len(palette)), dtype=float)
    for c in range(jv.shape[1]):
        rows = np.flatnonzero(wv[:, c])
        if (jv[rows, c] >= len(palette)).any():
            raise ValueError('Native joint index outside original palette.')
        np.add.at(native_w, (rows, jv[rows, c]), wv[rows, c])
    denom = native_w.sum(1)
    if (denom <= 0).any():
        raise ValueError('Native model contains an unweighted vertex.')
    native_w /= denom[:, None]
    from collections import defaultdict
    vertices = defaultdict(list)
    for i, g in enumerate(ni):
        vertices[int(g)].append(i)
    mapped = {}
    for n, (d, gi) in data.items():
        byname = {name:i for i,name in enumerate(d['joint_names'])}
        if any(p not in byname for p in palette):
            raise ValueError('Native palette is not fully present on the exported rig.')
        cols = [byname[p] for p in palette]
        outside = np.ones(len(byname),bool); outside[cols] = False
        if np.any(d['W'][:,outside] > 1e-8):
            raise ValueError('Exported weights reference an absent native palette joint.')
        rows = []
        for i, p in enumerate(gi):
            ids = np.asarray(vertices[int(p)], dtype=np.int64)
            eq = ids[np.max(np.abs(native_w[ids] - d['W'][i, cols]),axis=1) <= 2e-6]
            if not len(eq):
                raise ValueError('Exported vertex weights do not correspond to any original native vertex.')
            rows.append(eq)
        mapped[n] = (rows,cols)
    return dict(palette=palette,capacity=jv.shape[1],mapping=mapped,initial=native_w,
                joints=jv,weights=wv,joint_offset=js,joint_stride=jt,weight_offset=ws,weight_stride=wt)


def prepare(source_mdl, glb, all_names, garment_names):
    model = _parse(source_mdl)
    # We cannot certify the weights of unexported lower LODs.
    if any(len(rows) for rows in model['infos'][1:]):
        raise ValueError('This model contains additional LODs which cannot be weight-qualified in the current export.')
    bymesh={}
    for name in all_names:
        parsed=_parse_mesh_name(name)
        if parsed is None or parsed[0] >= len(model['infos'][0]):
            raise ValueError('Exported mesh has no exact native mesh identity.')
        bymesh.setdefault(parsed[0],[]).append(name)
    selected={_parse_mesh_name(n)[0] for n in garment_names}
    if any(any(n not in garment_names for n in bymesh[m]) for m in selected):
        raise ValueError('Native mesh mixes identified body and garment storage.')
    maps={m:_map_mesh(model,m,glb,bymesh[m]) for m in selected}
    # An unevaluated native morph replacement vertex may occupy a different
    # position from its base index. Preserve both endpoints' weight rows
    # rather than allowing a shape toggle to split the corrected skinning.
    shapes,_=_read_shapes(model)
    for m,row in maps.items():
        index=np.frombuffer(_index_block(model,m),dtype='<u2')
        protected=set()
        for _,parts in shapes.values():
            for i,replacement in parts.get(m,[]):
                protected.update((int(index[i]),int(replacement)))
        row['morph_locked']=protected
    caps={n:(maps[m]['palette'],maps[m]['capacity']) for m in maps for n in maps[m]['mapping']}
    return model,maps,caps


def position_supported(model, maps):
    """Native Float3 (+ optional unchanged fourth component) is exact."""
    for m in maps:
        entries=[e for e in _parse_decl_elements(model['declarations'][m]) if e[3]==0]
        if len(entries)!=1 or entries[0][2] not in (2,3) or entries[0][0]>2:return False
    return True


def _expand_model_bounds(model, old_positions, moved, allowed):
    """Expand only verified derived world/model boxes when needed.

    Bone-local boxes, shape data, other metadata and positions not edited
    by this operation are immutable. An ambiguous layout fails closed if
    the garment would extend the original model envelope.
    """
    if not len(moved):return
    moved=np.asarray(moved,dtype='f4')
    low=old_positions.min(0);high=old_positions.max(0)
    expansion=(moved.min(0)<low)|(moved.max(0)>high)
    _,shape_end=_read_shapes(model)
    hdr=model['model_data'];voff=model['lods'][0]['voff']
    start=voff-32*(4+hdr['BoneCount']);data=model['data']
    valid_layout=not hdr['FurnitureBBoxCount'] and start>=shape_end+4
    if valid_layout:
        map_bytes=struct.unpack_from('<I',data,shape_end)[0]
        valid_layout=0<=start-shape_end-4-map_bytes<=16 and map_bytes%2==0
    if not valid_layout:
        if expansion.any():raise ValueError('Local correction would extend an unverified native model envelope.')
    else:
        for offset in (start,start+32):
            view=np.ndarray((8,),dtype='<f4',buffer=data,offset=offset)
            if (not np.isfinite(view).all() or view[3]!=1 or view[7]!=1 or
                np.any(view[:3]>view[4:7]) or
                np.any(view[:3]>low+.0005) or np.any(view[4:7]<high-.0005)):
                if expansion.any():raise ValueError('Native model bounding-box evidence is ambiguous.')
                continue
            for axis in range(3):
                lo=min(view[axis],moved[:,axis].min())
                hi=max(view[4+axis],moved[:,axis].max())
                for i,value in ((axis,lo),(4+axis,hi)):
                    if view[i]!=value:
                        view[i]=value;allowed[offset+i*4:offset+(i+1)*4]=True
    # Radius is independently stored with world-model header metadata. Only
    # increase if a moved vertex genuinely exceeds its certified old radius.
    radius=hdr['Radius'];oldr=float(np.linalg.norm(old_positions,axis=1).max())
    newr=float(np.linalg.norm(moved,axis=1).max())
    if newr>radius and newr>oldr:
        if not np.isfinite(radius) or radius<=0 or oldr>radius+1e-6:
            raise ValueError('Native model radius could not be certified.')
        off=model['model_data_offset']-4
        struct.pack_into('<f',data,off,np.nextafter(np.float32(newr),np.float32(np.inf)))
        allowed[off:off+4]=True


def write(model, maps, glb, solved, destination, positions=None):
    before = bytes(model['data'])
    allowed = np.zeros(len(before), dtype=bool)
    changed_native=0;changed_positions=0;positions=positions or {}
    moved_points=[]
    old_positions=(np.vstack([_position_array(model,i) for i in range(len(model['infos'][0]))]) if positions else None)
    for m, row in maps.items():
        proposed={};position_rows={}
        if positions and any(n in positions for n in row['mapping']):
            if not position_supported(model,{m:row}):raise ValueError('Unsupported native position encoding.')
            block,off,_,_,_=next(e for e in _parse_decl_elements(model['declarations'][m]) if e[3]==0)
            info=model['infos'][0][m];stride=info['stride'][block]
            start=model['lods'][0]['voff']+info['vdo'][block]+off
            if stride<off+12:raise ValueError('Invalid native position stream.')
            view=np.ndarray((info['vcount'],3),dtype='<f4',buffer=model['data'],offset=start,strides=(stride,4))
            for n,(mapping,_) in row['mapping'].items():
                original=glb.data(n)['V'];q=positions.get(n,original)
                for i,ids in enumerate(mapping):
                    moved=not np.array_equal(q[i],original[i])
                    for ni in ids:
                        ni=int(ni)
                        desired=np.asarray(q[i],dtype='f4') if moved else view[ni].copy()
                        if ni in position_rows and not np.array_equal(position_rows[ni],desired):
                            raise ValueError('Coincident native vertex fans disagree on candidate positions.')
                        position_rows[ni]=desired
            for i,pos in position_rows.items():
                if np.array_equal(view[i],pos):continue
                if i in row.get('morph_locked',()):raise ValueError('Native morph replacement position is protected.')
                if not np.isfinite(pos).all() or np.linalg.norm(view[i]-pos)>.0030001:
                    raise ValueError('Native position exceeded the local correction bound.')
                view[i]=pos;changed_positions+=1;moved_points.append(pos.copy())
                allowed[start+i*stride:start+i*stride+12]=True
            for i,pos in position_rows.items():
                if not np.array_equal(view[i],pos):raise ValueError('Native position round trip failed.')
        for n,(mapping,cols) in row['mapping'].items():
            d=glb.data(n); w=solved.get(n,d['W'])
            for i,ids in enumerate(mapping):
                desired=w[i,cols]
                for native_id in ids:
                    ni=int(native_id)
                    if ni in proposed and not np.allclose(proposed[ni],desired,rtol=0,atol=1e-7):
                        raise ValueError('Coincident native vertex fans disagree on candidate weights.')
                    proposed[ni]=desired
        for i,w in proposed.items():
            base=row['initial'][i]
            if np.allclose(w,base,rtol=0,atol=2e-6):continue
            if i in row.get('morph_locked',()):
                raise ValueError('Native morph replacement row cannot change without motion qualification.')
            if int(row['weights'][i].sum())!=255:
                raise ValueError('Original native row does not have a 255-byte weight total.')
            mass=np.rint(w*255).astype(np.int64)
            if (mass<0).any() or mass.sum()!=255 or not np.allclose(mass/255.,w,rtol=0,atol=1e-7):
                raise ValueError('Candidate cannot be encoded exactly in native byte weights.')
            order=np.argsort(-mass,kind='stable')[:row['capacity']]
            if mass[order].sum()!=255:raise ValueError('Candidate exceeds native influence capacity.')
            # Pad short native palettes (some accessory meshes have only a single bone).
            j=np.zeros(row['capacity'],dtype=np.uint8);a=j.copy()
            active=mass[order]>0;j[:len(order)]=np.where(active,order,0);a[:len(order)]=mass[order]
            row['joints'][i]=j;row['weights'][i]=a;changed_native+=1
            for off,stride in [(row['joint_offset'],row['joint_stride']),(row['weight_offset'],row['weight_stride'])]:
                start=off+i*stride;allowed[start:start+row['capacity']]=True
    bounds_allowed=np.zeros(len(before),dtype=bool)
    if changed_positions:
        _expand_model_bounds(model,old_positions,moved_points,bounds_allowed)
    allowed|=bounds_allowed
    after=bytes(model['data'])
    actual=np.frombuffer(before,dtype=np.uint8)!=np.frombuffer(after,dtype=np.uint8)
    if np.any(actual & ~allowed) or not (changed_native or changed_positions) or not actual.any():
        raise ValueError('Native weight byte proof failed.')
    Path(destination).write_bytes(after)
    return dict(changed_native_vertices=changed_native,changed_native_bytes=int(actual.sum()),
                original_size=len(before),rest_and_non_skin_bytes_preserved=not changed_positions,
                changed_native_positions=changed_positions,changed_native_bounds_bytes=int(np.count_nonzero(actual&bounds_allowed)),
                topology_and_other_bytes_preserved=True)
