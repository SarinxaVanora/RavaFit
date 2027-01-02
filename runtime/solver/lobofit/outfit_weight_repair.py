"""Standalone, native same-body garment weight repair.

Only skinning rows are candidates. As-authored rest shape, embedded skin,
materials/morphs and independent garment controls are immutable. Because
the current outfit's *posed* motion may already be defective, compare its
rest-visible authored coverage against actual native body-valid motion.
Accept strictly only where visible skin/layer clipping improves without a
new local regression or seam opening. The solver never refits clothing.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json, struct, sys
import numpy as np
from .rig import landmarks, reduce_weights
from .motion_skin import native_pose_pairs, compound_pose_pairs, native_donor_weights, surface, sample, pose_probes
from .native_whole_body_follower import anatomical_overlap
from .shared_motion_donor import _combine, max_residual, quantized_row
from .seams import cross_domain_edges
from .native_pose_validity import select
from .native_motion_visibility import guard, representative_probes
from .production_spec import excluded_anatomical_material
from multi_primitive_glb import mesh_domains
from . import outfit_weight_native as native


def _progress(message):
    print(f'[RavaFit weights] {message}',file=sys.stderr,flush=True)


def _is_attachment(material):
    m=str(material or '').casefold()
    return bool(excluded_anatomical_material(m) or any(x in m for x in ('pierc','pube','nail')))


def _load_geometry(export,path,native_path=None):
    """A valid empty export has no surfaces to include in the pose audit.

    Penumbra can export a JSON-only GLB for hidden/empty equipment slots.
    Do not feed that to the native reader (which requires a BIN chunk), and
    do not confuse a missing buffer on *populated* geometry with an empty slot.
    """
    path=Path(path)
    with path.open('rb') as stream:
        header=stream.read(20)
        if len(header)!=20:raise ValueError(f'Truncated equipped model export: {path.name}')
        magic,version,length,json_length,kind=struct.unpack('<4sIIII',header)
        if (magic!=b'glTF' or version!=2 or length!=path.stat().st_size or
                kind!=0x4e4f534a or json_length%4 or json_length>length-20):
            raise ValueError(f'Invalid equipped model GLB header: {path.name}')
        doc=json.loads(stream.read(json_length).decode('utf8').rstrip('\x00 '))
        if not isinstance(doc,dict) or doc.get('asset',{}).get('version')!='2.0':
            raise ValueError(f'Invalid equipped model GLB document: {path.name}')
        chunk=stream.read(8)
        if chunk:
            if len(chunk)!=8:raise ValueError(f'Truncated equipped model GLB chunk: {path.name}')
            bsize,bkind=struct.unpack('<II',chunk)
            if bkind!=0x004e4942 or bsize%4 or bsize>length-28-json_length:
                raise ValueError(f'Invalid equipped model binary buffer: {path.name}')
        else:bsize=0
        buffers=doc.get('buffers') or []
        if any(not isinstance(buf,dict) or buf.get('uri') or not isinstance(buf.get('byteLength'),int)
                or buf['byteLength']<0 or buf['byteLength']>bsize for buf in buffers):
            raise ValueError(f'Equipped model has a missing or unsupported geometry buffer: {path.name}')
        meshes=doc.get('meshes') or []
        if not isinstance(meshes,list):raise ValueError(f'Invalid equipped model mesh list: {path.name}')
        if not meshes:
            if any('mesh' in node for node in doc.get('nodes',[])):
                raise ValueError(f'Equipped model references missing geometry: {path.name}')
            # A writable native input must also agree that there are no rendered
            # native triangles. Never interpret a failed export as safe to omit.
            if native_path is not None:
                mdl=native._parse(native_path)
                if any(row['vcount']>0 and row['icount']>=3 for lod in mdl['infos'] for row in lod):
                    raise ValueError(f'Equipped native model contains geometry missing from its export: {path.name}')
            return None
        if not bsize:
            raise ValueError(f'Equipped model has meshes but no geometry buffer: {path.name}')
    return export.GLB(path)


def _rig_consensus(models):
    """Require one independently exported native armature; never invent joints."""
    rigs=[(g,landmarks(g)) for g in models]
    g,master=max(rigs,key=lambda item:len(item[1]))
    for _,r in rigs:
        if not set(r).issubset(master):
            raise ValueError('Equipped models use incompatible native skeletons.')
        for n,v in r.items():
            if not np.allclose(v,master[n],rtol=0,atol=1e-6) or r.parents.get(n)!=master.parents.get(n):
                raise ValueError('Equipped models do not agree on the same native rest skeleton.')
    return g,list(master),master.parents


def _propose(domains, body, rig, names, parents, caps, palette, read_only=None):
    """Closest actual native skin supplies a local donor, not a global repaint."""
    probes=pose_probes(rig,names,distal=True)
    if not probes:return {},{}
    body_active=body[2].max(0)>1e-8
    locked={k:set(d.get('fixed_rows',())) for k,d in domains.items()}
    for a,i,b,j in cross_domain_edges({k:dict(d,W=d['WS'],joint_names=names)for k,d in domains.items()}):
        locked[a].add(i);locked[b].add(j)
    proposals={};details={}
    for k,d in domains.items():
        if read_only is not None and k[0] in read_only:continue
        v=d['V'];w=d['WT'];donors,dist=sample(v,body)
        # Native controls not present anywhere on the actual anatomical skin
        # are garment-only for this operation, even if their parent is a thigh.
        fixed=(w>1e-8)&~body_active[None,:]
        eligible=np.asarray(palette[k],dtype=bool)&body_active
        donor=donors.copy();donor[:,~eligible]=0.
        mass=donor.sum(1)
        residual=max_residual(v,w,donors,probes)
        # Adjacent anatomical guides may agree even where native weight paint
        # is wrong; unrelated limbs/garment controls must not acquire skin.
        role=anatomical_overlap(reduce_weights(w,names,parents),reduce_weights(donors,names,parents))
        strength=np.clip((.045-dist)/.030,0,1)*np.clip((role-.25)/.35,0,1)*np.clip((residual-.0005)/.002,0,1)
        strength*=np.clip((mass-.40)/.4,0,1)
        # Preserve an existing garment control exactly; do not replace loose
        # cloth simply because a neighbouring limb happens to pass nearby.
        strength*=np.clip((.65-(w*fixed).sum(1))/.55,0,1)
        _,iv,cnt=np.unique(v.astype('f4'),axis=0,return_inverse=True,return_counts=True);iv=iv.reshape(-1)
        if locked[k]:strength[np.isin(iv,iv[list(locked[k])])]=0.
        q=w.copy()
        for i in np.flatnonzero(strength>.01):
            desired=donor[i]*(1-w[i,fixed[i]].sum())/max(mass[i],1e-12)
            desired[fixed[i]]=w[i,fixed[i]]
            goal=w[i]+strength[i]*(desired-w[i])
            if np.linalg.norm(goal-w[i],ord=1)>2/255:
                q[i]=quantized_row(goal,fixed[i],w[i],caps[k])
        # Split chart fans at one native position must retain one coherent
        # weight field. Ambiguous authored splits stay unchanged.
        for j in np.flatnonzero(cnt>1):
            ix=np.flatnonzero(iv==j)
            if np.max(np.abs(w[ix]-w[ix[0]]),initial=0)>2e-6 or np.max(np.abs(q[ix]-q[ix[0]]),initial=0)>2e-6:
                q[ix]=w[ix]
        change=np.any(q!=w,axis=1)
        if change.any():proposals[k]=q
        details[str(k)]=dict(proposed_vertices=int(change.sum()),near_anatomy=int((dist<.045).sum()))
    return proposals,details


def _localize(domains, proposed, keys, offsets, witnesses, capacity, complete):
    """Only change cloth close to an actual rest-visible motion witness.

    A whole anatomical donor field is a proposal, never authority to repaint
    unaffected cloth. Preserve the original weighting gradient outside a
    short, source-surface neighbourhood around measured occlusion.
    """
    from scipy.spatial import cKDTree
    seeds={}
    for _,face,other,*_ in witnesses:
        for f in (face,other):
            if f>=offsets[-1] or f<0:continue
            j=int(np.searchsorted(offsets,f,side='right')-1);k=keys[j]
            seeds.setdefault(k,set()).update(domains[k]['F'][f-offsets[j]].tolist())
    active=complete[2].max(0)>1e-8;out={}
    # Do not transfer a neighbouring mesh's witness to a different garment.
    # Actual crossing layers each appear as witnesses and are seeded together.
    for k,w in proposed.items():
        if not seeds.get(k):continue
        d=domains[k];base=d['WT'];p=d['V'];seed=np.asarray(sorted(seeds[k]))
        distance=cKDTree(p[seed]).query(p)[0]
        blend=np.clip((.024-distance)/.018,0,1);blend=blend*blend*(3-2*blend)
        q=base.copy()
        for i in np.flatnonzero((blend>0)&np.any(w!=base,axis=1)):
            if blend[i]>=1:q[i]=w[i];continue
            fixed=(base[i]>1e-8)&~active
            q[i]=quantized_row(base[i]+blend[i]*(w[i]-base[i]),fixed,base[i],capacity[k])
        if np.any(q!=base):out[k]=q
    return out


def _native_effective_changes(original, candidate):
    """Keep only row changes representable by the native byte writer.

    The GLB decoded float representation and normalized native palette can
    differ by a few floating-point ulps. The native writer already considers
    differences <=2e-6 unchanged, far below a single 1/255 weight unit.
    Preserve such rows byte-for-byte and never create a spurious output model.
    """
    changed=np.any(np.abs(candidate-original)>2e-6,axis=1)
    if not changed.any():return None
    result=original.copy()
    result[changed]=candidate[changed]
    return result


def _stage_glb(export, source, output, glb, changes):
    """Patch precisely the changed skin rows; all other binary bytes remain exact."""
    ed=export.GLBEditor(source)
    original=bytes(ed.bin);allowed=np.zeros(len(original),bool);changed_accessors=set()
    # Refuse writable accessors shared with independent mesh domains. A
    # primitive within the same vertex domain is intentionally shared.
    owners={}
    for n in glb.mesh_names():
        _,domains,_=mesh_domains(glb,n)
        for i,d in enumerate(domains):
            for a in (*d.joints_accessors,*d.weights_accessors):
                if a is not None:owners.setdefault(a,set()).add((n,i))
    for name,w in changes.items():
        d=glb.data(name);base=d['W']
        _,domains,primitives=mesh_domains(glb,name)
        for i,dm in enumerate(domains):
            sl=slice(dm.start,dm.start+dm.count);rows=np.flatnonzero(np.any(w[sl]!=base[sl],axis=1))
            if not len(rows):continue
            pairs=[(ja,wa) for ja,wa in zip(dm.joints_accessors,dm.weights_accessors) if ja is not None and wa is not None]
            cap=4*len(pairs)
            if not cap:raise ValueError('A garment has no writable skinning rows.')
            values=np.rint(w[sl][rows]*255).astype(np.int64)
            if (values<0).any() or not np.all(values.sum(1)==255) or not np.allclose(values/255.,w[sl][rows],rtol=0,atol=1e-7):
                raise ValueError('Candidate weights are not native quantized rows.')
            order=np.argsort(-values,axis=1,kind='stable')[:,:cap];packed=np.take_along_axis(values,order,axis=1)
            if not np.all(packed.sum(1)==255):raise ValueError('Candidate exceeds native skin capacity.')
            if order.shape[1]<cap:
                order=np.pad(order,((0,0),(0,cap-order.shape[1])));packed=np.pad(packed,((0,0),(0,cap-packed.shape[1])))
            order[packed==0]=0
            for j,(ja,wa) in enumerate(pairs):
                J=ed.accessor(ja);W=ed.accessor(wa);part=slice(j*4,j*4+4)
                if (J.shape!=W.shape or J.shape[1]!=4 or not np.issubdtype(J.dtype,np.integer) or order[:,part].max(initial=0)>np.iinfo(J.dtype).max):
                    raise ValueError('Unsupported exported joint encoding.')
                kind=ed.js['accessors'][wa]
                if kind['componentType']==5126:encoded=(packed[:,part]/255.).astype(W.dtype)
                elif kind.get('normalized') and kind['componentType'] in (5121,5123):encoded=(packed[:,part]*(np.iinfo(W.dtype).max//255)).astype(W.dtype)
                else:raise ValueError('Unsupported exported weight encoding.')
                for a,arr in [(ja,J),(wa,W)]:
                    if len(owners.get(a,()))!=1 or a in changed_accessors:raise ValueError('Shared writable skin accessor is ambiguous.')
                    meta=ed.js['accessors'][a];view=ed.js['bufferViews'][meta['bufferView']];stride=view.get('byteStride',arr.dtype.itemsize*4)
                    start=view.get('byteOffset',0)+meta.get('byteOffset',0)
                    for r in rows:
                        off=start+int(r)*stride;allowed[off:off+arr.dtype.itemsize*4]=True
                    changed_accessors.add(a)
                J[rows]=order[:,part];W[rows]=encoded
                ed.write_accessor(ja,J);ed.write_accessor(wa,W)
    if np.any((np.frombuffer(original,dtype=np.uint8)!=np.frombuffer(ed.bin,dtype=np.uint8)) & ~allowed):
        raise ValueError('Weight edit changed unrelated GLB bytes.')
    # Ensure overlapping accessors cannot alias a non-weight attribute.
    for ai,a in enumerate(ed.js.get('accessors',[])):
        if ai in changed_accessors or 'bufferView' not in a:continue
        view=ed.js['bufferViews'][a['bufferView']]
        from glb_patch_legacy import COMP,NCOMP
        width=np.dtype(COMP[a['componentType']]).itemsize*NCOMP[a['type']]
        offset=view.get('byteOffset',0)+a.get('byteOffset',0);stride=view.get('byteStride',width)
        # Strided attrs may share the same buffer view but not the same bytes.
        indices=offset+np.arange(a['count'])[:,None]*stride+np.arange(width)[None,:]
        if np.any(allowed[indices] & (np.frombuffer(original,dtype=np.uint8)[indices]!=np.frombuffer(ed.bin,dtype=np.uint8)[indices])):
            raise ValueError('Skin edit overlaps a geometry, material or morph accessor.')
    ed.save(output)
    check=export.GLB(output)
    if check.js!=glb.js:raise ValueError('Weight-only edit changed GLB structure.')
    for name in glb.mesh_names():
        a=glb.data(name);b=check.data(name)
        expected=changes.get(name,a['W'])
        if (not np.array_equal(a['V'],b['V']) or not np.array_equal(a['F'],b['F'])
            or not np.allclose(expected,b['W'],rtol=0,atol=2e-6)):
            raise ValueError('Serialized weight-only GLB failed exact rest/skin verification.')
    export._validate_xiv_weighted_bone_budget(export.GLBEditor(output))


def repair(payload,export):
    models=payload.get('models') or []
    if not models:raise ValueError('No currently equipped models supplied.')
    rows=[];seen=set();sources=set()
    for index,row in enumerate(models):
        src=Path(row['source_glb']).resolve();out=Path(row['output_glb']).resolve()
        native_src=Path(row['source_mdl']).resolve() if row.get('source_mdl') else None
        native_out=Path(row['output_mdl']).resolve() if row.get('output_mdl') else None
        if bool(native_src)!=bool(native_out):raise ValueError('Both native MDL paths must be provided together.')
        for p in (src,native_src):
            if p is not None:
                if not p.is_file():raise FileNotFoundError(p)
                sources.add(p)
        for p in (out,native_out):
            if p is not None:
                if p in seen or p.exists():raise ValueError('Weight repair output must be a fresh, unique file.')
                seen.add(p)
        rows.append(dict(index=index,source_glb=str(src),output_glb=str(out),model_slot=str(row.get('model_slot') or 'Outfit'),
                         source_mdl=str(native_src) if native_src else None,output_mdl=str(native_out) if native_out else None,read_only=bool(row.get('read_only')),changed=False))
    if seen & sources:raise ValueError('Weight repair cannot overwrite an original model.')
    skipped=[]
    def result(status,report):
        if skipped:report=dict(report,skipped_empty_exports=skipped)
        return dict(ok=True,status=status,changed_models=[r['output_glb']for r in rows if r['changed']],models=rows,report=report)
    def unavailable(reason):return result('unavailable',dict(reason=str(reason)))
    pending=[];published=[]
    try:
        glbs={};fallback={}
        for row in rows:
            g=_load_geometry(export,row['source_glb'],row['source_mdl'])
            if g is None:
                row['skipped_empty']=True
                skipped.append(dict(index=row['index'],model_slot=row['model_slot'],read_only=row['read_only']))
                _progress(f"Skipping empty equipped export {row['index']} ({row['model_slot']}); no geometry to audit.")
            else:glbs[row['index']]=g
        for slot,path in (payload.get('body_glbs') or {}).items():
            g=_load_geometry(export,path)
            if g is None:
                skipped.append(dict(body_slot=str(slot)))
                _progress(f"Skipping empty body support export ({slot}).")
            else:fallback[str(slot)]=g
        if not glbs:return result('no_improvement',dict(reason='No equipped model has geometry to correct.'))
        rig,names,parents=_rig_consensus([*glbs.values(),*fallback.values()])
        body={};body_slots=set();domains={};caps={};palette={};native_plans={}
        for row in rows:
            m=row['index']
            if m not in glbs:continue
            g=glbs[m];all_meshes=g.mesh_names()
            skin=[n for n in all_meshes if export._is_obvious_embedded_body_material(g.data(n).get('material'))]
            ornaments=[n for n in all_meshes if _is_attachment(g.data(n).get('material'))]
            embedded=surface(g,skin,names)
            if embedded is not None:body[m]=embedded;body_slots.add(row['model_slot'].casefold())
            garments=[n for n in all_meshes if n not in skin and n not in ornaments and len(g.data(n)['F'])]
            # Only native, exact palette mapping may be edited in native mode.
            if row['source_mdl'] and garments and not row['read_only']:
                model,maps,native_caps=native.prepare(row['source_mdl'],g,all_meshes,garments)
                native_plans[m]=model,maps
            else:native_caps={};maps={}
            for n in garments:
                d=g.data(n);W=native_donor_weights(d['W'],d['joint_names'],names)
                if not np.allclose(W.sum(1),1,rtol=0,atol=1e-6):
                    raise ValueError('A garment has unweighted or invalid native vertices.')
                k=(m,n);fixed_rows=[]
                if maps:
                    mesh=native._parse_mesh_name(n)[0];native_row=maps[mesh]
                    protected=native_row.get('morph_locked',set())
                    fixed_rows=[i for i,ids in enumerate(native_row['mapping'][n][0]) if protected.intersection(ids)]
                domains[k]=dict(V=d['V'],Q=d['V'],F=d['F'],WS=W,WT=W,joint_names=names,fixed_rows=fixed_rows)
                _,ib,_=mesh_domains(g,n)
                cap=min(4*sum(j is not None for j in v.joints_accessors) for v in ib)
                # Do not expand an existing native per-mesh palette or exceed
                # its original storage. A diagnostic GLB-only repair still
                # stays within the source weighted-joint set.
                allowed,c=native_caps.get(n,([names[i]for i in np.flatnonzero(W.max(0)>1e-8)],cap))
                caps[k]=min(cap,c);palette[k]=[p in allowed for p in names]
                if caps[k]<=0:raise ValueError('A garment has no native skinning capacity.')
        # A fallback reference supplies missing anatomical slots, never a
        # replacement for actual skin embedded in currently equipped models.
        for slot,g in fallback.items():
            if slot.casefold() in body_slots:continue
            candidates=[n for n in g.mesh_names() if export._is_obvious_embedded_body_material(g.data(n).get('material'))]
            retained=surface(g,candidates,names)
            if retained is not None:body['fallback:'+slot]=retained
        if not domains:return result('no_improvement',dict(reason='No eligible garment meshes in the supplied outfit.'))
        complete=_combine(body.values())
        if complete is None:return unavailable('No usable actual native body surface was available for motion checking.')
        proposed,proposal_report=_propose(domains,complete,rig,names,parents,caps,palette,{row["index"] for row in rows if row["read_only"]})
        if not proposed:return result('no_improvement',dict(reason='No justified anatomical weight change found.',proposals=proposal_report))
        poses=native_pose_pairs(rig,names,rig,names,distal=True)+compound_pose_pairs(rig,names,rig,names,extended=True)
        valid,validity=select(poses,body,body,rig,rig,names,names,progress=_progress,same_body_repair=True)
        if validity.get('status')!='body_valid' or not valid:return unavailable('No independently body-valid native motion probes.')
        whole={m:complete for m,_ in domains}
        _progress(f'Checking {len(proposed)} garment regions on their current native rig.')
        chosen=representative_probes(valid,domains,proposed,rig)
        witnesses={};context={}
        def capture(keys,offsets,rows):witnesses.update(keys=keys,offsets=offsets,rows=rows)
        _,baseline=guard(domains,{},valid,whole,whole,body,body,rig,lambda k:caps[k],
            strict=True,source_visibility_at_rest=True,progress=_progress,audit_only=True,
            witness_sink=capture,shared_context=context,selected_probes=chosen)
        if not witnesses.get('rows'):
            return result('no_improvement',dict(reason='No visible motion clipping had usable local weight witnesses.',body_pose_validity=validity,motion=baseline))
        proposed=_localize(domains,proposed,witnesses['keys'],witnesses['offsets'],witnesses['rows'],caps,complete)
        if not proposed:return result('no_improvement',dict(reason='The observed clipping does not have a supported local weight repair.',motion=baseline,body_pose_validity=validity))
        accepted,audit=guard(domains,proposed,valid,whole,whole,body,body,rig,lambda k:caps[k],
            strict=True,source_visibility_at_rest=True,progress=_progress,
            shared_context=context,selected_probes=chosen)
        report=dict(proposals=proposal_report,body_pose_validity=validity,motion=audit,baseline_motion=baseline)
        if not accepted or audit.get('status')!='accepted':
            return result('no_improvement',dict(report,reason='No weight-only proposal improved visible motion without a regression.'))
        # After rollback, independent controls, native palettes and mass are
        # validated again before touching even a temporary output.
        complete_active=complete[2].max(0)>1e-8
        finals={}
        for k,q in accepted.items():
            d=domains[k];base=d['WT'];m,n=k
            if rows[m]['read_only']:raise ValueError('Read-only model was unexpectedly included in an accepted field.')
            fixed=(base>1e-8)&~complete_active[None,:]
            if (not np.allclose(q[fixed],base[fixed],rtol=0,atol=1e-8)
                or np.any(q[:,~np.asarray(palette[k],bool)]>1e-8)
                or np.any(np.count_nonzero(q>1e-8,axis=1)>caps[k])
                or not np.allclose(q.sum(1),1,rtol=0,atol=1e-7)):
                raise ValueError(f'Accepted motion field violates original garment controls or native palette in {k}: independent delta={np.max(np.abs(q[fixed]-base[fixed]),initial=0):.9g}, outside={np.max(q[:,~np.asarray(palette[k],bool)],initial=0):.9g}, active={np.max(np.count_nonzero(q>1e-8,axis=1),initial=0)}/{caps[k]}, mass={np.max(np.abs(q.sum(1)-1),initial=0):.9g}.')
            original=glbs[m].data(n)
            local=native_donor_weights(q,names,original['joint_names'])
            effective=_native_effective_changes(original['W'],local)
            if effective is not None:finals.setdefault(m,{})[n]=effective
        if not finals:return result('no_improvement',dict(report,reason='No changed native weight rows survived qualification.'))
        def temporary(path):
            target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=target.parent,prefix='weight-repair-',suffix=target.suffix,delete=False) as f:p=Path(f.name)
            pending.append((p,target));return p
        native_reports={}
        for m,changes in finals.items():
            row=rows[m];g=glbs[m]
            _stage_glb(export,row['source_glb'],temporary(row['output_glb']),g,changes)
            if row['source_mdl']:
                model,maps=native_plans[m]
                native_reports[str(m)]=native.write(model,maps,g,changes,temporary(row['output_mdl']))
        for tmp,target in pending:
            if target.exists():raise ValueError('A weight repair output appeared during validation.')
            tmp.replace(target);published.append(target)
        for m,changes in finals.items():
            row=rows[m];row['changed']=True
            row['changed_meshes']=list(changes);row['changed_vertices']=sum(int(np.any(v!=glbs[m].data(n)['W'],axis=1).sum())for n,v in changes.items())
            if str(m) in native_reports:row['native_verification']=native_reports[str(m)]
        return result('accepted',dict(report,native_verification=native_reports,geometry_unchanged=True))
    except (ValueError,KeyError,IndexError,TypeError,NotImplementedError,struct.error,np.linalg.LinAlgError,OSError) as exc:
        # All output destinations were required absent. Delete only newly
        # published files from this operation on an incomplete transaction.
        for p in published:p.unlink(missing_ok=True)
        return unavailable(exc)
    finally:
        for tmp,_ in pending:tmp.unlink(missing_ok=True)
