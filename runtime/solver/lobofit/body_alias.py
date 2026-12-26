"""Transfer source-skin controls to their coincident target-skin parent.

A source outfit can use an independently animated, co-located child of an
anatomical joint (including an IVCS control), while the target skin uses the
parent. Parent transforms exercise both equally; moving the child by itself
does not. Keeping the source child on the fitted garment then makes it move
independently of the target skin.

Only an actual source-body-weighted leaf with an identical bind transform,
an actual target-body-weighted parent, and local source/target surface
evidence is eligible. No name-based aliases or garment-only joints.
"""
import numpy as np
from .motion_skin import sample
from .seams import cross_domain_edges


def _leaf_aliases(glb, names):
    skin = glb.js["skins"][0]
    nodes = glb.js["nodes"]
    joint_ids = skin["joints"]
    matrices = np.linalg.inv(glb.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1,4,4).transpose(0,2,1))
    by_id = dict(zip(joint_ids, matrices))
    parent = {child:i for i,node in enumerate(nodes) for child in node.get("children", [])}
    aliases = {}
    for i in joint_ids:
        j = parent.get(i)
        if j not in by_id or nodes[i].get("children"):
            continue
        child, par = nodes[i].get("name"), nodes[j].get("name")
        if child not in names or par not in names or child == par:
            continue
        # Identical bind-space affine transforms, not merely nearby anatomy.
        if np.max(np.abs(by_id[i] - by_id[j])) <= 1e-5:
            aliases[names.index(child)] = names.index(par)
    return aliases


def transfer(original, positions, skinning, target, source_body, target_body, external=(), target_body_joint_names=()):
    if not positions:
        return {}, {}
    names = next(iter(skinning.values()))["joint_names"]
    if any(s["joint_names"] != names for s in skinning.values()):
        return {}, {}
    source_used = np.any(source_body[2] > 1e-7, axis=0)
    target_used = np.any(target_body[2] > 1e-7, axis=0)
    globally_used = set(target_body_joint_names or ())
    garment_used = np.any(np.stack([np.any(s["weights"] > 1e-7, axis=0) for s in skinning.values()]), axis=0)
    eligible = source_used & ~target_used & garment_used
    if not eligible.any():
        return {}, {}
    sa, ta = _leaf_aliases(original, names), _leaf_aliases(target, names)
    aliases = {c:p for c,p in sa.items() if eligible[c] and target_used[p] and names[c] not in globally_used and ta.get(c) == p}
    if not aliases:
        return {}, {}
    # A different, independently converted model cannot be silently assigned
    # our weight policy. Reject an alias if it would change an authored join
    # to another model. Same-model joins receive exactly the same linear map.
    data = {n:original.data(n) for n in positions}
    if external:
        all_data = {(0,n):d for n,d in data.items()}
        for model, glb in enumerate(external, 1):
            for n in glb.mesh_names():
                all_data[model,n] = glb.data(n)
        for a,i,b,j in cross_domain_edges(all_data):
            if a[0] == b[0]:
                continue
            if a[0] == 0:
                w = skinning[a[1]]["weights"][i]
            elif b[0] == 0:
                w = skinning[b[1]]["weights"][j]
            else:
                continue
            aliases = {c:p for c,p in aliases.items() if w[c] <= 1e-7}
    if not aliases:
        return {}, {}
    # Verify the selected body change is local to the actual source-authored
    # attachment, rather than inferred from two disjoint bones in a rig.
    witnessed = set()
    for n, d in data.items():
        W = skinning[n]["weights"]
        ids = np.flatnonzero(np.any(W[:,list(aliases)] > 1e-7, axis=1))
        if not len(ids):
            continue
        sw, sd = sample(d["V"][ids], source_body)
        tw, td = sample(positions[n][ids], target_body)
        for c,p in aliases.items():
            close = (W[ids,c] > .01) & (sw[:,c] > .01) & (tw[:,p] > .01) & (sd < .008) & (td < .012)
            if np.count_nonzero(close) >= 3:
                witnessed.add(c)
    aliases = {c:p for c,p in aliases.items() if c in witnessed}
    if not aliases:
        return {}, {}
    result, report = {}, {}
    for n in data:
        old = skinning[n]["weights"]
        w = old.copy()
        rows = {}
        for c,p in aliases.items():
            used = w[:,c] > 1e-7
            if not used.any():
                continue
            rows[names[c]] = {"target_parent":names[p], "vertices":int(used.sum())}
            w[:,p] += w[:,c]
            w[:,c] = 0
        if rows:
            # The destination replaces a single original influence. It never
            # increases the number of native weight slots or changes geometry.
            result[n] = w
            report[n] = {"source_body_control_aliases":rows,
                         "changed_vertices":int(np.count_nonzero(np.any(w != old, axis=1))),
                         "geometry_modified":False}
    return result, report
