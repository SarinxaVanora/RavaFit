"""Run real SolverHost conversions and independently inspect the stored triangles.

Use the pinned runtime dependencies plus python-fcl. The catalogue check and
fixture conversion run offline. FCL is used only by this verification script.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "runtime"
INPUTS = ROOT / "b14_frozen" / "inputs"
sys.path[:0] = [str(ROOT / "solver"), str(ROOT / "rbody"), str(ROOT / "b14_frozen" / "scripts")]
from rbody_v3_loader import RBodyV3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def catalogue(library):
    slots, ids, rows = Counter(), set(), 0
    for body in library.body_ids():
        for slot in library.slots(body):
            for entry in library.body(body)["slots"][slot]:
                variant = entry["id"]
                slots[slot] += 1
                ref = library.reference(body, slot, variant)
                v, f, w = (np.asarray(ref[k]) for k in ("V", "F", "W"))
                label = (body, slot, variant)
                require(len(v) and len(f) and f.min() >= 0 and f.max() < len(v), label)
                require(np.isfinite(v).all() and np.isfinite(w).all() and
                        len(w) == len(v) and np.all(w.sum(axis=1) > 0), label)
                ids.add(ref["payload_id"])
                for race in entry.get("race_payloads", []):
                    rows += 1
                    pid = library.resolve_payload_id(*label, race["race_code"])
                    require(pid == race["solver_payload_id"], label)
                    ids.add(pid)
    for pid in sorted(ids):
        require(library.raw_mdl(pid) and library.mesh_material_assignments(pid), pid)
    return dict(bodies=len(library.body_ids()), variants=sum(slots.values()), slots=slots,
                race_rows=rows, referenced_payloads=len(ids))


def run(path, library, body, variant):
    from server_core import _convert
    transplant = (body, variant) == ("neolithe", "M")
    spec = dict(
        model_slot="Chest", game_path="chara/equipment/e6229/model/c0201e6229_top.mdl",
        source_glb=str(INPUTS / "Original_outfit.glb"), output_glb=str(path / "result.glb"),
        target_body_glbs={"Chest": str(INPUTS / "Selected_Body.glb")} if transplant else {},
        source_body_mode="rbody", source_contains_body=True, transplant_target_body=transplant,
        fit_only=not transplant, slots=[dict(
            slot="Chest", source=dict(rbody=str(library.path), body="ruexb-plus", variant="Puffy"),
            target=dict(rbody=str(library.path), body=body, variant=variant))],
    )
    path.mkdir(parents=True, exist_ok=True)
    request = path / "spec.json"
    request.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    require(_convert({"spec": str(request)})["ok"], "Conversion failed")


def mesh(d):
    return trimesh.Trimesh(d["V"], d["F"], process=False)


def internal_contacts(objects):
    all_meshes = trimesh.collision.CollisionManager()
    for name, obj in objects.items():
        all_meshes.add_object(name, obj)
    _, contacts = all_meshes.in_collision_internal(return_data=True)
    return Counter(" / ".join(sorted(c.names)) for c in contacts)


def pose_contacts(result, body, names):
    """Controlled single-joint linear skinning checks using the actual bind pivots."""
    from scipy.spatial.transform import Rotation

    nodes = result.js["nodes"]
    skin = result.js["skins"][0]
    by_name = {nodes[node]["name"]: k for k, node in enumerate(skin["joints"])}
    bind = result.accessor(skin["inverseBindMatrices"])

    def descendants(node):
        yield nodes[node]["name"]
        for child in nodes[node].get("children", []):
            yield from descendants(child)

    def posed(data, affected, transform, pivot):
        mask = np.array([n in affected for n in data["joint_names"]], dtype=bool)
        weight = data["W"][:, mask].sum(axis=1)[:, None]
        relative = data["V"] - pivot
        v = data["V"] + weight * (transform.apply(relative) - relative)
        return trimesh.Trimesh(v, data["F"], process=False)

    unknown = set(body["joint_names"]) - set(by_name)
    if unknown:
        return {"skipped_missing_bind_joints": sorted(unknown)}
    counts = {}
    for joint, axis, degrees in (("j_ude_a_l", "z", 25), ("j_ude_b_l", "x", -45), ("j_sebo_c", "y", 15)):
        index = by_name[joint]
        pivot = np.linalg.inv(bind[index].reshape(4, 4).T)[:3, 3]
        affected = set(descendants(skin["joints"][index]))
        rotation = Rotation.from_euler(axis, degrees, degrees=True)
        scene = trimesh.collision.CollisionManager()
        scene.add_object("body", posed(body, affected, rotation, pivot))
        hits = {}
        for name in sorted(names):
            garment = posed(result.data(name), affected, rotation, pivot)
            _, contacts = scene.in_collision_single(garment, return_data=True)
            if contacts:
                hits[name] = len(contacts)
        counts[f"{joint} {axis} {degrees}"] = hits
    return counts


def audit(path, library):
    from ffxiv_lobofit import GLB
    spec = json.loads((path / "spec.json").read_text(encoding="utf-8"))
    report = json.loads((path / "result.ravafit.json").read_text(encoding="utf-8"))
    source, result = GLB(INPUTS / "Original_outfit.glb"), GLB(path / "result.glb")
    target = spec["slots"][0]["target"]
    body = library.reference(target["body"], "Chest", target["variant"])
    require(report["payloads"][0]["target_payload"] == body["payload_id"], "Wrong target catalogue")
    identity = (target["body"], target["variant"]) == ("ruexb-plus", "Puffy")
    collider = trimesh.collision.CollisionManager()
    collider.add_object("body", mesh(body))
    before, after = {}, {}
    distances, ratios = [], []
    contacts = opposed = collapsed = changed = 0
    mutable = {"POSITION", "NORMAL", "TANGENT", "WEIGHTS_0", "WEIGHTS_1", "JOINTS_0", "JOINTS_1"}
    expected = set(source.mesh_names()) - set(report["source_body_meshes"])
    require(set(report["meshes"]) == expected and len(expected) == 8, "Missing garment geometry")
    for name in sorted(expected):
        a, b = source.data(name), result.data(name)
        require(len(a["V"]) == len(b["V"]) and np.array_equal(a["F"], b["F"]), name)
        require(a["material"] == b["material"] and a["joint_names"] == b["joint_names"], name)
        require(np.isfinite(b["V"]).all() and np.isfinite(b["W"]).all(), name)
        require((b["W"] >= 0).all() and np.allclose(b["W"].sum(axis=1), 1.), name)
        for key, index in a["p"]["attributes"].items():
            output = result.accessor(b["p"]["attributes"][key])
            require(np.isfinite(output).all(), (name, key))
            if identity or key not in mutable:
                require(np.array_equal(source.accessor(index), output), (name, key))
        changed += int(np.any(abs(a["W"] - b["W"]) > 1e-6, axis=1).sum())
        x, y = before[name], after[name] = mesh(a), mesh(b)
        mask = x.edges_unique_length > 1.e-7
        ratios.extend(y.edges_unique_length[mask] / x.edges_unique_length[mask])
        opposed += int(((x.face_normals * y.face_normals).sum(axis=1) < 0).sum())
        collapsed += int(((y.area_faces <= 1e-13) & (x.area_faces > 1e-13)).sum())
        _, intersections = collider.in_collision_single(y, return_data=True)
        contacts += len(intersections)
        distances.append(float(collider.min_distance_single(y)) * 1000.)
    old, new = internal_contacts(before), internal_contacts(after)
    added = sorted(new.keys() - old.keys())
    motion = pose_contacts(result, body, expected) if not identity else {}
    return dict(body=target["body"], variant=target["variant"], fit_only=spec.get("fit_only", False),
                identity_control=identity, vertices=sum(len(m.vertices) for m in after.values()),
                triangles=sum(len(m.faces) for m in after.values()), body_contacts=contacts,
                minimum_distance_mm=min(distances), new_collapsed_faces=collapsed,
                changed_weight_rows=changed, opposed_to_source=opposed,
                edge_ratio_p01_p50_p99_max=np.percentile(ratios, [1, 50, 99, 100]).tolist(),
                authored_contacts=old, output_contacts=new, new_intersecting_pairs=added,
                posed_contacts=motion, static_pass=not (added or collapsed or (contacts and not identity)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rbody", required=True, type=Path)
    parser.add_argument("--catalogue", action="store_true")
    parser.add_argument("--case", nargs=2, metavar=("BODY", "VARIANT"))
    parser.add_argument("--output", type=Path, help="One conversion directory")
    parser.add_argument("--check-only", action="store_true", help="Reopen existing output")
    args = parser.parse_args()
    if bool(args.output) != bool(args.case or args.check_only) or not (args.catalogue or args.output):
        parser.error("Choose --catalogue or supply --output with --case or --check-only")
    with RBodyV3(args.rbody.resolve()) as lib:
        if args.catalogue:
            print(json.dumps(catalogue(lib), indent=2), flush=True)
        if args.output:
            dest = args.output.resolve()
            if not args.check_only:
                import server
                server._load_production_module()
                run(dest, lib, *args.case)
            check = audit(dest, lib)
            summary = json.dumps(check, indent=2)
            print(summary)
            (dest / "audit.json").write_text(summary + "\n", encoding="utf-8")
            sys.exit(0 if check["static_pass"] and not any(check["posed_contacts"].values()) else 1)
