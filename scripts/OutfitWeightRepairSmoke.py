"""Exercise installed quick weight repair through the production stdio entry point.

The tiny synthetic outfit has one skin triangle and one garment triangle. Their
different weighting deliberately causes a motion contact. This is not a game
asset or a visual qualification test. No pytest or repository fixture needed.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


MATERIALS = ["mt_c0201b0001_b.mtrl", "mt_garment.mtrl"]
JOINTS = ["j_kosi", "j_asi_a_l"]
POSITIONS = [
    [(-.04, -.04, 0), (.30, -.04, 0), (-.04, .30, 0)],
    [(0, .002, .005), (.12, .12, .005), (0, .12, .005)],
]
WEIGHTS = [(230, 25, 0, 0), (153, 102, 0, 0)]


def fixture_glb(path, contact=False):
    positions = [POSITIONS[0], [(0,.002,-.001),(.025,.002,.001),(0,.027,.001)]] if contact else POSITIONS
    weights_by_mesh = [WEIGHTS[0],WEIGHTS[0]] if contact else WEIGHTS
    blob = bytearray()
    views, accessors, meshes = [], [], []
    nodes = [dict(name=JOINTS[0], children=[1]), dict(name=JOINTS[1])]

    def add(values, fmt, ct, kind, normalized=False):
        blob.extend(b"\0" * (-len(blob) % 4))
        offset = len(blob)
        raw = b"".join(struct.pack("<" + fmt, *row) for row in values)
        blob.extend(raw)
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(raw)))
        accessor = dict(bufferView=len(views)-1, componentType=ct,
                        count=len(values), type=kind)
        if normalized:
            accessor["normalized"] = True
        accessors.append(accessor)
        return len(accessors)-1

    identity = tuple(float(i % 5 == 0) for i in range(16))
    skin = add([identity] * 2, "16f", 5126, "MAT4")
    for i, (vertices, weights) in enumerate(zip(positions, weights_by_mesh)):
        attrs = dict(
            POSITION=add(vertices, "3f", 5126, "VEC3"),
            NORMAL=add([(0., 0., 1.)] * 3, "3f", 5126, "VEC3"),
            TEXCOORD_0=add([(0., 0.), (1., 0.), (0., 1.)], "2f", 5126, "VEC2"),
            JOINTS_0=add([(0, 1, 0, 0)] * 3, "4B", 5121, "VEC4"),
            WEIGHTS_0=add([weights] * 3, "4B", 5121, "VEC4", True),
        )
        morph = add([(.001, .001, .001)] * 3, "3f", 5126, "VEC3")
        indices = add([(0,), (1,), (2,)], "H", 5123, "SCALAR")
        meshes.append(dict(name=f"mesh {i}.0", primitives=[
            dict(attributes=attrs, indices=indices, material=i,
                 targets=[dict(POSITION=morph)])]))
        nodes.append(dict(name=f"model {i}", mesh=i, skin=0))
    doc = dict(asset={"version": "2.0"}, buffers=[{"byteLength": len(blob)}],
               bufferViews=views, accessors=accessors,
               materials=[dict(name="/" + name) for name in MATERIALS],
               meshes=meshes, nodes=nodes,
               skins=[dict(joints=[0, 1], inverseBindMatrices=skin)],
               scenes=[dict(nodes=[0, 2, 3])], scene=0)
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    blob += b"\0" * (-len(blob) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(encoded)+len(blob))
                     + struct.pack("<II", len(encoded), 0x4E4F534A) + encoded
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    # Independent whitelist of the writable garment skin accessors.
    skin_attrs = meshes[1]["primitives"][0]["attributes"]
    writable = set()
    for kind in (("POSITION",) if contact else ("JOINTS_0", "WEIGHTS_0")):
        view = views[accessors[skin_attrs[kind]]["bufferView"]]
        start = 28 + len(encoded) + view["byteOffset"]
        writable.update(range(start, start+view["byteLength"]))
    return writable


def fixture_mdl(path, contact=False):
    positions = [POSITIONS[0], [(0,.002,-.001),(.025,.002,.001),(0,.027,.001)]] if contact else POSITIONS
    weights_by_mesh = [WEIGHTS[0],WEIGHTS[0]] if contact else WEIGHTS
    # Minimal FFXIV v6 model, 2 meshes, 1 populated LOD, shared two-bone
    # palette, native 20-byte vertex stride and 8-byte packed skin rows.
    declaration = bytearray(136)
    declaration[0:5] = bytes([0, 0, 2, 0, 0])
    declaration[8:13] = bytes([0, 12, 8, 1, 0])
    declaration[16:21] = bytes([0, 16, 5, 2, 0])
    declaration[24] = 255
    paths = b"".join(s.encode() + b"\0" for s in JOINTS + MATERIALS)
    palette = struct.pack("<4h", 1, 2, 0, 1)
    model = struct.pack("<8hHBBHBBffHhBBBB6h", 2, 0, 2, 2, 2, 1, 0, 0,
                        0, 1, 0, 0, 0, 0, 0., 0., 0, 0, 0, 0, 0, 0,
                        2, 0, 0, 0, 0, 0)
    voff = 68+2*136+8+len(paths)+4+len(model)+3*60+2*36+2*16+2*4+2*4+len(palette)
    vertex = b"".join(struct.pack("<3f8B", *p, *w, 0, 1, 0, 0)
                      for surface, w in zip(positions, weights_by_mesh) for p in surface)
    indices = struct.pack("<6H", 0, 1, 2, 0, 1, 2)
    ioff = voff+len(vertex)
    lod = struct.pack("<HHffHHHHHHHH8i", 0, 2, 0., 0., *([0]*8),
                      0, 0, 0, 0, len(vertex), len(indices), voff, ioff)
    data = bytearray(68)
    data.extend(declaration*2)
    data.extend(struct.pack("<ii", 0, len(paths)) + paths + struct.pack("<f", 1.))
    data.extend(model + lod + bytes(120))
    for i in range(2):
        data.extend(struct.pack("<iihhhhiiiiBBBB", 3, 3, i, i, 1, 0,
                                i*3, i*60, 0, 0, 20, 0, 0, 1))
    for i in range(2):
        data.extend(struct.pack("<IIIHH", i*3, 3, 0, 0, 1))
    data.extend(bytes(16) + palette)
    assert len(data) == voff
    data.extend(vertex + indices)
    for offset, value in [(0, 6), (4, 272), (8, voff-340), (16, voff),
                          (28, ioff), (40, len(vertex)), (52, len(indices))]:
        struct.pack_into("<I", data, offset, value)
    struct.pack_into("<HH", data, 12, 2, 2)
    data[64] = 1
    path.write_bytes(data)
    writable = {voff + 60 + i*20 + j for i in range(3) for j in (range(12) if contact else range(12, 20))}
    return writable


def check_only_bytes_changed(before, after, allowed):
    assert len(before) == len(after)
    modified = {i for i, (a, b) in enumerate(zip(before, after)) if a != b}
    assert modified and modified.issubset(allowed), modified-allowed
    return len(modified)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    server = args.runtime.resolve() / "solver" / "server.py"
    with tempfile.TemporaryDirectory(prefix="ravafit-weights-smoke-") as temp:
        temp = Path(temp)
        glb, mdl = temp/"source.glb", temp/"source.mdl"
        out_glb, out_mdl = temp/"output.glb", temp/"output.mdl"
        read_glb, read_mdl = temp/"read-only.glb", temp/"read-only.mdl"
        glb_allowed, mdl_allowed = fixture_glb(glb), fixture_mdl(mdl)
        before_glb, before_mdl = glb.read_bytes(), mdl.read_bytes()
        model = dict(source_glb=str(glb), output_glb=str(out_glb), model_slot="Chest",
                     source_mdl=str(mdl), output_mdl=str(out_mdl))
        readonly = dict(model, output_glb=str(read_glb), output_mdl=str(read_mdl), read_only=True)
        # Hidden equipment can legitimately export a JSON document without a
        # binary geometry chunk. This must not abort the actual garment solve.
        empty = temp/"empty-context.glb"
        doc = json.dumps(dict(asset=dict(version="2.0"),scenes=[dict(nodes=[])],scene=0)).encode()
        doc += b" " * (-len(doc) % 4)
        empty.write_bytes(struct.pack("<4sIIII",b"glTF",2,20+len(doc),len(doc),0x4E4F534A)+doc)
        empty_out = temp/"empty-output.glb"
        context = dict(source_glb=str(empty),output_glb=str(empty_out),model_slot="Accessory",read_only=True)
        contact_glb, contact_mdl = temp/"contact.glb", temp/"contact.mdl"
        fixed_glb, fixed_mdl = temp/"contact-fixed.glb", temp/"contact-fixed.mdl"
        contact_glb_allowed = fixture_glb(contact_glb, contact=True)
        contact_mdl_allowed = fixture_mdl(contact_mdl, contact=True)
        contact_before_glb, contact_before_mdl = contact_glb.read_bytes(), contact_mdl.read_bytes()
        contact_model = dict(model, source_glb=str(contact_glb), source_mdl=str(contact_mdl),
                             output_glb=str(fixed_glb), output_mdl=str(fixed_mdl))
        requests = [
            dict(id=1, method="health"),
            dict(id=2, method="correct_outfit_weights", payload=dict(models=[context,model],body_glbs=dict(Feet=str(empty)))),
            dict(id=3, method="correct_outfit_weights", payload=dict(models=[readonly])),
            dict(id=4, method="correct_outfit_weights", payload=dict(models=[contact_model], repair_contact=True)),
        ]
        # Match packaged Windows SolverHost invocation. Development Linux uses
        # inherited PYTHONPATH, as in the existing conversion smoke tests.
        flags = ["-I"] if os.name == "nt" else []
        proc = subprocess.run([sys.executable, *flags, "-u", str(server)],
                              input="".join(json.dumps(row)+"\n" for row in requests),
                              text=True, encoding="utf-8", capture_output=True,
                              check=True, timeout=180)
        lines = proc.stdout.splitlines()
        assert len(lines) == len(requests), repr(proc.stdout[:3000])
        replies = [json.loads(line) for line in lines]
        assert [row["id"] for row in replies] == [1, 2, 3, 4], replies
        health, result, readonly_result, contact_result = replies
        assert health["ok"] and health["capabilities"]["correct_outfit_weights"] and health["capabilities"]["correct_outfit_contact"], health
        assert result["ok"] and result["status"] == "accepted", (result, proc.stderr[-4000:])
        # Windows may expand a short/aliased temp directory in Path.resolve().
        # Compare the actual canonical file identity, not its spelling.
        assert [Path(p).resolve() for p in result["changed_models"]] == [out_glb.resolve()], result
        assert result["report"]["motion"]["visible_skin_improvement"] > 0, result
        assert result["report"]["motion"]["final_seam_witnesses"] == 0, result
        assert result["models"][0]["skipped_empty"] and not result["models"][0]["changed"]
        assert not empty_out.exists()
        assert result["models"][1]["index"] == 1
        assert len(result["report"]["skipped_empty_exports"]) == 2
        proof = result["models"][1]["native_verification"]
        assert proof["rest_and_non_skin_bytes_preserved"], proof
        assert glb.read_bytes() == before_glb and mdl.read_bytes() == before_mdl
        check_only_bytes_changed(before_glb, out_glb.read_bytes(), glb_allowed)
        mdl_count = check_only_bytes_changed(before_mdl, out_mdl.read_bytes(), mdl_allowed)
        assert proof["changed_native_bytes"] == mdl_count, proof
        assert proof["original_size"] == len(before_mdl), proof
        assert readonly_result["ok"] and readonly_result["status"] == "no_improvement", readonly_result
        assert not readonly_result["changed_models"] and not read_glb.exists() and not read_mdl.exists()
        assert contact_result["ok"] and contact_result["status"] == "accepted", (contact_result, proc.stderr[-4000:])
        assert not contact_result["report"]["geometry_unchanged"]
        assert contact_result["report"]["contact"]
        assert contact_result["report"]["motion"]["final_seam_witnesses"] == 0
        contact_proof = contact_result["models"][0]["native_verification"]
        assert contact_proof["topology_and_other_bytes_preserved"]
        assert contact_proof["changed_native_positions"] > 0
        assert contact_glb.read_bytes() == contact_before_glb and contact_mdl.read_bytes() == contact_before_mdl
        check_only_bytes_changed(contact_before_glb, fixed_glb.read_bytes(), contact_glb_allowed)
        contact_bytes = check_only_bytes_changed(contact_before_mdl, fixed_mdl.read_bytes(), contact_mdl_allowed)
        assert contact_proof["changed_native_bytes"] == contact_bytes
        print("PACKAGED_QUICK_OUTFIT_WEIGHT_REPAIR_OK", mdl_count, "native skin bytes changed", flush=True)
        print("PACKAGED_QUICK_OUTFIT_CONTACT_REPAIR_OK", contact_bytes, "native position bytes changed", flush=True)


if __name__ == "__main__":
    main()
