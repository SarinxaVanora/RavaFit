"""Verify actual catalogue and installed extract RPC agree on unclothed target."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--catalogue",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.runtime.resolve()/"rbody"))
    from rbody_v3_loader import get_cached_rbody
    from rbody_v3_core import parse_rigged_mdl,apply_model_view
    from target_anatomy_view import triangles,default_clothing,skin_material,_keys

    library=get_cached_rbody(args.catalogue.resolve())
    # Regression fixture from a target with an authored concealed-skin view.
    # Production never uses these identifiers to make a selection.
    body,slot,variant,race="otopop","Legs","Female Boxers","1201"
    view,report=library.target_model_view(body,slot,variant,race)
    assert report["status"]=="stripped" and report["restored_skin_faces"]>0,report
    pid=library.resolve_payload_id(body,slot,variant,race)
    raw=library.parsed_payload(pid)
    expected=apply_model_view(raw,view)
    assert not len(triangles(expected,default_clothing))
    assert len(triangles(expected,skin_material))>report["original_skin_faces"]
    original=library.reference(body,slot,variant,race,surface_mode="smallclothes")
    assert any(default_clothing(m["material"]) for m in original["mesh_records"]), "Source view changed"
    reference=library.reference(body,slot,variant,race,surface_mode="smallclothes",strip_target_clothing=True)
    assert not any(default_clothing(m["material"]) for m in reference["mesh_records"])

    with tempfile.TemporaryDirectory() as d:
        target=Path(d)/"target-body.mdl"
        request=dict(id=1,method="extract_payload",payload=dict(rbody=str(args.catalogue.resolve()),
                     body=body,slot=slot,variant=variant,race_code=race,destination=str(target)))
        result=subprocess.run([sys.executable,"-I","-u",str(args.runtime.resolve()/"solver"/"server.py")],
            input=json.dumps(request)+"\n",text=True,capture_output=True,check=True,timeout=120)
        reply=json.loads(result.stdout)
        assert reply["ok"] and reply["target_clothing"]==report,reply
        baked=parse_rigged_mdl(target.read_bytes())
        assert len(triangles(baked,default_clothing))==0
        assert _keys(triangles(baked,skin_material))==_keys(triangles(expected,skin_material))
        assert not any(default_clothing(m["material"]) for m in library.mesh_material_assignments(pid,view).values())
    print("PACKAGED_TARGET_CLOTHING_STRIP_OK",report,flush=True)


if __name__=="__main__":
    main()
