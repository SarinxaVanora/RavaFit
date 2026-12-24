"""Fresh, full production RPC check using only the repository's authored assets.

This is an offline same-race YAB M -> Neolithe M regression. It uses the
48 MB untouched Hot Topic input from the existing B14 reproducer, never an
old fitted result or a hand-fitted comparison mesh. The B14 solver is not run.
The fit-only output is checked for all eight garment groups and full-body
clearance. Actual native Penumbra MDL import remains a separate validation.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import time
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--save-output", type=Path, help="Optional fresh destination for regression comparison")
    parser.add_argument("--save-report", type=Path, help="Optional fresh native review JSON for comparison")
    parser.add_argument("--full-reference", action="store_true", help="Disable convergence-based stopping for the reference control")
    parser.add_argument("--partial-target", action="store_true", help="Build a partial target catalogue with only coverage-required body regions")
    args = parser.parse_args()
    for path in (args.save_output,args.save_report):
        if path and path.exists():
            raise FileExistsError(path)
    source = args.source.resolve(strict=True)
    catalogue = args.catalogue.resolve(strict=True)
    server = args.runtime.resolve(strict=True) / "solver/server.py"
    with tempfile.TemporaryDirectory(prefix="lobofit-neolithe-acceptance-") as tmp:
        tmp = Path(tmp)
        output = tmp / "converted.glb"
        rows = []
        for slot, source_variant, target_variant in (
            ("Chest", "Medium", "M"),
            ("Hands", "Short Nails", "Short Nails"),
            ("Legs", "Watermelon Crushers A", "Gen A Medium"),
            ("Feet", "Default", "Default"),
        ):
            rows.append(dict(slot=slot, source=dict(rbody=str(catalogue), body="yab", variant=source_variant),
                             target=dict(rbody=str(catalogue), body="neolithe", variant=target_variant),
                             source_race_code="0201", target_race_code="0201", temporary_support=slot!="Chest"))
        omitted=set()
        if args.partial_target:
            runtime=args.runtime.resolve()
            sys.path[:0]=[str(runtime/"solver"),str(runtime/"rbody"),str(runtime/"b14_frozen"/"scripts")]
            from coverage_analysis import analyse_coverage
            from rbody_v3_loader import RBodyV3
            coverage=analyse_coverage(source,"chara/equipment/e0001/model/c0201e0001_top.mdl")
            required={slot for slot,row in coverage["slots"].items() if row["recommended"] or row["primary"]}
            assert required=={"Chest","Hands"},coverage
            omitted={r["slot"] for r in rows}-required
            rows=[row for row in rows if row["slot"] in required]
            fixture=tmp/"partial-neolithe.rbody"
            with RBodyV3(catalogue) as lib, zipfile.ZipFile(fixture,"w",compression=zipfile.ZIP_DEFLATED) as archive:
                entries={};payloads={}
                for row in rows:
                    entry=deepcopy(lib.entry("neolithe",row["slot"],row["target"]["variant"]))
                    entry["race_payloads"]=[p for p in entry["race_payloads"] if p["race_code"]=="0201"]
                    pid=entry["race_payloads"][0]["solver_payload_id"]
                    entries[row["slot"]]=[entry]
                    payloads[pid]=lib.payload_meta(pid)
                    archive.writestr(f"payloads/{pid}.mdl",lib.raw_mdl(pid))
                    row["target"]=dict(rbody=str(fixture),body="partial-neolithe",variant=entry["id"])
                archive.writestr("manifest.json",json.dumps(dict(format="RBODY",version=4)))
                archive.writestr("catalogue.json",json.dumps(dict(bodies=[dict(id="partial-neolithe",display_name="Partial Neolithe fixture",collection="Custom",slots=entries)])))
                archive.writestr("payload_index.json",json.dumps(payloads))
        spec = tmp / "spec.json"
        spec.write_text(json.dumps(dict(source_glb=str(source), output_glb=str(output), model_slot="Chest",
                                        source_race_code="0201", target_race_code="0201",
                                        source_contains_body=True, fit_only=True,
                                        **({"adaptive_optimizer": False} if args.full_reference else {}),
                                        transplant_target_body=False, slots=rows)))
        req = json.dumps(dict(id=1, method="convert", payload=dict(spec=str(spec)))) + "\n"
        flags = ["-I"] if os.name == "nt" else []
        started = time.perf_counter()
        result = subprocess.run([sys.executable, *flags, "-u", str(server)], input=req, text=True,
                                stdout=subprocess.PIPE, stderr=None, check=True, timeout=5100)
        elapsed = time.perf_counter() - started
        reply = json.loads(result.stdout.strip().splitlines()[-1])
        if not reply.get("ok") or reply.get("solver")!="lobofit" or reply.get("geometry_only") or not output.is_file():
            raise RuntimeError("Fresh Neolithe production conversion failed: " + str(reply))
        review = reply["solve"]["geometry_review"]["meshes"]
        expected = {"mesh 1.0","mesh 2.0","mesh 2.1","mesh 2.2","mesh 2.3","mesh 2.4","mesh 3.0","mesh 4.0"}
        if set(review) != expected or set(reply["meshes"]) != expected:
            raise RuntimeError("Fresh Neolithe conversion missed authored garment meshes")
        if any(r["body_crossing_faces"] or r["inward_vertices"] for r in review.values()):
            raise RuntimeError("Fresh Neolithe clearance audit failed")
        if args.partial_target:
            support=reply["solve"]
            assert {row["slot"] for row in support["omitted_temporary_support"]}==omitted
            assert {row["slot"] for row in support["support_slots"]}==required
        if args.save_output:
            shutil.copyfile(output, args.save_output)
        if args.save_report:
            args.save_report.write_text(json.dumps(reply,indent=2),encoding="utf-8")
        print("LOBOFIT_PARTIAL_GARMENT_FULL_RPC_OK" if args.partial_target else "LOBOFIT_NEOLITHE_FULL_RPC_OK", json.dumps({
            "seconds": round(elapsed, 3),
            "meshes": len(review),
            "body_crossing_faces": sum(r["body_crossing_faces"] for r in review.values()),
            "inward_vertices": sum(r["inward_vertices"] for r in review.values()),
            "output_bytes": output.stat().st_size,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
