"""Run the authors' Manneq T-shirt / Mouse example and compare five OBJ stages."""
import argparse
from pathlib import Path

import numpy as np
from .reference.data_IO import (load_Geo_Different_Resolution_Sampling, readObj_faces,
                                readObj_vert_feats, save_obj)
from .reference.object_Handle import BodyMesh
from .solve import Layer, Sampling, solve


def sample(root):
    src = root / "Manneq/WHip_Hop"
    dst = root / "target_Avatar/mouse/WHip_Hop"
    shirt = src / "TShirt"
    def body(folder, frame, weights):
        return BodyMesh(obj_name=str(folder / f"body/b{frame.zfill(4) if frame.isdigit() else frame}.obj"),
                        bones_name=str(folder / f"Bones/{frame}.txt"),
                        lbs_name=str(folder / "body_weight.npz") if weights else None)

    def mapping(a, b, faces):
        ids, abc = load_Geo_Different_Resolution_Sampling(
            str(shirt / f"{b}_from_{a}_Sampling.txt"),
            str(shirt / f"PD{b}_G/A_pose/A_Pose_g_to_u.txt"))
        return Sampling(faces[ids], abc)

    pose = str(shirt / "PD10_G/A_pose/A_pose.obj")
    fine = readObj_faces(pose)
    coarse = readObj_faces(str(shirt / "PD30_G/A_pose/A_pose.obj"))
    layer = Layer(readObj_vert_feats(str(shirt / "PD10_G/50.obj")), fine, coarse,
                  mapping(10, 30, fine), mapping(30, 10, coarse), "torso",
                  readObj_vert_feats(pose, flag="v"))
    return layer, body(src, "A", True), body(src, "51", False), body(dst, "51", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference and args.output.resolve() == args.reference.resolve():
        parser.error("Keep the reference output separate")
    layer, rest, src, dst = sample(args.data)
    fit = solve(layer, src, dst, canonical_body=rest, device=args.device, steps=args.steps,
                report=lambda *row: print(*row, flush=True))
    stages = {"ini_g.obj": fit.initial, "new_c.obj": fit.coarse, "ini_f.obj": fit.lifted,
              "mouse/TShirt/WHip_Hop/ours/50.obj": fit.raw,
              "mouse/TShirt/WHip_Hop/ours/rcc/50.obj": fit.fitted}
    for name, points in stages.items():
        faces = layer.coarse_faces if points is fit.initial or points is fit.coarse else layer.faces
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        save_obj(str(path), points.cpu().numpy(), faces=faces)
        if args.reference:
            baseline = str(args.reference / name)
            np.testing.assert_array_equal(readObj_faces(baseline), faces)
            a, b = readObj_vert_feats(baseline), readObj_vert_feats(str(path))
            np.testing.assert_allclose(a, b, atol=1.1e-6, rtol=0, equal_nan=False)
            print(name, len(a), "max absolute error", np.abs(a - b).max())


if __name__ == "__main__":
    main()
