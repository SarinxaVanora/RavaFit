# Reproducing LoBoFit in RavaFit

This source-only path tests geometry. The client still uses `convert`. The new method has no B14 fitting calls, garment repair passes, game weight writer or MDL export. It shares the GLB reader, catalogue reader and triangle checks with the existing runtime.

## Reference

The code in [reference](../runtime/solver/lobofit/reference) comes from [MengZephyr/LoBoFit at f7383aab](https://github.com/MengZephyr/LoBoFit/tree/f7383aab310e5ac8926a4e4a896937413471a419). See its [BSD license](../runtime/solver/lobofit/reference/LICENSE) and the patent notice in the upstream README. The authors separately note a pending Chinese patent application and make no patent grant.

The single-layer target is the released `Coarse_to_Fine_GarmRefitting.py`. Package imports, device selection, error handling, empty adjacency shapes and progress reporting are adapted for use in a long-lived process. The solver supplies the input meshes, mappings and parameters directly. It retains both optimization levels, the original losses and weighting, and the final normal displacement. Terms computed but unused by the reference script stay out of the objective. No extra self-collision loss is enabled.

For multiple layers we implement [Appendix A.4 of the paper](https://arxiv.org/abs/2605.07450v1) separately. Each finished layer joins the target surface for subsequent solves. Supplied connection pairs preserve original distances to already fitted layers with the paper's factor of 100. The upstream single-layer comparison does not validate this extension.

## Run locally

Use a separate Python 3.12 environment. These commands assume a Linux shell at the RavaFit repository root. Keep the host and upstream runs on the same hardware and package versions.

```sh
python3.12 -m venv .venv-lobo
. .venv-lobo/bin/activate
python -m pip install 'torch>=2.10,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r runtime/solver/lobofit/requirements.txt pytest
export PYTHONPATH="$PWD/runtime/solver:$PWD/runtime/rbody"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q runtime/solver/test_lobofit_reference.py
```

The comparison used CPU PyTorch 2.16.0, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and Open3D CPU 0.19.0. GPU parity has not been evaluated.

### Manneq T-shirt to Mouse

Check out the pinned upstream revision. Extract the [authors' sample](https://drive.google.com/drive/folders/1GywcZ3riuvvxMMseTDF2Ax1cRy3uD_sS?usp=sharing) so that `data/Manneq/WHip_Hop` and `data/target_Avatar/mouse/WHip_Hop` sit under the upstream checkout. Use a clean output directory. Set `UPSTREAM` to the absolute path of that checkout.

```sh
mkdir -p "$UPSTREAM/rst/mouse/TShirt/WHip_Hop/ours/rcc"
(cd "$UPSTREAM/LoBoFit" && python Coarse_to_Fine_GarmRefitting.py)
python -m lobofit.benchmark "$UPSTREAM/data" "$UPSTREAM/check" --reference "$UPSTREAM/rst"
```

The default example uses body frame 51 and shirt frame 50. Both runs use 8,000 coarse and 8,000 fine steps. The checker verifies connectivity and compares saved OBJ coordinates at coarse initialization, coarse result, fine initialization, fine result and final displacement. Absolute tolerance is 0.0000011 in model units, with zero relative tolerance. A short run requires the same iteration counts and collision schedule in both programs.

### FFXIV

Use original garment geometry and the original bind pose. Supply the target bind pose separately for a race change. All inputs must use the same coordinate convention and scale. Replace paths and selections in this example with the actual inputs.

```json
{
  "source_glb": "source-rest.glb",
  "target_rig_glb": "target-rest.glb",
  "race_skeleton_retarget": true,
  "slots": [{
    "slot": "Chest",
    "source": {"rbody": "Bodies.rbody", "body": "yab", "variant": "Medium"},
    "target": {"rbody": "Bodies.rbody", "body": "hrbody-3", "variant": "Medium"},
    "source_race_code": "0201",
    "target_race_code": "0901"
  }],
  "lobofit_layers": [{"meshes": ["mesh 3.0"], "focus": "torso"}],
  "steps": 8000,
  "output_geometry": "fishnet.npz"
}
```

```sh
python -m lobofit fishnet.json
python -m lobofit.audit fishnet.json
```

Alternatively, send one line to `python -Iu runtime/solver/server.py` from this checkout.

```json
{"id":1,"method":"lobofit_geometry","payload":{"spec":"fishnet.json"}}
```

- Paths resolve from the process working directory. A new NPZ filename is required for each run. Use the original spec and unchanged inputs for the read-only audit.
- With a normal conversion spec, `source_rest_glb` takes precedence for garment and source skeleton, and `target_rig_glb` defaults to `source_glb`. An identical rest frame for a requested race retarget is rejected.
- Specify layers from inside to outside. Choose `torso`, `waist`, `torso_waist` or `all` for each. A later layer may specify `"stitches": [{"inner": 0, "fine": [[3, 4]], "coarse": [[1, 2]]}]`. Each pair uses outer and inner vertex indices in that resolution after preparation. Layer order and connections are explicit.
- The adapter maps FFXIV bind points and body influences into 24 research frames. It splits the coincident lumbar landmarks, uses the midpoint of the two knee landmarks and extrapolates a head tip. Unknown weighted joints fail. These are input assumptions that require validation on each rig family.
- The authors supply paired resolutions with UV sampling tables. For GLBs lacking a second resolution, RavaFit pairs reversed coincident boundary edges within each mesh and builds component-local barycentric maps using quadric reduction. The default face ratio is 1/9. A component stays at source resolution if the proxy fails topology checks or a down/up round trip flips faces or introduces self-intersections. Setting `coarse_ratio` to 1 on a layer requests this explicitly. Both optimization stages still run.
- The archive retains input face and corner correspondence for the included triangles. Faces with repeated positions are excluded. Compare `original_index_self_faces` with GLB checks and `self_faces` with the welded solver topology. Crossing counts use transverse triangle intersections. They cannot detect all buried or floating cloth. The gap percentiles measure unsigned nearest distances to the body in model units.
- The optimizer can return signed blend coefficients for its 24 frames. They are internal geometry parameters. Do not copy them into FFXIV joint weights.

## What the controls establish

In the YAB Medium Hot Topic fishnet control, the first generated map reduced 3,169 vertices to 366. Mapping straight back without any optimization introduced 96 self-crossing faces under the original mesh indices and flipped 22 face normals. The sampling check now keeps that component at 3,169 vertices. The round trip is exact.

The full same-body run at this resolution had zero transverse body or self-crossings. The median nearest-body gap changed from 0.001998 to 0.008460 model units. This is consistent with the reference collision penalty at 0.008. The final displacement moved zero vertices on this input. An intersection-free result can still change the garment's intended fit.

Use an untouched outfit, known target skeleton, and all layers together before considering a client change. A short run only tests execution. The comparison example and the FFXIV evaluations answer different questions.
