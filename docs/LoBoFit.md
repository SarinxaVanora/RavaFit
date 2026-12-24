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

The optional `target_skeleton` field accepts the IVCS v2.3 PMP or a single matching base SKLB. For example, race `0901` reads `chara/human/c0901/skeleton/base/b0001/skl_c0901b0001.sklb` directly inside the archive. No mod installation, extraction to disk or racial scaling file is needed for this geometry test. The target body already comes from its own catalogue entry. The reader only supports the tested 168-joint IVCS inline-name layout in 0031 SKLB files with HK 2014.2.5 data. An unsupported layout, conflicting race or ambiguous base file raises an error.

For other skeletons use `"target_rig_glb": "target-rest.glb"` in place of `target_skeleton`. The IVCS path composes the parent transforms in root-relative model space before mapping to the same 24 frames as the GLB path. It does not transfer skinning weights or change the live player skeleton.

Use original garment geometry and the original bind pose. Supply the target bind pose separately for a race change. All inputs must use the same coordinate convention and scale. Replace paths and selections in this example with the actual inputs.

```json
{
  "source_glb": "source-rest.glb",
  "target_skeleton": "Illusio Vitae Custom Skeletons V2_3.pmp",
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
- With a normal conversion spec, `source_rest_glb` takes precedence for garment and source skeleton, and `target_rig_glb` defaults to `source_glb` when no separate skeleton is supplied. An identical rest frame for a requested race retarget is rejected.
- Specify layers from inside to outside. Choose `torso`, `waist`, `torso_waist` or `all` for each. A later layer may specify `"stitches": [{"inner": 0, "fine": [[3, 4]], "coarse": [[1, 2]]}]`. Each pair uses outer and inner vertex indices in that resolution after preparation. Layer order and connections are explicit.
- The adapter maps FFXIV bind points and body influences into 24 research frames. It splits the coincident lumbar landmarks, uses the midpoint of the two knee landmarks and extrapolates a head tip. Unknown weighted joints fail. These are input assumptions that require validation on each rig family.
- The authors supply paired resolutions with UV sampling tables. Most GLBs have only one resolution. The adapter generates a second one using the same UV domains as described below. Setting `coarse_ratio` to 1 requests source density in both passes.
- New archives record both sets of research frame endpoints. The audit checks these against the supplied skeletons when present. The archive retains input face and corner correspondence for the included triangles. Faces with repeated positions are excluded. Compare `original_index_self_faces` with GLB checks and `self_faces` with the welded solver topology. Crossing counts use transverse triangle intersections. They cannot detect all buried or floating cloth. The gap percentiles measure unsigned nearest distances to the body in model units.
- The optimizer can return signed blend coefficients for its 24 frames. They are internal geometry parameters. Do not copy them into FFXIV joint weights.

## Testing collision contacts

Two optional fields on the FFXIV spec control the second half of the coarse pass and the entire fine pass. The reference benchmark uses the original settings.

| Spec fields | Target point | Refresh interval at 8,000 steps, coarse / fine |
| --- | --- | --- |
| Defaults | Nearest triangle centre | 2,000 / 4,000 |
| `"collision_query": "surface"` | Closest point on a triangle | 2,000 / 4,000 |
| `"collision_query": "surface", "collision_updates": 100` | Closest point on a triangle | 40 / 80 |

The default query is `reference`. The surface option uses Open3D to find the closest triangle and point at each refresh. It uses that triangle's geometric normal and area, with the same signed projection and losses as the reference. Both the collision and fit terms use those contacts. The bone rays, optimizer, original clearance and final displacement are unchanged. Between refreshes the optimizer projects onto the cached tangent plane. Neither mode guarantees collision-free triangles.

The update count defaults to two and must divide half the step count exactly. Run each configuration from the same original input with a fresh output path. New archives record these settings. The audit rejects mismatches and assumes reference settings for older archives. It reports inward vertex counts using projected distance below −0.00001 along the nearest face normal. This helps locate potential penetration on an open mesh, where a normal alone cannot establish solid containment. Check triangle crossings, self-intersections and gap percentiles together.

## UV sampling for a single input mesh

This is a RavaFit preparation step. The [authors’ sampler](https://github.com/MengZephyr/LoBoFit/blob/f7383aab310e5ac8926a4e4a896937413471a419/UV_Rasterization/main.cpp) starts with both meshes and uses triangle coordinates in their shared UV layout. The original research optimizer still consumes its supplied maps for the stock example.

1. Retain the UV at each original face corner when joining reverse coincident edges. Process connected pieces separately. Keep chart seams, open boundaries and ambiguous fans fixed.
2. Remove interior vertices only when the local polygon admits a consistently oriented triangulation using existing corners. Each retained point samples its original vertex exactly. Each removed point samples a coarse triangle using barycentric coordinates in the same UV patch. When that triangle changes, locate its samples again within the affected patch. This prevents jumps between mirrored or overlapping islands.
3. Check the coarse mesh and the untouched fine mesh sampled down and back up. If the requested density fails, try its square root once. At the default ratio this means 1/9, then 1/3. Keep full density for pieces with missing UVs or unsafe maps. Finally recheck the assembled layer and restore pieces that acquire new contacts. This check does not test separate layers against each other.
4. Run both optimizer levels unchanged. The NPZ stores input and coarse faces plus the lifted solution. The lifted solution already includes the coarse optimization. To inspect sampling alone, call `layer.up(layer.down(torch.as_tensor(layer.vertices)))` on a layer returned by `lobofit.ffxiv.prepare`.

## What the controls establish

The earlier nearest-surface map reduced 3,169 fishnet vertices to 366. Mapping straight back introduced 96 self-crossing faces under the original mesh indices and flipped 22 face normals. The new UV map uses 1,099 coarse vertices and 2,070 triangles. The round trip has zero new crossings and zero flips. Its median and 95th-percentile position errors are 0.000444 and 0.003327 model units. The four layers of the Hot Topic chest also passed the sampling check individually, including each layer's disconnected pieces.

The same-body control using source density in both passes had zero transverse body or self-crossings. The median nearest-body gap changed from 0.001998 to 0.008460 model units. This is consistent with the reference collision penalty at 0.008. The final displacement moved zero vertices on this input. An intersection-free result can still change the garment's intended fit.

Use an untouched outfit, known target skeleton, and all layers together before considering a client change. A short run only tests execution. The comparison example and the FFXIV evaluations answer different questions.

## Source spacing experiment for the innermost layer

Set `"clearance": "source_gap"` on the first entry in `lobofit_layers` to try this FFXIV displacement. Leave it out for the authors' displacement. This is a separate experiment from `collision_query`. Both optimizer levels and their signed blending coefficients are unchanged. The two options can be compared on identical input by inspecting the `raw` and `fitted` arrays.

The experiment starts from the raw fine result. It measures the original shortest distance to the source body for each vertex. Vertices closer than 0.02 model units request their original spacing with a 0.002 floor. The solver penalizes changes in edge vectors and curvature relative to an affine transfer of the source. A final pressure solve distributes corrections from both point contacts and crossing triangles over adjacent cloth. These thresholds and iteration limits are experimental FFXIV settings. They are not part of the LoBoFit paper.

Use this on close-fitting cloth only. Loose regions have no inward gap target but may move through the mesh regularizer. The pressure solve is bounded and cannot guarantee separation. Check the audit on every output. Its gap error compares the same vertices before and after fitting, grouped by the dominant research bone of the nearest source body vertex. This grouping is diagnostic only. Signed projections can disagree at open edges or where several faces share a closest point.

### Hot Topic fishnet control

All rows use the original 3,169 vertices of mesh 3.0, torso focus, surface queries, two collision updates and 8,000 iterations at each level. The cross-race rows use the IVCS c0901 skeleton. Counts are affected garment faces. Self-crossings use original model indices.

| Target and sampling | Body crossings before → after | Self-crossings before → after | Median body gap before → after |
| --- | ---: | ---: | ---: |
| YAB Medium, full | 0 → 0 | 0 → 0 | 0.0085 → 0.0022 |
| Neolithe M, full | 0 → 0 | 0 → 0 | 0.0092 → 0.0024 |
| HRBody 3 Medium, full | 28 → 0 | 33 → 0 | 0.0242 → 0.0080 |
| HRBody 3 Medium, UV | 53 → 0 | 14 → 0 | 0.0237 → 0.0082 |

The original median was 0.0020. The full-resolution Roegadyn outer sleeve median remains 0.0091. The nearest-face audit flags two inward projections at full resolution and one with UV sampling. A second triangle query found positive projections at those vertices. Neither result certifies the full outfit, skin weights or motion.

## Checking a layered fit

Run `python -m lobofit.audit spec.json` on the saved geometry. The audit compares each stage with the same garment triangles in the source. It never matches a source body triangle to a target body triangle.

- `body_face_changes` tracks which garment faces crossed the body.
- `self_contacts` separates pairs within one connected piece from contacts between pieces in the same layer. Two intersecting pieces might be a buckle and its band. Connectivity comes from the welded garment, while face adjacency uses the original GLB indices.
- `interfaces` has one row for each earlier layer. `face_pair_changes` tracks exact triangle pairs. `piece_pair_changes` tracks pairs of connected pieces, so a contact moving along a band can retain the same piece pair even if all triangle pairs change.
- `source_neighbours` follows outer vertices originally less than 0.01 model units from that inner layer. It reports shortest distances to the inner layer, independent of the body. The same vertices are measured after fitting, including any that moved away.

All counts use geometric triangles before material cutouts. A crossing is a transverse intersection, not a measurement of visibility, penetration depth, or attachment. A detached accessory can reduce the crossing count. Check the spacing and the assembled silhouette as well.

## Experimental shared assembly

For a layered diagnostic, add this top-level option to the existing input specification.

```json
"assembly": {"guides": 2}
```

This is an FFXIV experiment outside the published algorithm. Omitting the option keeps the ordinary per-layer solve. The guide count selects a prefix of the ordered layers. Choose guides that span the garment. A flat or reflected guide arrangement cannot determine the required positive 3D transform.

The test uses the original YAB Medium chest in this order.

| Layer | Original mesh | Role with two guides |
| --- | --- | --- |
| Bra | 4.0 | Guide, torso focus, source gap clearance |
| Fishnet | 3.0 | Guide, torso focus |
| Tank | 1.0 | Carried with the assembly |
| Hardware | 2.0 to 2.4 | Carried with the assembly |

Only the guides pass through the two LoBoFit optimizer levels. A guide's individual clearance affects the next guide's collision surface. The assembly uses raw fine guide coordinates as landmarks. It fits an area-weighted affine map, then moves all pieces through the same quadratic B-spline field. A spacing pass and contact passes use all layers. Mesh connectivity, vertex order and the original surface remain available for comparison. The grid spacings and iteration limits are experimental constants in game model units. There is no general non-intersection guarantee.

The NPZ retains each guide's individual output, raw and lifted coordinates and signed blending coefficients. Carried layers have source and fitted positions only, with no invented optimizer stages or skin weights. They cannot request individual clearance or stitches. The audit marks each layer as a guide or carried and measures all layers at source and final resolution.

By default the assembly sees all target triangles. To test the effect of a particular surface, add an explicit list of exact target material names inside the assembly option. For example, the HRBody 3 Medium skin-only comparison used this setting.

```json
"assembly": {"guides": 2, "materials": ["/mt_c0901b0001_b.mtrl"]}
```

This selection only affects the shared displacement. It does not remove body geometry or filter the guide solves. The audit always measures against the complete target and reports crossing faces against the selected and excluded materials separately. One garment face can cross both. Never treat a clean subset check as a clean fit against the full target.

### Adaptive spacing and small details

The following is a single experimental configuration for the layer order above. It uses all body materials. Both additions are optional and independent of the reference solver.

```json
"assembly": {"guides": 2, "adaptive": true, "details": {"layer": 3, "max_span": 0.035}}
```

With adaptive spacing, each original garment vertex samples its nearest point on the source body. The median distance from those points to the target surface, divided by 0.02 and capped at one, controls how much of the guide displacement to use. It also interpolates the minimum spacing from 0.001 to 0.003, the push threshold from 0.0007 to 0.002 and the pressure clearance from 0.0005 to 0.0015 in model units. A small change keeps more of the source shape. The contact passes still run. This assumes compatible rest coordinates. A garment-wide median can underestimate a change confined to one region.

The detail layer is a zero-based carried layer. Choose the maximum source bounding-box diagonal in model units for small hardware in that garment. The solver groups touching small parts using triangle crossings and leaves oversized groups flexible. Each eligible group follows a proper rotation about its contact with the larger pieces, or its centre if detached. Uniform scale follows the change in the layer's RMS radius. The solver reduces scale change and then correction strength if contact tests fail.

The tests cover the complete target body even with a material selection. They compare crossing garment faces, inward projections, piece contacts within and across layers, and the number of intersecting faces on each moving group. If retries cannot resolve the conflicts the layer retains its shared fit. These checks use geometric contacts as attachment evidence. They cannot identify every intended seam or prove that a visible buckle is correctly seated. The audit uses the stored float32 output. Assess the images, gap changes, contact identities and within-piece crossings together.

### Garments extending into adjacent body slots

Include every relevant source and target region in the job's `slots` array. A sleeve ending on the hand needs both Chest and Hands, even when the game assigns the item to Chest. By default all selected surfaces participate in the guides and the shared fit. To reproduce a chest guide solve while extending the assembly contact checks to the hands, use the following configuration with both slots present.

```json
"assembly": {
  "guides": 2,
  "guide_slots": ["Chest"],
  "adaptive": true,
  "details": {"layer": 3, "max_span": 0.035}
}
```

The optional guide list applies to both source and target during optimization. The assembly and final audit retain all selected regions. With this option the output records the ordered contact slot names, and the audit checks them against the job. The names alone do not identify the body variant or model revision. Keep the original job and catalogue with each experiment.

### Open edges on an additional body surface

A thin body overlay can end above the skin. At its edge, the closest triangle's plane extends beyond the actual material. Treating the plane as a solid can push sleeves and straps away from the body. To evaluate the alternative contact rule, add `"overlay_contact": true` to the assembly object above. Use the complete target and keep all contact slots. This option is incompatible with a material filter.

The adapter evaluates each body mesh against the others. It considers a mesh an overlay if at least 75% of its distinct positions are within 0.002 model units and project outward by more than 0.000001. The rule needs an open border and a remaining backing surface. It uses no race or material names. Coincident seams are joined for edge counting only. Targets without a qualifying overlay follow the existing path.

Only negative projections with a closest point directly on an open edge or its endpoint use the backing surface for direction and spacing. The pressure calculation reserves an extra 0.007 model units around the rim. The shared displacement still checks all triangles, including the overlay. If residual cuts remain after the bounded corrections or a backing vertex test fails, the assembly retries with the ordinary rule. This is an experimental heuristic for layered geometry. It does not edit the avatar, trim the overlay or certify that an open sheet encloses a volume.

The full audit retains its original crossing and projection counts. When an overlay is detected, each fitted layer also has an `overlay_review`. This second query counts negative projections, the subset witnessed on an open rim, and inward vertices and crossing faces against the remaining body. The two nearest-surface implementations can choose different triangles at an edge. Compare each count to its own baseline. A rim warning alone does not establish that a vertex is beneath the skin.

## Native optional jewellery coverage

Native skin clearance is checked against all actual transplanted anatomical triangles. Only catalogue-excluded piercing material with an authored part attribute covered by the selected body's IMC piercing controls is eligible for optional coverage handling. The actual fitted garment is tested against the attachment's near-skin outward rays. A clearly covered connected jewellery component is suppressed, even when it does not intersect the cloth. Exposed and ambiguous components remain unchanged, with a warning for remaining contacts. The garment is never moulded around jewellery.

The GLB is a complete native-body import placeholder. The final MDL graft proves the selected triangle identities and authored part attributes against the native payload, then degenerates precisely the covered triangle indices, preserving the native vertex/weight streams, part layout, skin and exposed jewellery. The report records the coverage decisions and exact triangle identities. The coverage test is rest-pose geometry, not texture alpha or animated visibility.

## CPU convergence candidate

The production path can stop an optimization phase after two consecutive 250-step windows satisfy limits on actual vertex motion and relative loss change, with a minimum of 750 iterations per phase. It always executes each original bone-ray/contact-refresh phase and retains the reference maximum of 8,000 steps per level with the identical objective and final displacement. Diagnostic and research runs remain fixed-step unless explicitly enabled. Production records actual vs. maximum iterations; a candidate that fails anatomical clearance or introduces self-crossings on initially clean cloth is rerun using the fixed reference schedule from the untouched source. No B14 fallback is used. The full-reference CPU control remains available by setting `adaptive_optimizer: false` in a conversion specification. Acceptance compares geometry, native clearance, immutable weights and topology against fresh fixed-step controls.

The portable fused CPU projection combines the fixed bone-frame position and first-derivative arithmetic without the temporary tensor copies. It retains the reference operation order and Torch's matrix multiply, and checks exact forward/gradient parity locally before enabling; unavailable or incompatible CPU paths use the original projection. Fixed-schedule full-output checks compare the fused result to the reference on both Linux and Windows. Set `RAVAFIT_CPU_PROJECTION=reference` for an explicit diagnostic control.
