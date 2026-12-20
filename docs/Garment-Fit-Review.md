# Garment fit review

This review uses the Hot Topic chest fixture from the repository. Every target starts from the original eight garment meshes, with RueXB+ Puffy selected as the source. The results apply to this assembly and these body variants.

## What the review found

| Finding | Consequence | Change |
| --- | --- | --- |
| A shortlist of nearest face centres could miss a large triangle under a small detail. | The wrong surface could supply a clearance or weight sample. | Search complete triangle bounds and retain the original face indices. Compare against exhaustive projection in a regression test. |
| One clearance check used an earlier state of the garment. | YAB Medium could fail over six faces even after repair. | Recheck the final triangles at 46 locations per face. Require an enabled audit with mesh results to supersede the earlier check. |
| Body clearance and garment spacing could undo each other. | A successful skin check could coexist with the bra cutting through the outer top. | Recheck source layer relationships and transverse crossings between previously disjoint meshes. Repair the outer piece and repeat seam and clearance checks. |
| Incompatible UV layouts took an independent fitting path. | Bibo+ Small produced 3,821 intersecting triangle pairs between the top and bra in an intermediate trial, despite clearing the body. | Keep the body adapter's mapping when its source vertices match the indexed topology and process garment layers together. Cross-sex bridges and explicit skeleton transfers keep their dedicated paths. |
| Fine trim and rigid pieces were distorted during large resizes. | Short edges stretched and details folded. | Regularise changes in local edges, smooth the displacement of large open panels and give compact pieces room to turn. Use local carrier frames only within distance and displacement limits. |
| An earlier motion check found six contacts in a Neolithe torso twist. | A static success did not predict the posed result. | Complete strict geometry before skinning. Blend compatible close cloth toward its final support while retaining cloth-only influences and the source influence budget. Preserve unchanged encoded rows. |
| Single-option Penumbra writes did not share the transaction used for batches. | Generated options could lose scoped visibility controls. | Route both through the same writer. Validate IMC controls by identifier and parent even when labels match. |

## Export verification

The catalogue audit resolved 49 bodies and 1,096 canonical variants, including 517 chest, 458 leg, 75 hand and 46 foot selections. It resolved 1,134 race entries and read 1,072 distinct referenced model payloads and their material assignments. Canonical geometry had valid face indices and finite positions and weights with positive weight mass on every vertex.

The independent check reopens each saved GLB. FCL queries compare the actual garment triangles against the complete catalogue body without relying on the solver's own sample grid. The script checks all 38,471 garment vertices and 59,398 triangles, materials, UVs, other immutable attributes, the joint list, finite weights and normalisation. Neolithe M includes the supplied target GLB transplant. All other targets are garment-only fits against their selected catalogue surface.

| Target | Minimum rest gap | Body contacts | New mesh pairs | Pose checks clear | New collapsed faces |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neolithe M | 0.461 mm | 0 | 0 | 3/3 | 0 |
| Neolithe NeoBelly SFW M | 0.461 mm | 0 | 0 | 3/3 | 0 |
| YAB Medium | 0.351 mm | 0 | 0 | 3/3 | 0 |
| YAB Yiggle Buff Large | 0.452 mm | 0 | 0 | 3/3 | 0 |
| Bibo+ Small | 0.440 mm | 0 | 0 | 3/3 | 0 |

Each motion test applies a separate rotation in model axes about the inverse bind pivot, with descendants moving together. The tests use the left upper arm at +25° around Z, the left elbow at −45° around X and the upper torso at +15° around Y. They compare the posed garment against the posed body using linear blend skinning. They do not model animation playback, spring physics or other plugins.

The original has 3,572 inter-mesh face contacts across five mesh pairs, including hardware against sleeves. Existing contact pairs are tracked separately. A zero in the new-pair column means no additional pair of previously separate meshes intersected. It cannot rule out a new crossing inside an already overlapping pair or a fold within one mesh. The verifier also records face normals opposed to the original and edge length ratios as inspection signals. A rotated normal alone does not prove a triangle inversion.

A RueXB+ Puffy to RueXB+ Puffy control preserved every garment attribute, including weights, normals and tangents. The unchanged original still intersects the complete catalogue reference at 1,612 face pairs. This control tests fidelity to the input. It does not certify the original against an uncut body.

## Remaining visual risks

The main residual risk is local deformation around the neckline, straps and trim on large reductions. Bibo+ Small had a median edge ratio of 1.00, a 99th percentile of 1.09 and a worst individual edge ratio of 4.64. It warrants a close inspection with the actual textures. The count of contacts between already overlapping meshes increased from 3,572 to 5,220 on YAB Yiggle Buff Large. The current check preserves intentional connections and cannot classify every one of these contacts.

Local checks passed for 234 Python tests, four standalone geometry scripts, the isolated SolverHost health check, 32 .NET tests and the plugin build. The build used the Dalamud references with the development asset check skipped. These are offline checks. No installable runtime was published.

## Reproduce

Use Python 3.12, the pinned dependencies in `runtime/b14_frozen/requirements.txt`, pytest and `python-fcl==0.7.0.11` in a virtual environment. FCL is required only for the offline verifier. The tests used the complete `Bodies.rbody` with SHA-256 `5d8e2b301742e85038cd3ec74dabbe094c7005d37a07f05d48491826a4b8b0a0`. Replace the path below with the local catalogue path if necessary.

```sh
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --catalogue
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case neolithe M --output ../neo
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case neolithe "NeoBelly SFW M" --output ../belly
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case yab Medium --output ../yab
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case yab "Yiggle Buff Large" --output ../buff
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case bibo-plus Small --output ../bibo
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --case ruexb-plus Puffy --output ../identity
python -I scripts/Verify-Garment-Fit.py --rbody ../Bodies.rbody --check-only --output ../neo
dotnet test src/RavaFit.Core.Tests
cd runtime/solver
python -m pytest -q
python test_authored_cross_mesh_assembly.py
python test_dense_vanilla_garment_proxy.py
python test_surface_query_chunking.py
python test_vanilla_full_target_authority.py
python -I server.py --health-json
```

## Release assessment

The change is suitable for review on a separate branch. Full release evidence still needs native model export and reimport, game-side animation and visibility checks, and additional untouched outfits covering lower-body clearance, long gloves, tall boots, skirts and cross-race conversions. A clean rest pose cannot certify an arbitrary outfit, an unseen body or every possible movement.

## Technical references

- [CGAL AABB trees](https://doc.cgal.org/latest/AABB_tree/index.html) for spatial bounds and triangle queries.
- [Sorkine and Alexa, As-Rigid-As-Possible Surface Modeling](https://igl.ethz.ch/projects/ARAP/) for local rotations in mesh deformation. The implementation uses its own anchored edge solve.
- [Khronos glTF 2.0, skinned mesh attributes](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes) for joint and weight encoding.
