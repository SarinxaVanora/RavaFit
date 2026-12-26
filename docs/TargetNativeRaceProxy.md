# Target-native race proxy

The geometry solver operates on the untouched source-rest garment and the
selected target body. A race-swap model does not require an identical body
physics rig on both races. The application first exports the actual source and
target armatures. If a distinct target rig lacks positively weighted anatomical
controls, the runtime constructs a target-native proxy:

- The source-rest model stays unchanged and is the geometry correspondence
  authority. The proxy uses the exact target hierarchy and inverse binds.
- Source-body weighted controls (or certified IVCS/YAS anatomical controls) can
  move their mass to a verified shared anatomical ancestor. A missing unrelated
  cloth/attachment joint still fails closed. A zero-weight source table entry
  need not exist in the target.
- The proxy does not modify positions, indices, UVs, materials or surviving
  native weight mass. The fitter validates correspondence again.
- Only retired weight mass is eligible for local target-body donor adjustment,
  with source boundaries retained and target motion improvement required.
- Rebuilt native MDLs are checked against the exact target skeleton before
  writing the race option. The existing content guard remains unchanged.

Ordinary fits and race swaps with all required joints on both rigs do not use
this path. No LoBoFit geometry optimization parameters or algorithms change.

The synthetic packaged RPC test uses the actual distributed IVCS2 Lalafell rest
transforms with optional controls removed to deliberately exercise the missing
bone path; it does not claim to reproduce a specific player's active skeleton.
