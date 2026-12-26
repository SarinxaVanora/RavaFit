# Reference skeletons

RavaFit uses two independent rigs when fitting or retargeting. The source rig describes
the original authored motion and guide frames. The target rig supplies the destination
bind pose, bone topology and model armature. Ordinary same-race Convert supports
distinct reference rigs as well as Gender/Race Swap and Animation Porting.

## Local archive setup

In Manage Bodies → Skeletons, import a Penumbra skeleton `.pmp` (or a ZIP with Penumbra
`meta.json`, `default_mod.json` and `group_*.json`). For a RAR download, extract
the PMP first. You can also browse an existing Penumbra mod folder. Nothing is installed or enabled in Penumbra. RavaFit retains only
the base skeleton SKLBs identified by explicit race-specific game redirects and
their local catalogue metadata. Every payload is fingerprinted and reused by
content, not filename. Separate authored options stay separate, including posing
and animation variants. Archives that lack base skeletons are not registered.

- Vanilla: read exact race game skeleton from local game data without applying an
  active Penumbra override.
- Penumbra-resolved: use the current collection's resolved game skeleton; select
  a reference archive if the source or target uses a different rig.
- Imported: exact-race, exact option skeleton from the local library.
- Saved target body: once a reference rig is explicitly selected, **Remember rig
  for selected target bodies** associates it with the body/slot/variant and race.
  Future conversions reuse the saved rig. Conflicting or partial associations
  require explicit choice. Until a match is saved, the UI identifies the active
  game rig fallback; it does not infer a custom rig from body name.

A reference is not a game installation. To use the converted outfit/animation in
game, the destination character must actually have the selected compatible rig.
RavaFit does not activate, overwrite or distribute a third-party custom skeleton.
No arbitrary cross-race fallback occurs for imported rigs. A package may explicitly alias another native header race to a destination game path; such authored aliases are labeled, not silently inferred. Supplemental Body EST
is still resolved through the selected outfit mapping.

## Conversion and validation

LoBoFit's native guide frames are initialized from each selected reference pose.
If same-race rigs differ, the original source-rest GLB and destination-armature
proxy GLB are both retained. The target body uses the same destination armature.
Unweighted extra bones are harmless. Weighted custom controls not explicitly
recognized by the existing guide aliases may use the nearest verified anatomical
ancestor from that exact rig's hierarchy. This affects guide reduction only, not
native bone names or native weights. Unresolved influences remain an error.

Animation retargeting uses authored source and target reference transforms;
embedded authored skeleton metadata is preferred where available. Source scale
keys are replaced by target bind scale (identity for additive scale deltas).
Source and target reference fingerprints include indexed names, hierarchy and pose.
A change of a mapped bone's parent is rejected rather than applying a local-space
retarget to a different hierarchy without proof.

The importer supports the explicit base SKLB redirects in skeleton packages
without hard-coding a family, name or bone count. It doesn't claim that a package's
file names mean every rig fits every body. Physics files and PBD files remain part
of the user's original game setup and are not activated or redistributed by the importer.
