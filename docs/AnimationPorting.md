# Player animation ports

RavaFit ports human, non-combat PAP families and writes a new Penumbra mod. It does not edit the original mod or overwrite another generated mod.

For a vanilla port, choose the source animation and its base race, then the target race/gender. **Replace animation** defaults to that same animation's real variant on the selected target race; choose a different supported animation to override it deliberately. The preview lists the exact game PAP redirects. Multi-file emotes retain full/upper-body and start/loop/end roles. The replacement picker checks the selected source against the exact target variants, hiding incompatible phase counts, missing/shared-race PAPs, and incompatible PAP lookup tables. This preflight runs off the UI thread and the conversion repeats the checks; it cannot guarantee in-game Havok playback. Ambiguous multi-entry files and absent/shared-race target PAPs are rejected rather than writing an ineffective or cross-race redirect.

For mod input the authoring skeleton is taken from each actual PAP header (or its embedded reference skeleton), not simply the mod metadata's redirected race. The selected target skeleton is used for bone-name mapping. The conversion retains the source motion's translation/rotation, but deliberately strips source scale modulation: absolute transforms receive the target's own reference scale, additive transforms receive unit scale. The result uses the destination PAP's model ID, variant, lookup names/types, and original source Havok indices/TMB sequence. The indexed animation objects and their bindings are rebuilt together, then the emitted Havok data is reloaded and checked for matching target references and scale keys before the mod can be registered.

## In-game acceptance check

An offline build can verify the managed transform/header/redirect logic, but the actual Havok serializer and game playback execute in Dalamud inside FFXIV:

1. Choose Vanilla → Aback, source Female Midlander, target Female Viera, **same animation on target race** and standard skeleton.
2. Confirm the exact preview targets both `c1801/animation/a0001/bt_common/emote/act_emot13.pap` and `u_act_emot13.pap` if they exist in the installed game. If the game lacks either exact variant, RavaFit must not claim a successful port.
3. Convert freshly from the game's untouched source animation; do not use a previous converted PAP as input.
4. Inspect the generated mod's redirects, enable it for the selected Viera actor's collection, and redraw/replay the emote.
5. Confirm the motion changes, both full and upper variants work, and the target body's proportions stay intact. Repeat with another target animation selection to confirm the output replaces that named emote.


### Player emote catalogue

The installation's live Emote and ActionTimeline sheets define the named emote catalogue, including dances and special emotes. The resolver uses actual installed player-body PAP routes (including shared routes resolved through the game’s PAP load table), follows reachable animation references in TMB actor tracks where available, and discovers job-specific roots from the same game sheet. Whole-emote selections preserve the complete resolved path set; separately labelled standing/seated/upper/additive and explicit start/loop/end choices expose valid replacements for narrower mods. A selected catalogue path set is not expanded by filename similarity; in particular, a single motion cannot accidentally capture another named emote's start/loop variants. Target race and PAP headers/lookup tables remain validated by the conversion path.

Face-only expressions (face-specific skeleton paths rather than a0001 player body PAPs), missing or unresolved player-body routes and incompatible target headers are not claimed as ported; these require different skeleton support. The live catalogue status reports how many named rows resolved. The TMLB chunk/offset interpretation was independently checked against the MIT-licensed VFXEditor TMB format definitions; tests use synthetic timeline bytes and real sheet key patterns, not copyrighted game animation payloads.

## Optional secondary bone physics

Enable **Add skirt physics to animation** and/or **Add tail physics to animation** before pressing Port animations. You may select the same race, native skeleton and replacement animation to bake physics without a race change. On the same exact rig, original authored translation, scale, float and unrelated rotation channels are preserved. Across races the existing reference-pose retarget and scale normalization still apply.

RavaFit evaluates decoded target pose samples, simulates damped inertia for native articulated skirt (`j_sk_*`) and tail (`n_sippo_*` / `j_sippo_*` / `j_tail_*`) chains driven by actual animated pelvis/root movement, with a moving-thigh capsule proximity force for skirts and gravity-relative rest sag for tails. It adds bounded rotation keys to existing secondary tracks or creates missing tracks on the target skeleton, while keeping native bone lengths. Generated displacement and slope fade to zero at both clip boundaries, so a closed source loop remains closed and the authored transition endpoints are not disturbed. This is rig-based secondary motion, not a garment mesh cloth simulation or a guarantee of no clipping.

The output mod is labelled with the requested physics. Upper-body `u_*` companions are retained without adding lower-body channels, and additive-only/static/unsupported clips do not invent motion. If any requested channel has no applicable animated native chain across the selected PAPs, RavaFit reports that and does not register a false-success mod. Adding missing tracks to explicitly partition-bound PAPs currently fails closed, since an exact target partition map is not available. Successful conversion reports the number of baked tracks and any PAPs without all requested channels. The native Havok materialization reload verifies the baked track binding and every semantic transform sample before the new mod can be registered.

Offline tests exercise the actual deterministic transform baker using synthetic native-named hierarchies; real Havok decompression/serialization and playback require FFXIV/Dalamud. In game, test rotating/walking hip movement, skirt leg motion and tail swing on an appropriate native race; confirm unrelated body/face motion and the loop boundary are unchanged.


Tail physics recognizes the actual player skeleton's `n_sippo_a`–`n_sippo_e` chain (and compatible articulated aliases), not only `j_sippo_*` names. It checks the selected loaded rig's parent hierarchy and nonzero reference segment length before enabling the conversion. Miqo'te, Au Ra and Hrothgar have visible vanilla tails; a shared/custom rig on a normally tail-less race can still contain valid tail bones. In that case a modded tail must actually be weighted to those bones to show the animation. No bones or mesh weights are invented. An absent chain is distinguished from a present chain with no usable animated motion.

### Destination and playback binding

The replacement selector exposes the actual physical PAP paths and identifies shared routes, which can affect other actors loading that path. The service validates the selected route again before export. Output names and descriptions identify the actual destination rather than the source mod’s command. When a destination uses a different animation lookup name, both the PAP header and the embedded timeline’s local playback references are rewritten together; unrelated timeline commands and the motion payload are preserved.
