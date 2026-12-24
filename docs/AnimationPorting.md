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
