# Reference skeleton catalogue

The versioned, automatically downloaded catalogue is independent of the runtime
and Bodies.rbody. It contains only base playable-race SKLB redirects taken from
the redistribution-approved IVCS2, Yet Another Skeleton and NFLB archives.
The catalogue manifest includes package names, authors, versions, source archive
SHA-256 fingerprints, exact game race redirects and their content fingerprints.
It does not install a Penumbra mod or activate skeletons on characters.

The importer still accepts additional locally installed skeleton mods and PMP
archives, and matching built-in and imported options share the same stable ID.
Vanilla and active-game references remain available.

To regenerate from approved original PMP archives, run:

```sh
python scripts/Build-SkeletonCatalogue.py --output distribution/assets/Skeletons.<version>.zip IVCS2.pmp YAS.pmp NFLB.pmp
```

Update distribution/skeletons.json with the version, SHA-256, byte count and
public raw URL for that new catalogue. Do not overwrite an old version's payload.
Only publish reference SKLB files whose redistribution is authorized.
