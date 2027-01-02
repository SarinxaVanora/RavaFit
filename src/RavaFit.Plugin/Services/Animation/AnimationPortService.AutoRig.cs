using RavaFit.Core.Animation;
using RavaFit.Core.Models;
using RavaFit.Core.Skeletons;

namespace RavaFit.Services.Animation;

internal sealed record AnimationSkeletonCandidate(string Id, IReadOnlyList<AnimationTargetSkeletonSnapshot> Skeletons);

internal sealed record AnimationSkeletonPair(IReadOnlyList<AnimationTargetSkeletonSnapshot> Source,
    IReadOnlyList<AnimationTargetSkeletonSnapshot> Target);

internal sealed partial class AnimationPortService
{
    internal async Task<AnimationSkeletonPair> GetAutomaticSkeletonPairAsync(string sourcePap,
        CharacterRaceIdentity mappedSourceCharacter, CharacterRaceIdentity targetCharacter,
        Dictionary<string, IReadOnlyList<AnimationSkeletonCandidate>> cache, CancellationToken token,
        bool vanillaSource = false, SecondaryMotionOptions sameRigPhysics = SecondaryMotionOptions.None, bool sameRigPhysicsIsLoop = false)
    {
        var header = PapTargetHeader.Read(await File.ReadAllBytesAsync(sourcePap, token).ConfigureAwait(false));
        var sourceCharacter = CharacterRaceCatalog.FromCode(header.RaceCode)
            ?? throw new InvalidDataException("The animation was made for an unsupported character.");
        if (sourceCharacter.Code != mappedSourceCharacter.Code)
            _log.Debug("Animation is mapped for {Mapped}, but authored on {Actual}.", mappedSourceCharacter.Code, sourceCharacter.Code);

        if (vanillaSource)
        {
            return new(await LoadOne(sourceCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false),
                await LoadOne(targetCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false));
        }

        var evidence = await _retargeter.InspectRigEvidenceAsync(sourcePap, token).ConfigureAwait(false);
        var embedded = evidence.Select(binding => binding.Embedded).OfType<AnimationTargetSkeletonSnapshot>()
            .DistinctBy(snapshot => snapshot.Fingerprint).ToArray();
        if (sourceCharacter.Code == targetCharacter.Code && sameRigPhysics != SecondaryMotionOptions.None
            && evidence.All(b => b.Embedded is { } e && e.ParentIndices.Count == e.BoneCount
                && e.ReferencePoseByIndex.Count == e.BoneCount))
        {
            // This is an in-place edit, not a retarget. Actual embedded
            // source/reference poses trump catalogue family guesses.
            _log.Debug("Same-rig physics uses the animation's complete embedded skeleton evidence.");
            return new(embedded, embedded);
        }
        var vanilla = new AnimationSkeletonCandidate(AnimationSkeletonService.StandardChoiceId,
            await LoadOne(sourceCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false));
        bool clearlyStandard = evidence.All(binding => binding.Embedded is not null
            || string.IsNullOrWhiteSpace(binding.BindingName)
            || XivAnimationSkeletonIdentity.NormalizeHumanAnimationFamilyKey(binding.BindingName).Length != 0
            || CandidateSnapshot(vanilla, binding) is { } native &&
                (native.NormalizedSkeletonName == XivAnimationSkeletonIdentity.NormalizeSkeletonKey(binding.BindingName)
                    || native.BoneNameToIndex.ContainsKey(XivAnimationSkeletonIdentity.NormalizeSkeletonKey(binding.BindingName))));
        var sourceCandidates = SupportsEvidence(vanilla, evidence) && clearlyStandard
            ? new[] { vanilla } : await Candidates(sourceCharacter).ConfigureAwait(false);
        var matched = sourceCandidates.Where(candidate => SupportsEvidence(candidate, evidence)).ToArray();
        // A custom authored skeleton name is more direct evidence than the
        // generic index-count/base fallback. Only use an explicit skeleton
        // name, never a common marker bone or an inferred family alias.
        var explicitMatches = matched;
        foreach (var binding in evidence.Where(b => b.Embedded is null))
        {
            var name = XivAnimationSkeletonIdentity.NormalizeSkeletonKey(binding.BindingName);
            if (name.Length == 0 || XivAnimationSkeletonIdentity.NormalizeHumanAnimationFamilyKey(binding.BindingName).Length != 0
                || matched.Any(c => CandidateSnapshot(c, binding)?.BoneNameToIndex.ContainsKey(name) == true)) continue;
            var exact = matched.Where(c => CandidateSnapshot(c, binding)?.NormalizedSkeletonName == name).ToArray();
            if (exact.Length > 0) explicitMatches = explicitMatches.Where(exact.Contains).ToArray();
        }
        if (matched.Length > 0 && explicitMatches.Length == 0)
            throw new InvalidDataException("The animation's custom skeleton bindings name incompatible rigs.");
        matched = explicitMatches;
        var standard = matched.FirstOrDefault(c => c.Id == AnimationSkeletonService.StandardChoiceId);
        AnimationSkeletonCandidate? family = standard;
        // Exact embedded/reference equivalence is stronger than a numeric
        // binding count. For unembedded motion, prefer the ordinary game rig
        // when all used indices are valid. Extended, ambiguous indices cannot
        // be guessed: only a uniquely compatible or equivalent source is safe.
        if (family is null && matched.Length > 0)
        {
            family = matched[0];
            bool usedEquivalent = matched.Skip(1).All(other => EquivalentUsedBones(family, other, evidence));
            bool sameRacePhysics = sourceCharacter.Code == targetCharacter.Code && sameRigPhysics != SecondaryMotionOptions.None;
            bool needsPhysicsConsensus = sameRacePhysics && matched.Length > 1;
            bool physicsConsensus = !needsPhysicsConsensus || matched.Skip(1)
                .All(other => EquivalentPhysicsEdit(family, other, evidence, sameRigPhysics));
            if (!usedEquivalent || !physicsConsensus)
            {
                // Same-race physics on an interleaved clip retains the original
                // track indices and local samples; no source bind retargeting or
                // compression decode is needed. It is safe only if every
                // plausible rig agrees on every native bound index/hierarchy
                // and all actual physics-dependent reference transforms.
                bool consensus = sameRacePhysics && physicsConsensus
                    && evidence.All(binding => binding.Interleaved && binding.Embedded is null);
                // A compressed clip may depend on a candidate's reference
                // pose even when the native index map is agreed. The existing
                // editor reader independently opens and decodes each candidate
                // in its own unchanged rig, and accepts only a single absolute
                // clip. Require bit-identical authored transforms and floats
                // from every plausible decoder before certifying any candidate.
                // Bound reference transforms may differ between plausible
                // rigs. The unbound physics references, native names/parents
                // and chain indices must still match exactly; test the effect
                // of bound bind differences with the same actual baker.
                bool compressedConsensus = !consensus && sameRacePhysics
                    && evidence.Count == 1 && !evidence[0].Interleaved && evidence[0].Embedded is null
                    && matched.Skip(1).All(other => EquivalentPhysicsEdit(family,other,evidence,sameRigPhysics,
                        allowBoundReferenceDifferences:true))
                    && await DecodedCandidatesAgreeAsync(matched).ConfigureAwait(false);
                consensus |= compressedConsensus;
                if (!consensus)
                {
                    _log.Warning("Animation rig ambiguity for {Path}: bindings [{Bindings}], candidates [{Candidates}].",
                        sourcePap, string.Join(", ", evidence.Select(b => $"{b.BindingName} ({b.Bones.Count} tracks, max {b.Bones.Max()})")),
                        string.Join(", ", matched.Select(c => c.Id)));
                    throw new InvalidDataException("The animation matches several different custom rigs. Its original bone order or reference pose cannot be determined safely.");
                }
                // Prefer the player's native live candidate when it is one of
                // the consensus-certified choices; no active rig is guessed.
                family = matched.FirstOrDefault(c => c.Id == AnimationSkeletonService.CurrentChoiceId) ?? family;
                if (compressedConsensus)
                {
                    // Use precisely the single snapshot that was independently
                    // decoded, rather than allowing another snapshot from the
                    // same family to win the later native lookup.
                    var verified = CandidateSnapshot(family,evidence[0])!;
                    _log.Debug("Compressed same-rig physics is supported by identical decoded motion and bounded physics parity across all matching rigs.");
                    return new(new[] {verified},new[] {verified});
                }
                _log.Debug("Same-rig physics is supported by identical native track and physics dependency evidence across all matching rigs.");
            }
        }

        IReadOnlyList<AnimationTargetSkeletonSnapshot> source;
        if (family is not null)
            source = embedded.Concat(family.Skeletons).DistinctBy(snapshot => snapshot.Fingerprint).ToArray();
        else if (evidence.All(binding => binding.Embedded is not null))
            source = embedded;
        else
            throw new InvalidDataException("The animation's original rig could not be identified safely.");

        IReadOnlyList<AnimationTargetSkeletonSnapshot> target;
        var uniquelyMatchedFamily = matched.Length == 1 || standard is not null;
        if (sourceCharacter.Code == targetCharacter.Code)
            target = family?.Skeletons ?? source;
        else if (family is not null && uniquelyMatchedFamily && family.Id != AnimationSkeletonService.CurrentChoiceId)
        {
            // Preserve the same reference family for the destination race.
            // A family can legitimately omit a race; its standard native rig
            // then receives the representable tracks and drops unavailable ones.
            target = _skeletons.GetChoices(targetCharacter).Any(c => c.Id == family.Id)
                ? await LoadOne(targetCharacter, family.Id).ConfigureAwait(false)
                : await LoadOne(targetCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false);
        }
        else
            target = await LoadOne(targetCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false);
        _log.Debug("Automatic animation rig from {Source} ({Family}) to {Target}.",
            sourceCharacter.Code, family?.Id ?? "embedded", targetCharacter.Code);
        return new(source, target);

        async Task<bool> DecodedCandidatesAgreeAsync(IReadOnlyList<AnimationSkeletonCandidate> candidates)
        {
            // Equivalent fingerprints need only one native decode. Limit the
            // fallback to the same single snapshot used by native resolution.
            // An unidentifiable or unreadable candidate cannot be ignored:
            // it could be the actual source.
            EditableAnimationTimeline? first = null, firstPhysics = null;
            var seen = new HashSet<string>(StringComparer.Ordinal);
            // Compare against the same candidate that will be selected below,
            // keeping every alternative within the declared output bound.
            foreach (var candidate in candidates.OrderBy(c=>c.Id==AnimationSkeletonService.CurrentChoiceId ? 0 : 1))
            {
                token.ThrowIfCancellationRequested();
                var snapshot = CandidateSnapshot(candidate,evidence[0]);
                if (snapshot is null) return false;
                if (!seen.Add(snapshot.Fingerprint)) continue;
                try
                {
                    var timeline = await _retargeter.LoadEditorTimelineAsync(sourcePap,
                        new[] {snapshot}, new[] {snapshot}, header, token).ConfigureAwait(false);
                    if (!timeline.TrackBoneIndices.SequenceEqual(evidence[0].Bones)
                        || (first is not null && !timeline.DecodedMotionEquals(first))) return false;
                    var physics = timeline.PreviewPhysics(sameRigPhysics,sameRigPhysicsIsLoop);
                    if (first is not null && !EditableAnimationTimeline.PhysicsPreviewsAgree(first,timeline,
                        firstPhysics!,physics,sameRigPhysics)) return false;
                    first ??= timeline;
                    firstPhysics ??= physics;
                }
                catch (Exception ex) when (ex is InvalidDataException or InvalidOperationException or IOException)
                {
                    _log.Debug(ex,"Could not prove compressed animation decode for candidate {Id}.",candidate.Id);
                    return false;
                }
            }
            return first is not null;
        }

        async Task<IReadOnlyList<AnimationTargetSkeletonSnapshot>> LoadOne(CharacterRaceIdentity character, string id)
        {
            if (cache.TryGetValue(character.Code, out var saved)
                && saved.FirstOrDefault(candidate => candidate.Id == id) is { } entry)
                return entry.Skeletons;
            var snapshots = await _skeletons.LoadAsync(character, id, token).ConfigureAwait(false);
            if (snapshots.Count == 0) throw new InvalidDataException("No matching character rig was found.");
            var all = cache.GetValueOrDefault(character.Code) ?? [];
            cache[character.Code] = all.Append(new AnimationSkeletonCandidate(id, snapshots)).ToArray();
            return snapshots;
        }

        async Task<IReadOnlyList<AnimationSkeletonCandidate>> Candidates(CharacterRaceIdentity character)
        {
            var choices = _skeletons.GetChoices(character)
                .OrderBy(choice => choice.Id == AnimationSkeletonService.StandardChoiceId ? 0
                    : choice.Id == AnimationSkeletonService.CurrentChoiceId ? 2 : 1)
                .ThenBy(choice => choice.Id, StringComparer.Ordinal).ToArray();
            foreach (var choice in choices)
            {
                token.ThrowIfCancellationRequested();
                try { await LoadOne(character, choice.Id).ConfigureAwait(false); }
                catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException)
                {
                    _log.Debug(ex, "Could not load candidate animation rig {Id} for {Race}.", choice.Id, character.Code);
                }
            }
            var loaded = cache.GetValueOrDefault(character.Code) ?? [];
            return choices.Select(choice => loaded.FirstOrDefault(candidate => candidate.Id == choice.Id))
                .OfType<AnimationSkeletonCandidate>().ToArray();
        }
    }

    private static bool SupportsEvidence(AnimationSkeletonCandidate candidate, IReadOnlyList<AnimationBindingRigEvidence> evidence)
        => evidence.All(binding => CandidateSnapshot(candidate, binding) is not null);

    private static AnimationTargetSkeletonSnapshot? CandidateSnapshot(AnimationSkeletonCandidate candidate,
        AnimationBindingRigEvidence binding)
    {
        var valid = candidate.Skeletons.Where(snapshot => binding.Bones.All(index => index < snapshot.BoneCount)
            && snapshot.ReferencePoseByIndex.Count == snapshot.BoneCount).ToArray();
        if (binding.Embedded is { } embedded)
            return valid.FirstOrDefault(snapshot => EquivalentSkeleton(snapshot, embedded));
        var name = XivAnimationSkeletonIdentity.NormalizeSkeletonKey(binding.BindingName);
        var family = XivAnimationSkeletonIdentity.NormalizeHumanAnimationFamilyKey(binding.BindingName);
        var exact = valid.Where(snapshot => snapshot.NormalizedResourceName == name || snapshot.NormalizedSkeletonName == name).ToArray();
        if (exact.Length == 1) return exact[0];
        var matching = valid.Where(snapshot => !string.IsNullOrWhiteSpace(family) && snapshot.HumanAnimationFamilyKey == family
            || !string.IsNullOrEmpty(name) && snapshot.BoneNameToIndex.ContainsKey(name)).ToArray();
        if (matching.Length == 1) return matching[0];
        // Some vanilla/interleaved PAPs use a generic root label. Only a
        // single candidate base skeleton can be considered; never substitute
        // an unrelated partial skeleton whose bones merely happen to fit.
        return valid.Length == 1 && !family.StartsWith("human-partial:", StringComparison.Ordinal)
            && valid[0].HumanAnimationFamilyKey == "human-base" ? valid[0] : null;
    }

    private static bool EquivalentSkeleton(AnimationTargetSkeletonSnapshot a, AnimationTargetSkeletonSnapshot b)
        => a.Fingerprint == b.Fingerprint || a.BoneCount == b.BoneCount
            && Enumerable.Range(0, a.BoneCount).All(index => EquivalentBone(a, b, index));

    private static bool EquivalentUsedBones(AnimationSkeletonCandidate a, AnimationSkeletonCandidate b,
        IReadOnlyList<AnimationBindingRigEvidence> evidence)
        => evidence.All(binding => CandidateSnapshot(a, binding) is { } x && CandidateSnapshot(b, binding) is { } y
            && binding.Bones.Where(index => index >= 0).All(index => EquivalentBone(x, y, index)));

    private static bool EquivalentPhysicsEdit(AnimationSkeletonCandidate a, AnimationSkeletonCandidate b,
        IReadOnlyList<AnimationBindingRigEvidence> evidence, SecondaryMotionOptions physics,
        bool allowBoundReferenceDifferences = false)
        => evidence.All(binding => CandidateSnapshot(a, binding) is { } x && CandidateSnapshot(b, binding) is { } y
            && string.Equals(x.SkeletonName, y.SkeletonName, StringComparison.Ordinal)
            && SecondaryRigConsensus.Matches(x.BoneNamesByIndex, x.ParentIndices,
                x.ReferencePoseByIndex.Select(ToPhysicsPose).ToArray(),
                y.BoneNamesByIndex, y.ParentIndices, y.ReferencePoseByIndex.Select(ToPhysicsPose).ToArray(),
                binding.Bones, physics,allowBoundReferenceDifferences));

    private static AnimationRetargetMath.Pose ToPhysicsPose(FFXIVClientStructs.Havok.Common.Base.Math.QsTransform.hkQsTransformf t)
        => new(new(t.Translation.X, t.Translation.Y, t.Translation.Z),
            new(t.Rotation.X, t.Rotation.Y, t.Rotation.Z, t.Rotation.W), new(t.Scale.X, t.Scale.Y, t.Scale.Z));

    private static bool EquivalentBone(AnimationTargetSkeletonSnapshot a, AnimationTargetSkeletonSnapshot b, int index)
    {
        if (index >= a.BoneCount || index >= b.BoneCount || index >= a.ReferencePoseByIndex.Count || index >= b.ReferencePoseByIndex.Count
            || !string.Equals(a.BoneNamesByIndex[index], b.BoneNamesByIndex[index], StringComparison.OrdinalIgnoreCase)
            || !string.Equals(a.ParentBoneName(index), b.ParentBoneName(index), StringComparison.OrdinalIgnoreCase)) return false;
        var x = a.ReferencePoseByIndex[index]; var y = b.ReferencePoseByIndex[index];
        static bool Close(float x, float y) => MathF.Abs(x - y) <= 1e-5f;
        bool rotation = (Close(x.Rotation.X, y.Rotation.X) && Close(x.Rotation.Y, y.Rotation.Y)
            && Close(x.Rotation.Z, y.Rotation.Z) && Close(x.Rotation.W, y.Rotation.W))
            || (Close(x.Rotation.X, -y.Rotation.X) && Close(x.Rotation.Y, -y.Rotation.Y)
            && Close(x.Rotation.Z, -y.Rotation.Z) && Close(x.Rotation.W, -y.Rotation.W));
        return rotation && Close(x.Translation.X, y.Translation.X) && Close(x.Translation.Y, y.Translation.Y)
            && Close(x.Translation.Z, y.Translation.Z) && Close(x.Scale.X, y.Scale.X)
            && Close(x.Scale.Y, y.Scale.Y) && Close(x.Scale.Z, y.Scale.Z);
    }
}
