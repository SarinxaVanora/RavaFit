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
        bool vanillaSource = false)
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
        var vanilla = new AnimationSkeletonCandidate(AnimationSkeletonService.StandardChoiceId,
            await LoadOne(sourceCharacter, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false));
        var sourceCandidates = SupportsEvidence(vanilla, evidence)
            ? new[] { vanilla } : await Candidates(sourceCharacter).ConfigureAwait(false);
        var matched = sourceCandidates.Where(candidate => SupportsEvidence(candidate, evidence)).ToArray();
        var standard = matched.FirstOrDefault(c => c.Id == AnimationSkeletonService.StandardChoiceId);
        AnimationSkeletonCandidate? family = standard;
        // Exact embedded/reference equivalence is stronger than a numeric
        // binding count. For unembedded motion, prefer the ordinary game rig
        // when all used indices are valid. Extended, ambiguous indices cannot
        // be guessed: only a uniquely compatible or equivalent source is safe.
        if (family is null && matched.Length > 0)
        {
            family = matched[0];
            if (matched.Skip(1).Any(other => !EquivalentUsedBones(family, other, evidence)))
                throw new InvalidDataException("The animation uses an unknown custom rig. Its original bone order cannot be determined safely.");
        }

        var embedded = evidence.Select(binding => binding.Embedded).OfType<AnimationTargetSkeletonSnapshot>()
            .DistinctBy(snapshot => snapshot.Fingerprint).ToArray();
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
