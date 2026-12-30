namespace RavaFit.Core.Skeletons;

public sealed record RigEvidence(string Identity, IReadOnlyCollection<string> Bones);

/// <summary>Decisions use actual native bone sets, never display names or
/// inferred body family labels. Distinct equally plausible rig transforms
/// are not interchangeable merely because their bone names match.</summary>
public static class AutomaticRigPolicy
{
    public static bool Covers(RigEvidence evidence, IEnumerable<string> required)
    {
        var available = evidence.Bones.ToHashSet(StringComparer.Ordinal);
        return required.All(available.Contains);
    }

    public static RigEvidence? Saved(IEnumerable<RigEvidence> saved, IEnumerable<string> required)
    {
        var matches = saved.Where(candidate => Covers(candidate, required))
            .DistinctBy(candidate => candidate.Identity, StringComparer.Ordinal).ToArray();
        if (matches.Length > 1)
            throw new InvalidOperationException("Selected target body variants have conflicting compatible saved reference skeletons.");
        return matches.SingleOrDefault();
    }

    public static async Task<RigEvidence?> SelectAsync(IReadOnlyCollection<string> required,
        IEnumerable<string> savedChoices, IEnumerable<string> exactRaceFallbacks, bool vanillaOnly,
        Func<string, Task<RigEvidence?>> inspect)
    {
        // Lazy evaluation keeps ordinary checks cheap and ensures a broad
        // bundled skeleton can never override a supported active/saved rig.
        if (!vanillaOnly)
        {
            var saved = new List<RigEvidence>();
            foreach (var choice in savedChoices)
                if (await inspect(choice).ConfigureAwait(false) is { } candidate) saved.Add(candidate);
            if (Saved(saved, required) is { } remembered) return remembered;
            if (await inspect(SkeletonLibrary.Resolved).ConfigureAwait(false) is { } active && Covers(active, required))
                return active;
        }
        if (await inspect(SkeletonLibrary.Vanilla).ConfigureAwait(false) is { } vanilla && Covers(vanilla, required))
            return vanilla;
        if (vanillaOnly) return null;
        var fallback = new List<RigEvidence>();
        foreach (var choice in exactRaceFallbacks)
            if (await inspect(choice).ConfigureAwait(false) is { } candidate) fallback.Add(candidate);
        return Fallback(fallback, required);
    }

    public static RigEvidence? Fallback(IEnumerable<RigEvidence> candidates, IEnumerable<string> required)
    {
        var needs = required.ToHashSet(StringComparer.Ordinal);
        var compatible = candidates.Where(candidate => Covers(candidate, needs))
            .DistinctBy(candidate => candidate.Identity, StringComparer.Ordinal)
            .Select(candidate => (Candidate: candidate, Extra: candidate.Bones.Distinct(StringComparer.Ordinal).Count(bone => !needs.Contains(bone))))
            .OrderBy(candidate => candidate.Extra).ToArray();
        if (compatible.Length == 0) return null;
        if (compatible.Length > 1 && compatible[0].Extra == compatible[1].Extra)
            throw new InvalidOperationException("Multiple distinct reference skeletons match the model's bone evidence equally well; no exact rig can be inferred safely.");
        return compatible[0].Candidate;
    }
}
