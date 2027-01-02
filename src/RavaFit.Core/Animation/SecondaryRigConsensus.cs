using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Core.Animation;

/// <summary>A same-rig interleaved physics edit may carry unrelated original
/// samples untouched only when all candidate rigs agree on native bone
/// identity/hierarchy and all physics-dependent bind transforms exactly.</summary>
public static class SecondaryRigConsensus
{
    public static bool Matches(IReadOnlyList<string?> a, IReadOnlyList<short> aParents, IReadOnlyList<Pose> aRest,
        IReadOnlyList<string?> b, IReadOnlyList<short> bParents, IReadOnlyList<Pose> bRest,
        IReadOnlyList<short> tracks, SecondaryMotionOptions physics, bool allowBoundReferenceDifferences = false)
    {
        if (physics == SecondaryMotionOptions.None || a.Count != aParents.Count || b.Count != bParents.Count
            || a.Count != aRest.Count || b.Count != bRest.Count || tracks.Any(i => i < -1 || i >= a.Count || i >= b.Count))
            return false;
        int[] requiredA, requiredB;
        try
        {
            requiredA = SecondaryMotionBaker.RequiredPoseBones(a, aParents, physics);
            requiredB = SecondaryMotionBaker.RequiredPoseBones(b, bParents, physics);
        }
        catch (InvalidDataException) { return false; }
        if (requiredA.Length == 0 || !requiredA.ToHashSet().SetEquals(requiredB)) return false;
        bool Identity(int index) => index < a.Count && index < b.Count
            && !string.IsNullOrWhiteSpace(a[index]) && string.Equals(a[index], b[index], StringComparison.OrdinalIgnoreCase)
            && aParents[index] == bParents[index];
        foreach (int track in tracks)
            for (int i = track; i >= 0; i = aParents[i])
                if (!Identity(i)) return false;
        var bound = tracks.Where(i=>i>=0).Select(i=>(int)i).ToHashSet();
        foreach (int index in requiredA)
        {
            if (!Identity(index)) return false;
            // Only the independently decoded and baked comparison may use
            // this mode: authored binding samples replace these reference
            // transforms, but their effect on the physics still needs proof.
            if (allowBoundReferenceDifferences && bound.Contains(index)) continue;
            var x = aRest[index]; var y = bRest[index];
            // Exact semantic components: even tiny differences in the
            // physics driver's bind transforms may affect generated keys.
            if (x.Translation != y.Translation || x.Scale != y.Scale
                || (x.Rotation != y.Rotation && x.Rotation != -y.Rotation))
                return false;
        }
        return true;
    }
}
