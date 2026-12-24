using System.Numerics;

namespace RavaFit.Core.Animation;

/// <summary>Managed transform math shared by PAP retargeting and offline regression tests.</summary>
public static class AnimationRetargetMath
{
    public readonly record struct Pose(Vector3 Translation, Quaternion Rotation, Vector3 Scale);

    /// <summary>
    /// Retain rotation/translation animation relative to the source rig, using the selected target's
    /// own rest translation/rotation and bind scale. Source scale keys are deliberately neutralized:
    /// absolute target bind scale for ordinary tracks, identity delta for additive tracks.
    /// </summary>
    public static Pose Retarget(Pose animated, Pose sourceRest, Pose targetRest, bool additive = false)
    {
        var sourceRotation = Normalize(sourceRest.Rotation);
        var targetRotation = Normalize(targetRest.Rotation);
        var animatedRotation = Normalize(animated.Rotation);
        var delta = Normalize(targetRotation * Quaternion.Inverse(sourceRotation));
        var sourceLength = sourceRest.Translation.Length();
        var targetLength = targetRest.Translation.Length();
        var ratio = sourceLength > 1e-5f && targetLength > 1e-5f
            ? Math.Clamp(targetLength / sourceLength, 0.20f, 5.00f) : 1f;

        if (additive)
        {
            // Additive tracks are offsets, not absolute poses. Do not add target rest
            // values a second time; express the rotation delta in the target basis.
            return new Pose(Vector3.Transform(animated.Translation * ratio, delta),
                Normalize(delta * animatedRotation * Quaternion.Inverse(delta)), Vector3.One);
        }

        return new Pose(
            targetRest.Translation + Vector3.Transform((animated.Translation - sourceRest.Translation) * ratio, delta),
            Normalize(delta * animatedRotation),
            targetRest.Scale);
    }

    private static Quaternion Normalize(Quaternion q)
    {
        var length = q.LengthSquared();
        return float.IsFinite(length) && length > 1e-16f ? Quaternion.Normalize(q) : Quaternion.Identity;
    }
}
