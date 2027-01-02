using RavaFit.Core.Animation;
using FFXIVClientStructs.Havok.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using System.Runtime.InteropServices;

namespace RavaFit.Services.Animation;

internal sealed partial class AnimationPapRetargeter
{
    /// <summary>True only for the same authored local bone spaces, including
    /// native indices. A live rig may add extra bones at the end without
    /// changing existing bind transforms or animation scale keys.</summary>
    internal static bool CanPreserveSourcePose(AnimationTargetSkeletonSnapshot source, AnimationTargetSkeletonSnapshot target)
    {
        if (source.Fingerprint == target.Fingerprint) return true;
        if (!source.IsHumanAnimationSkeleton || source.HumanAnimationFamilyKey != target.HumanAnimationFamilyKey
            || source.BoneCount <= 0 || target.BoneCount <= source.BoneCount
            || source.ReferencePoseByIndex.Count != source.BoneCount || target.ReferencePoseByIndex.Count != target.BoneCount
            || source.ParentIndices.Count != source.BoneCount || target.ParentIndices.Count != target.BoneCount)
            return false;
        static bool Near(float a, float b) => float.IsFinite(a) && float.IsFinite(b) && MathF.Abs(a - b) <= 1e-6f;
        for (int i = 0; i < source.BoneCount; i++)
        {
            if (!string.Equals(source.BoneNamesByIndex[i], target.BoneNamesByIndex[i], StringComparison.OrdinalIgnoreCase)
                || source.ParentIndices[i] != target.ParentIndices[i]) return false;
            var a = source.ReferencePoseByIndex[i];
            var b = target.ReferencePoseByIndex[i];
            var sameRotation = Near(a.Rotation.X, b.Rotation.X) && Near(a.Rotation.Y, b.Rotation.Y)
                && Near(a.Rotation.Z, b.Rotation.Z) && Near(a.Rotation.W, b.Rotation.W);
            var oppositeRotation = Near(a.Rotation.X, -b.Rotation.X) && Near(a.Rotation.Y, -b.Rotation.Y)
                && Near(a.Rotation.Z, -b.Rotation.Z) && Near(a.Rotation.W, -b.Rotation.W);
            if ((!sameRotation && !oppositeRotation)
                || !Near(a.Translation.X, b.Translation.X) || !Near(a.Translation.Y, b.Translation.Y) || !Near(a.Translation.Z, b.Translation.Z)
                || !Near(a.Scale.X, b.Scale.X) || !Near(a.Scale.Y, b.Scale.Y) || !Near(a.Scale.Z, b.Scale.Z))
                return false;
        }
        return true;
    }

    /// <summary>The native animation objects here are rebuilt, owned clones.
    /// Never shorten a borrowed source object: the caller restores original
    /// native pointers before releasing its resource.</summary>
    private static unsafe bool TryShortenStartupInMemory(hkaAnimationContainer* container,
        List<SecondaryMotionEvidence> evidence, List<nint> owned, out string failure)
    {
        failure = string.Empty;
        // A single PAP lookup may still have multiple bound animation objects.
        // Unless those represent a single actual playback, guessing the
        // relevant startup pose could silently discard an animation.
        if (container->Animations.Length != 1 || container->Bindings.Length != 1)
        {
            failure = "This animation has more than one bound motion and its startup cannot be removed safely.";
            return false;
        }
        var anim = container->Animations[0].ptr;
        var binding = container->Bindings[0].ptr;
        if (anim == null || binding == null || binding->Animation.ptr != anim
            || binding->BlendHint.Storage != 0 || anim->Type != hkaAnimation.AnimationType.InterleavedAnimation
            || !TryValidateInterleavedFrameLayout(anim, 0, out failure) || anim->NumberOfTransformTracks <= 0)
        {
            if (string.IsNullOrEmpty(failure)) failure = "This animation does not provide an absolute first pose to use for its startup.";
            return false;
        }
        var interleaved = (HkaInterleavedUncompressedAnimation*)anim;
        var trackCount = anim->NumberOfTransformTracks;
        // Two samples at identical pose span precisely one frame of time.
        // A zero-duration or one-sample HKX can be rejected by native playback.
        var first = AsSpan(interleaved->Transforms)[..trackCount];
        var pose = new hkQsTransformf[checked(trackCount * 2)];
        first.CopyTo(pose);
        first.CopyTo(pose.AsSpan(trackCount));
        interleaved->Transforms = CreateOwnedArray<hkQsTransformf>(pose, owned);
        if (anim->NumberOfFloatTracks > 0)
        {
            var floats = new float[checked(anim->NumberOfFloatTracks * 2)];
            var sample = AsSpan(interleaved->Floats)[..anim->NumberOfFloatTracks];
            sample.CopyTo(floats); sample.CopyTo(floats.AsSpan(anim->NumberOfFloatTracks));
            interleaved->Floats = CreateOwnedArray<float>(floats, owned);
        }

        anim->Duration = PapStartupBypass.DurationSeconds;
        // Do not replay loop displacement or annotation-triggered effects on
        // the one-frame hold. The actual loop remains untouched.
        anim->ExtractedMotion = default;
        anim->AnnotationTracks = default;

        var previous = evidence.FirstOrDefault(item => item.BindingIndex == 0);
        evidence.Clear();
        evidence.Add(new(0, AsSpan(binding->TransformTrackToBoneIndices).ToArray(),
            TransformSampleDigest(interleaved), 0, 0, previous?.PreserveAuthoredPose == true,
            previous?.BaseTrackCount ?? trackCount));
        return VerifyShortenedStartup(container, out failure);
    }

    private static unsafe bool VerifyShortenedStartup(hkaAnimationContainer* container, out string failure)
    {
        failure = "The shortened startup did not retain its verified one-frame hold.";
        if (container->Animations.Length != 1 || container->Bindings.Length != 1
            || container->Animations[0].ptr == null) return false;
        var anim = container->Animations[0].ptr;
        if (anim->Type != hkaAnimation.AnimationType.InterleavedAnimation
            || anim->Duration != PapStartupBypass.DurationSeconds
            || anim->NumberOfTransformTracks <= 0 || anim->AnnotationTracks.Length != 0
            || anim->ExtractedMotion.ptr != null) return false;
        var motion = (HkaInterleavedUncompressedAnimation*)anim;
        var tracks = anim->NumberOfTransformTracks;
        if (motion->Transforms.Length != 2 * tracks) return false;
        var first = AsSpan(motion->Transforms)[..tracks];
        var second = AsSpan(motion->Transforms)[tracks..];
        // IEEE equality on the native bytes before save; the serializer later
        // verifies the semantic digest of both frames independently as well.
        if (!MemoryMarshal.AsBytes(first).SequenceEqual(MemoryMarshal.AsBytes(second))) return false;
        var floats = anim->NumberOfFloatTracks;
        if (floats < 0 || motion->Floats.Length != 2 * floats) return false;
        if (floats > 0)
        {
            var samples = AsSpan(motion->Floats);
            if (!MemoryMarshal.AsBytes(samples[..floats]).SequenceEqual(MemoryMarshal.AsBytes(samples[floats..]))) return false;
        }
        failure = string.Empty;
        return true;
    }
}
