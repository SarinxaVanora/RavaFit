using System.Numerics;
using RavaFit.Core.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;

namespace RavaFit.Services.Animation;

internal sealed partial class AnimationPapRetargeter
{
    private static unsafe bool TryMakeSeamlessLoop(hkaAnimation* animation, BindingPatchPlan patch,
        List<nint> allocatedBuffers, out string failure)
    {
        failure = string.Empty;
        if (animation == null || animation->Type != hkaAnimation.AnimationType.InterleavedAnimation
            || !TryValidateInterleavedFrameLayout(animation, patch.BindingIndex, out failure))
        {
            if (failure.Length == 0) failure = "This animation cannot be sampled safely.";
            return false;
        }
        if (animation->ExtractedMotion.ptr != null)
        {
            failure = "This animation contains separate root movement that RavaFit cannot safely make repeating.";
            return false;
        }
        var interleaved = (HkaInterleavedUncompressedAnimation*)animation;
        if (interleaved->Transforms.Length > MaxHavokBytes / sizeof(hkQsTransformf))
        {
            failure = "The animation exceeds the supported repeat sample budget.";
            return false;
        }

        static AnimationRetargetMath.Pose Convert(hkQsTransformf t) => new(
            new Vector3(t.Translation.X, t.Translation.Y, t.Translation.Z),
            new Quaternion(t.Rotation.X, t.Rotation.Y, t.Rotation.Z, t.Rotation.W),
            new Vector3(t.Scale.X, t.Scale.Y, t.Scale.Z));
        try
        {
            var source = AsSpan(interleaved->Transforms).ToArray();
            var floats = AsSpan(interleaved->Floats).ToArray();
            var samples = source.Select(Convert).ToArray();
            var trackCount = animation->NumberOfTransformTracks;
            var frameCount = source.Length / trackCount;
            // Original event timing stays authoritative. When clips have time-stamped
            // annotations, keep the full sequence rather than moving its event window.
            var hasAnnotations = AsSpan(animation->AnnotationTracks).ToArray().Any(t => t.Annotations.Length > 0);
            var rig = new AnimationLoopBuilder.Rig(patch.TargetSkeleton.BoneNamesByIndex,
                patch.TargetSkeleton.ParentIndices, patch.TargetSkeleton.ReferencePoseByIndex.Select(Convert).ToArray(),
                patch.PatchedTracks, patch.Additive);
            var loop = AnimationLoopBuilder.Build(samples, floats, frameCount, trackCount,
                animation->NumberOfFloatTracks, animation->Duration, rig, allowInteriorWindow: !hasAnnotations);
            if (loop.Frames.Length > MaxHavokBytes / sizeof(hkQsTransformf))
            {
                failure = "The repeat would exceed the supported sample budget.";
                return false;
            }
            if (loop.Frames.AsSpan().SequenceEqual(samples) && loop.Floats.AsSpan().SequenceEqual(floats))
                return true;
            var output = new hkQsTransformf[loop.Frames.Length];
            for (var i = 0; i < output.Length; i++)
            {
                // Preserve unused native vector components; transformed XYZ and quaternion
                // components are the only authored values replaced by the loop builder.
                var value = source[Math.Min(frameCount - 1, i / trackCount) * trackCount + i % trackCount];
                var pose = loop.Frames[i];
                value.Translation.X = pose.Translation.X;
                value.Translation.Y = pose.Translation.Y;
                value.Translation.Z = pose.Translation.Z;
                value.Rotation.X = pose.Rotation.X;
                value.Rotation.Y = pose.Rotation.Y;
                value.Rotation.Z = pose.Rotation.Z;
                value.Rotation.W = pose.Rotation.W;
                value.Scale.X = pose.Scale.X;
                value.Scale.Y = pose.Scale.Y;
                value.Scale.Z = pose.Scale.Z;
                output[i] = value;
            }
            interleaved->Transforms = CreateOwnedArray<hkQsTransformf>(output, allocatedBuffers);
            interleaved->Floats = CreateOwnedArray<float>(loop.Floats, allocatedBuffers);
            return TryValidateInterleavedFrameLayout(animation, patch.BindingIndex, out failure);
        }
        catch (Exception ex)
        {
            failure = $"The animation could not be made repeating: {ex.Message}";
            return false;
        }
    }
}
