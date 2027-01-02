using System.Runtime.InteropServices;
using FFXIVClientStructs.Havok.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Common.Base.Object;
using FFXIVClientStructs.Havok.Common.Base.Types;
using FFXIVClientStructs.Havok.Common.Serialize.Resource;
using FFXIVClientStructs.Havok.Common.Serialize.Util;

namespace RavaFit.Services.Animation;

internal sealed record AnimationBindingRigEvidence(string BindingName, IReadOnlyList<short> Bones,
    AnimationTargetSkeletonSnapshot? Embedded, bool Interleaved);

internal sealed partial class AnimationPapRetargeter
{
    // A PAP's numeric model ID identifies the authored race. Its Havok binding
    // and any embedded/compression skeleton identify the actual authored rig.
    // Do not infer that rig from the game-path race or the mod's display name.
    internal async Task<IReadOnlyList<AnimationBindingRigEvidence>> InspectRigEvidenceAsync(string sourcePap,
        CancellationToken cancellationToken)
    {
        var preparation = PreparePapRewrite(sourcePap);
        var prepared = preparation.Context ?? throw new InvalidDataException(
            preparation.ImmediateResult?.Reason ?? "Could not read the selected animation.");
        try
        {
            await NativeHavokGate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try { return await RunOnFrameworkThread(() => InspectRigEvidenceOnFramework(prepared)).ConfigureAwait(false); }
            finally { NativeHavokGate.Release(); }
        }
        finally { CleanupPreparedPapRewrite(prepared); }
    }

    private unsafe IReadOnlyList<AnimationBindingRigEvidence> InspectRigEvidenceOnFramework(PapRewritePreparedContext prepared)
    {
        var path = Marshal.StringToHGlobalAnsi(prepared.TempHkxPath);
        hkResource* resource = null;
        try
        {
            var loadOptions = stackalloc hkSerializeUtil.LoadOptions[1];
            loadOptions->TypeInfoRegistry = hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry();
            loadOptions->ClassNameRegistry = hkBuiltinTypeRegistry.Instance()->GetClassNameRegistry();
            loadOptions->Flags = new hkFlags<hkSerializeUtil.LoadOptionBits, int> { Storage = (int)hkSerializeUtil.LoadOptionBits.Default };
            resource = hkSerializeUtil.LoadFromFile((byte*)path, null, loadOptions);
            if (resource == null) throw new InvalidDataException("Could not read the animation's authored rig.");
            var rootBytes = "hkRootLevelContainer"u8;
            var animationBytes = "hkaAnimationContainer"u8;
            fixed (byte* rootName = rootBytes)
            fixed (byte* animationName = animationBytes)
            {
                var root = (hkRootLevelContainer*)resource->GetContentsPointer(rootName,
                    hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry());
                var container = root == null ? null : (hkaAnimationContainer*)root->findObjectByName(animationName, null);
                if (container == null || container->Bindings.Length is <= 0 or > 256 || container->Bindings.Data == null)
                    throw new InvalidDataException("The animation has no readable skeleton bindings.");

                var embedded = new List<AnimationTargetSkeletonSnapshot>();
                if (container->Skeletons.Length is > 0 and <= 64 && container->Skeletons.Data != null)
                    for (var i = 0; i < container->Skeletons.Length; i++)
                        if (CaptureEmbeddedSourceSkeleton(container->Skeletons[i].ptr) is { } snapshot)
                            embedded.Add(snapshot);
                var embeddedLookup = BuildTargetLookup(embedded);
                var output = new List<AnimationBindingRigEvidence>();
                for (var i = 0; i < container->Bindings.Length; i++)
                {
                    var binding = container->Bindings[i].ptr;
                    if (binding == null || binding->Animation.ptr == null
                        || binding->TransformTrackToBoneIndices.Length is <= 0 or > 8192
                        || binding->TransformTrackToBoneIndices.Data == null)
                        throw new InvalidDataException("The animation has an unreadable rig binding.");
                    var bones = AsSpan(binding->TransformTrackToBoneIndices).ToArray();
                    var name = binding->OriginalSkeletonName.String ?? string.Empty;
                    var compressionSkeleton = GetCompressedAnimationSkeletonField(binding->Animation.ptr);
                    var native = compressionSkeleton != null && *compressionSkeleton != null
                        ? CaptureEmbeddedSourceSkeleton(*compressionSkeleton) : null;
                    native ??= ResolveTargetSkeleton(name, XivAnimationSkeletonIdentity.NormalizeSkeletonKey(name),
                        embeddedLookup, embedded, bones.Max());
                    if (native is not null && bones.Any(index => index >= native.BoneCount))
                        throw new InvalidDataException("The embedded animation rig does not cover all authored tracks.");
                    output.Add(new(name, bones, native, binding->Animation.ptr->Type == hkaAnimation.AnimationType.InterleavedAnimation));
                }
                return output;
            }
        }
        finally
        {
            if (resource != null) ((hkReferencedObject*)resource)->RemoveReference();
            Marshal.FreeHGlobal(path);
        }
    }
}
