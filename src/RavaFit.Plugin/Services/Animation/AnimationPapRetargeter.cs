using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Security.Cryptography;
using System.Numerics;
using RavaFit.Core.Animation;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.Havok.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Animation.Rig;
using FFXIVClientStructs.Havok.Common.Base.Container.Array;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using FFXIVClientStructs.Havok.Common.Base.Math.Vector;
using FFXIVClientStructs.Havok.Common.Base.Math.Quaternion;
using FFXIVClientStructs.Havok.Common.Base.Object;
using FFXIVClientStructs.Havok.Common.Base.System.IO.OStream;
using FFXIVClientStructs.Havok.Common.Base.Types;
using FFXIVClientStructs.Havok.Common.Serialize.Resource;
using FFXIVClientStructs.Havok.Common.Serialize.Util;

namespace RavaFit.Services.Animation;

internal sealed partial class AnimationPapRetargeter
{
    private enum PapContainerReadStatus { Valid = 0, PassThroughOriginal = 1, Invalid = 2 }
    private const int MaxHavokBytes = 32 * 1024 * 1024;
    private const string HavokInterleavedConversionCtorSig = "48 89 5C 24 ?? 48 89 6C 24 ?? 56 57 41 55 41 56 41 57 48 83 EC ?? 0F 29 74 24";
    private static readonly SemaphoreSlim NativeHavokGate = new(1, 1);
    private readonly IFramework _framework;
    private readonly IPluginLog _log;
    private readonly HavokInterleavedConversionCtorDelegate? _havokInterleavedConversionCtor;

    public AnimationPapRetargeter(IFramework framework, IPluginLog log, ISigScanner sigScanner)
    {
        _framework = framework;
        _log = log;
        _havokInterleavedConversionCtor = ResolveHavokInterleavedConversionCtor(sigScanner);
        if (_havokInterleavedConversionCtor == null)
            _log.Warning("RavaFit animation porting could not resolve the compressed Havok conversion constructor. Interleaved PAPs can still be ported; compressed PAPs requiring track removal will fail closed.");
    }

    public async Task<AnimationPapRewriteResult> RewriteFileAsync(string sourcePath, string destinationPath, IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceSkeletons, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, PapTargetHeader targetHeader, string targetRaceCode, CancellationToken token, SecondaryMotionOptions secondaryMotion = SecondaryMotionOptions.None, bool isUpperBodyOverlay = false, bool isLoop = false, byte[]? startupTemplate = null, bool seamlessLoop = false)
    {
        if (seamlessLoop && !isLoop) throw new InvalidOperationException("Choose a repeating animation to create a seamless loop.");
        if (!File.Exists(sourcePath)) throw new FileNotFoundException("Animation PAP was not found.", sourcePath);
        if (sourceSkeletons is null || sourceSkeletons.Count == 0) throw new InvalidOperationException("Source skeleton was unavailable.");
        if (targetSkeletons is null || targetSkeletons.Count == 0) throw new InvalidOperationException("Target skeleton was unavailable.");

        // Source and destination file identities are independent of their redirected paths.
        var sourceHeader = PapTargetHeader.Read(File.ReadAllBytes(sourcePath));
        sourceHeader.ValidateSelectedTarget(targetHeader, targetRaceCode);
        if (startupTemplate is not null && (sourceHeader.AnimationCount != 1 || targetHeader.AnimationCount != 1))
            throw new InvalidDataException("This animation's startup is too complex to remove safely.");
        // Validate the original game startup timeline before expensive native work.
        if (startupTemplate is not null)
        {
            var startupHeader = PapTargetHeader.Read(startupTemplate);
            if (startupHeader.RaceCode != targetRaceCode || !startupHeader.Names.SequenceEqual(targetHeader.Names))
                throw new InvalidDataException("The startup template does not match the requested animation.");
            _ = PapStartupBypass.BuildTimeline(startupTemplate.AsSpan(BinaryPrimitives.ReadInt32LittleEndian(startupTemplate.AsSpan(22))), targetHeader.Names[0]);
        }
        var preparation = PreparePapRewrite(sourcePath);
        if (preparation.ImmediateResult is { } immediate)
        {
            return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Blocked, 0, 0, immediate.BindingCount, immediate.Reason);
        }

        var prepared = preparation.Context ?? throw new InvalidOperationException("Animation rewrite preparation did not produce a context.");
        try
        {
            PapRewriteFrameworkResult frameworkResult;
            await NativeHavokGate.WaitAsync(token).ConfigureAwait(false);
            try
            {
                frameworkResult = await RunOnFrameworkThread(() => RewritePapForTargetFramework(prepared, sourceSkeletons, targetSkeletons, secondaryMotion, isUpperBodyOverlay,
                    sourceHeader.RaceCode == targetRaceCode, isLoop, startupTemplate is not null, seamlessLoop)).ConfigureAwait(false);
            }
            finally { NativeHavokGate.Release(); }

            if (frameworkResult.TerminalResult is { } terminal)
            {
                if (terminal.Status == PapOutcomeStatus.OriginalSafe)
                {
                    return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Blocked, 0, 0, terminal.BindingCount,
                        $"No verified target transform payload was rebuilt: {terminal.Reason}");
                }
                return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Blocked, 0, 0, terminal.BindingCount, terminal.Reason);
            }

            if (frameworkResult.RewrittenHkx is null || frameworkResult.RewrittenHkx.Length == 0)
                return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Blocked, 0, 0, frameworkResult.BindingCount, "Animation conversion produced no Havok payload.");

            var rebuilt = BuildPapFromRewrittenHkx(prepared.PapContainer, frameworkResult.RewrittenHkx);
            var rewrittenPap = startupTemplate is null
                ? sourceHeader.ApplySelectedTargetAndTimeline(rebuilt, targetHeader, targetRaceCode)
                : PapStartupBypass.ReplaceTimeline(rebuilt, sourceHeader, startupTemplate, targetRaceCode);
            var emittedHeader = PapTargetHeader.Read(rewrittenPap);
            if (emittedHeader.RaceCode != targetRaceCode || !emittedHeader.Names.SequenceEqual(targetHeader.Names, StringComparer.Ordinal)
                || !emittedHeader.HavokIndices.SequenceEqual(sourceHeader.HavokIndices))
                throw new InvalidDataException("Rebuilt PAP no longer advertises the selected target animation and source Havok indices.");
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath) ?? throw new InvalidOperationException("Animation output path has no parent directory."));
            var temp = destinationPath + $".ravafit-{Guid.NewGuid():N}.tmp";
            await File.WriteAllBytesAsync(temp, rewrittenPap, token).ConfigureAwait(false);
            try
            {
                await NativeHavokGate.WaitAsync(token).ConfigureAwait(false);
                try
                {
                    var verification = await RunOnFrameworkThread(() => TryVerifyMaterializedPap(temp, targetSkeletons, emittedHeader, frameworkResult.BindingCount, frameworkResult.SecondaryEvidence, out var failure, startupTemplate is not null) ? (true, string.Empty) : (false, failure)).ConfigureAwait(false);
                    if (!verification.Item1)
                        return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Blocked, 0, 0, frameworkResult.BindingCount, verification.Item2);
                }
                finally { NativeHavokGate.Release(); }

                File.Move(temp, destinationPath, true);
            }
            finally { try { File.Delete(temp); } catch { } }

            return new AnimationPapRewriteResult(AnimationPapRewriteStatus.Converted, frameworkResult.RemappedTracks, frameworkResult.DroppedTracks, frameworkResult.BindingCount, frameworkResult.Reason, frameworkResult.SkirtTracks, frameworkResult.TailTracks);
        }
        finally { CleanupPreparedPapRewrite(prepared); }
    }

    private async Task<T> RunOnFrameworkThread<T>(Func<T> func)
    {
        if (_framework.IsInFrameworkUpdateThread) return func();
        return await _framework.RunOnFrameworkThread(func).ConfigureAwait(false);
    }

    private static void CopyFileAtomic(string source, string destination)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(destination) ?? throw new InvalidOperationException("Animation output path has no parent directory."));
        var temp = destination + $".ravafit-{Guid.NewGuid():N}.tmp";
        try { File.Copy(source, temp, true); File.Move(temp, destination, true); }
        finally { try { File.Delete(temp); } catch { } }
    }

    private PapRewritePreparation PreparePapRewrite(string sourcePath)
    {
        try
        {
            var status = TryReadPapContainer(sourcePath, out var papContainer, out var readFailure);
            if (status == PapContainerReadStatus.Invalid)
                return new PapRewritePreparation(null, PapRewriteOutcome.Blocked(readFailure));
            if (status == PapContainerReadStatus.PassThroughOriginal)
                return new PapRewritePreparation(null, PapRewriteOutcome.Blocked(string.IsNullOrWhiteSpace(readFailure) ? "Animation Havok format could not be verified for the selected target skeleton." : readFailure));
            if (!papContainer.IsHumanPap)
                return new PapRewritePreparation(null, PapRewriteOutcome.Blocked("Animation does not use a human PAP container."));

            var tempHkxPath = Path.Combine(Path.GetTempPath(), $"ravafit-animation-{Guid.NewGuid():N}.hkx");
            File.WriteAllBytes(tempHkxPath, papContainer.HavokBytes);
            return new PapRewritePreparation(new PapRewritePreparedContext(Path.GetFileName(sourcePath), sourcePath, papContainer, tempHkxPath), null);
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "RavaFit could not prepare animation PAP {Path}", sourcePath);
            return new PapRewritePreparation(null, PapRewriteOutcome.Blocked($"Could not read animation PAP: {ex.Message}"));
        }
    }

    private unsafe PapRewriteFrameworkResult RewritePapForTargetFramework(PapRewritePreparedContext prepared, IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceSkeletons, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, SecondaryMotionOptions secondaryMotion, bool isUpperBodyOverlay, bool sameRace, bool isLoop, bool startupBypass = false, bool seamlessLoop = false)
    {
        var tempHkxPathAnsi = Marshal.StringToHGlobalAnsi(prepared.TempHkxPath);
        hkResource* resource = null;

        try
        {
            unsafe
            {
                var loadOptions = stackalloc hkSerializeUtil.LoadOptions[1];
                loadOptions->TypeInfoRegistry = hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry();
                loadOptions->ClassNameRegistry = hkBuiltinTypeRegistry.Instance()->GetClassNameRegistry();
                loadOptions->Flags = new hkFlags<hkSerializeUtil.LoadOptionBits, int>
                {
                    Storage = (int)hkSerializeUtil.LoadOptionBits.Default
                };

                resource = hkSerializeUtil.LoadFromFile((byte*)tempHkxPathAnsi, null, loadOptions);
                if (resource == null)
                {
                    return PapRewriteFrameworkResult.FromTerminal(
                        PapRewriteOutcome.Blocked(prepared.OriginalHash, "Animation Havok payload could not be loaded, so RavaFit will not create an unverified target animation."));
                }

                var rootLevelName = "hkRootLevelContainer"u8;
                fixed (byte* rootName = rootLevelName)
                {
                    var container = (hkRootLevelContainer*)resource->GetContentsPointer(rootName, hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry());
                    if (container == null)
                    {
                        return PapRewriteFrameworkResult.FromTerminal(
                            PapRewriteOutcome.Blocked(prepared.OriginalHash, "Animation Havok root container was unavailable, so RavaFit will not create an unverified target animation."));
                    }

                    var animationName = "hkaAnimationContainer"u8;
                    fixed (byte* animName = animationName)
                    {
                        var animationContainer = (hkaAnimationContainer*)container->findObjectByName(animName, null);
                        if (animationContainer == null)
                        {
                            return PapRewriteFrameworkResult.FromTerminal(
                                PapRewriteOutcome.Blocked(prepared.OriginalHash, "Animation container was unavailable, so RavaFit will not create an unverified target animation."));
                        }

                        var analysis = AnalyzeAnimationBindings(animationContainer, sourceSkeletons, targetSkeletons, prepared.SourcePath, sameRace && (secondaryMotion != SecondaryMotionOptions.None || startupBypass || seamlessLoop));
                        if (analysis.Blocked)
                            return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Blocked(prepared.OriginalHash, analysis.Reason));

                        if (!analysis.Changed)
                        {
                            _log.Debug("PAP {hash} required no transform-track pruning for current skeleton", prepared.OriginalHash);
                            return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Original(prepared.OriginalHash, prepared.SourcePath, analysis.BindingCount, analysis.Reason));
                        }

                        // Preserve the loaded native resource's original ownership before
                        // temporarily redirecting it at our managed/unmanaged rebuild buffers.
                        var originalSkeletons = animationContainer->Skeletons;
                        var originalAnimations = AsSpan(animationContainer->Animations).ToArray();
                        var originalBindings = new List<(nint Address, hkaAnimationBinding Value)>();
                        for (var i = 0; i < animationContainer->Bindings.Length; i++)
                        {
                            var binding = animationContainer->Bindings[i].ptr;
                            if (binding != null) originalBindings.Add(((nint)binding, *binding));
                        }
                        var allocatedPatchBuffers = new List<nint>();
                        try
                        {
                            if (!ApplyBindingPatchesInMemory(animationContainer, analysis.BindingPatches, allocatedPatchBuffers, isUpperBodyOverlay ? SecondaryMotionOptions.None : secondaryMotion, isLoop, seamlessLoop, out var secondaryEvidence, out var applyFailure))
                                return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Blocked(prepared.OriginalHash, applyFailure));

                            if (startupBypass && !TryShortenStartupInMemory(animationContainer, secondaryEvidence, allocatedPatchBuffers, out var startupFailure))
                                return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Blocked(prepared.OriginalHash, startupFailure));

                            if (!TryValidatePatchedBindingsInMemory(animationContainer, targetSkeletons, analysis.BindingCount, secondaryEvidence, out var inMemoryVerifyFailure))
                                return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Blocked(prepared.OriginalHash, inMemoryVerifyFailure));

                            if (!TrySaveResourceToHkx(resource, out var rewrittenHkx, out var saveFailure))
                                return PapRewriteFrameworkResult.FromTerminal(PapRewriteOutcome.Blocked(prepared.OriginalHash, saveFailure));

                            return PapRewriteFrameworkResult.FromSanitized(rewrittenHkx, analysis.RemappedTracks, analysis.DroppedTracks, analysis.BindingCount, analysis.Reason, secondaryEvidence);
                        }
                        finally
                        {
                            // The serializer has finished: restore borrowed native pointers
                            // before freeing temporary arrays and releasing the loaded resource.
                            foreach (var (address, original) in originalBindings)
                                *(hkaAnimationBinding*)address = original;
                            for (var i = 0; i < originalAnimations.Length; i++)
                                animationContainer->Animations.Data[i] = originalAnimations[i];
                            animationContainer->Skeletons = originalSkeletons;
                            foreach (var buffer in allocatedPatchBuffers)
                            {
                                if (buffer != 0)
                                    Marshal.FreeHGlobal(buffer);
                            }
                        }
                    }
                }
            }
        }
        catch (Exception ex)
        {
            _log.Warning(ex, "Failed to sanitize PAP {hash} at {path}; leaving the original PAP untouched", prepared.OriginalHash, prepared.SourcePath);
            return PapRewriteFrameworkResult.FromTerminal(
                PapRewriteOutcome.OriginalFallback(prepared.OriginalHash, prepared.SourcePath, 0, "PAP sanitizer hit an internal error, so the mod will be disabled for the current target skeleton"));
        }
        finally
        {
            if (resource != null)
                ((hkReferencedObject*)resource)->RemoveReference();
            Marshal.FreeHGlobal(tempHkxPathAnsi);
        }
    }

    private static void CleanupPreparedPapRewrite(PapRewritePreparedContext? prepared)
        => CleanupPreparedPapRewrite(prepared?.TempHkxPath);

    private static void CleanupPreparedPapRewrite(string? tempHkxPath)
    {
        if (string.IsNullOrWhiteSpace(tempHkxPath))
            return;

        try { File.Delete(tempHkxPath); } catch { }
    }


    private enum PapOutcomeStatus { OriginalSafe, Blocked }
    private sealed record PapRewriteOutcome(PapOutcomeStatus Status, int BindingCount, string Reason)
    {
        public static PapRewriteOutcome Original(string originalHash, string effectivePath, int bindingCount, string reason) => new(PapOutcomeStatus.OriginalSafe, bindingCount, reason);
        public static PapRewriteOutcome Original(string originalHash, string effectivePath, int bindingCount, string reason, bool unused = false) => new(PapOutcomeStatus.OriginalSafe, bindingCount, reason);
        public static PapRewriteOutcome Original(string originalHash, int bindingCount, string reason) => new(PapOutcomeStatus.OriginalSafe, bindingCount, reason);
        public static PapRewriteOutcome Original(int bindingCount, string reason) => new(PapOutcomeStatus.OriginalSafe, bindingCount, reason);
        public static PapRewriteOutcome Blocked(string originalHash, string reason) => new(PapOutcomeStatus.Blocked, 0, reason);
        public static PapRewriteOutcome Blocked(string reason) => new(PapOutcomeStatus.Blocked, 0, reason);
        public static PapRewriteOutcome OriginalFallback(string originalHash, string effectivePath, int bindingCount, string reason) => new(PapOutcomeStatus.Blocked, bindingCount, reason);
    }

    private sealed record PapContainerData(int HeaderSize, int HavokOffset, int FooterOffset, bool IsHumanPap, byte[] HeaderBytes, byte[] HavokBytes, byte[] FooterBytes);
    private sealed record PapRewritePreparation(PapRewritePreparedContext? Context, PapRewriteOutcome? ImmediateResult);
    private sealed record PapRewritePreparedContext(string OriginalHash, string SourcePath, PapContainerData PapContainer, string TempHkxPath);
    private sealed record SecondaryMotionEvidence(int BindingIndex, short[] Tracks, string SampleDigest, int SkirtTracks, int TailTracks, bool PreserveAuthoredPose, int BaseTrackCount);
    private sealed record RebuiltMotion(nint Address, short[] Tracks, string? SampleDigest, int SkirtTracks, int TailTracks);
    private sealed record PapRewriteFrameworkResult(PapRewriteOutcome? TerminalResult, byte[]? RewrittenHkx, int RemappedTracks, int DroppedTracks, int BindingCount, string Reason, IReadOnlyList<SecondaryMotionEvidence> SecondaryEvidence)
    {
        public int SkirtTracks => SecondaryEvidence.Sum(x => x.SkirtTracks);
        public int TailTracks => SecondaryEvidence.Sum(x => x.TailTracks);
        public static PapRewriteFrameworkResult FromTerminal(PapRewriteOutcome result)
            => new(result, null, 0, 0, result.BindingCount, result.Reason ?? string.Empty, []);

        public static PapRewriteFrameworkResult FromSanitized(byte[] rewrittenHkx, int remappedTracks, int droppedTracks, int bindingCount, string reason, IReadOnlyList<SecondaryMotionEvidence> evidence)
            => new(null, rewrittenHkx, remappedTracks, droppedTracks, bindingCount, reason, evidence);
    }
    private sealed record BindingPatchPlan(int BindingIndex, nint AnimationAddress, string SourceSkeletonKey, string TargetSkeletonKey, AnimationTargetSkeletonSnapshot SourceSkeleton, AnimationTargetSkeletonSnapshot TargetSkeleton, short[] OriginalTracks, short[] PatchedTracks, int[] KeptTrackIndices, int NewTrackCount, bool Additive, bool PreserveAuthoredPose);
    private readonly record struct RebuildCacheKey(nint AnimationAddress, string PlanKey, string SourceSkeletonKey, string TargetSkeletonKey);
    private sealed record AnalysisOutcome(bool Changed, bool Blocked, int RemappedTracks, int DroppedTracks, int BindingCount, string Reason, IReadOnlyList<BindingPatchPlan> BindingPatches);
    [StructLayout(LayoutKind.Sequential)]
    private struct HkaInterleavedUncompressedAnimation
    {
        public hkaAnimation Animation;
        public hkArray<hkQsTransformf> Transforms;
        public hkArray<float> Floats;
    }

    [StructLayout(LayoutKind.Explicit, Size = 0xC0)]
    private unsafe struct HkaPredictiveCompressedAnimation
    {
        [FieldOffset(0x00)] public hkaAnimation Animation;
        [FieldOffset(0xB0)] public hkaSkeleton* Skeleton;
    }

    [StructLayout(LayoutKind.Explicit, Size = 0x58)]
    private unsafe struct HkaQuantizedCompressedAnimation
    {
        [FieldOffset(0x00)] public hkaAnimation Animation;
        [FieldOffset(0x50)] public hkaSkeleton* Skeleton;
    }

    private unsafe delegate HkaInterleavedUncompressedAnimation* HavokInterleavedConversionCtorDelegate(HkaInterleavedUncompressedAnimation* destinationAnimation, hkaAnimation* sourceAnimation);


    private static void AddTargetLookupEntry(Dictionary<string, AnimationTargetSkeletonSnapshot> output, string key, AnimationTargetSkeletonSnapshot snapshot)
    {
        if (string.IsNullOrWhiteSpace(key))
            return;

        if (output.TryGetValue(key, out var existing) && existing.BoneCount >= snapshot.BoneCount)
            return;

        output[key] = snapshot;
    }

    private static string CreateTargetSkeletonCacheKey(AnimationTargetSkeletonSnapshot targetSkeleton)
    {
        if (targetSkeleton == null)
            return string.Empty;

        return targetSkeleton.NormalizedResourceName
            + "|"
            + targetSkeleton.NormalizedSkeletonName
            + "|"
            + targetSkeleton.Fingerprint;
    }

    private unsafe AnalysisOutcome AnalyzeAnimationBindings(hkaAnimationContainer* animationContainer, IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceSkeletons, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, string sourcePath, bool physicsRequested)
    {
        if (animationContainer->Animations.Length <= 0 || animationContainer->Animations.Length > 8192 || animationContainer->Animations.Data == null)
            return new AnalysisOutcome(false, true, 0, 0, 0, "PAP has no valid indexed animation table.", Array.Empty<BindingPatchPlan>());
        var bindingCount = animationContainer->Bindings.Length;
        if (bindingCount <= 0 || bindingCount > 256)
            return new AnalysisOutcome(false, false, 0, 0, 0, "PAP had no animation bindings", Array.Empty<BindingPatchPlan>());

        var sourceCandidates = sourceSkeletons.ToList();
        if (animationContainer->Skeletons.Length is > 0 and <= 64)
        {
            for (int i = 0; i < animationContainer->Skeletons.Length; i++)
            {
                var snapshot = CaptureEmbeddedSourceSkeleton(animationContainer->Skeletons[i].ptr);
                if (snapshot is not null) sourceCandidates.Insert(0, snapshot);
            }
        }
        var sourceLookup = BuildTargetLookup(sourceCandidates);
        var targetLookup = BuildTargetLookup(targetSkeletons);
        var bindingPatches = new List<BindingPatchPlan>(bindingCount);
        int remappedTracks = 0;
        int droppedTracks = 0;

        for (int bindingIndex = 0; bindingIndex < bindingCount; bindingIndex++)
        {
            var binding = animationContainer->Bindings[bindingIndex].ptr;
            if (binding == null)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, "PAP has a null animation binding.", Array.Empty<BindingPatchPlan>());

            var transformTracks = binding->TransformTrackToBoneIndices;
            if (transformTracks.Length <= 0 || transformTracks.Length > 8192)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, "PAP has an empty or invalid transform binding.", Array.Empty<BindingPatchPlan>());

            var originalTracks = new short[transformTracks.Length];
            short maxAnimIndex = -1;
            for (int trackIndex = 0; trackIndex < transformTracks.Length; trackIndex++)
            {
                var boneIndex = transformTracks[trackIndex];
                originalTracks[trackIndex] = boneIndex;
                if (boneIndex > maxAnimIndex)
                    maxAnimIndex = boneIndex;
            }

            var animation = binding->Animation.ptr;
            if (animation == null)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, "PAP binding did not reference an animation object.", Array.Empty<BindingPatchPlan>());
            var originalSkeletonName = binding->OriginalSkeletonName.String ?? string.Empty;
            var normalizedOriginalSkeleton = XivAnimationSkeletonIdentity.NormalizeSkeletonKey(originalSkeletonName);
            var compressedSkeleton = GetCompressedAnimationSkeletonField(animation);
            var sourceSkeleton = compressedSkeleton != null && *compressedSkeleton != null
                ? CaptureEmbeddedSourceSkeleton(*compressedSkeleton)
                : ResolveTargetSkeleton(originalSkeletonName, normalizedOriginalSkeleton, sourceLookup, sourceCandidates, maxAnimIndex);
            if (sourceSkeleton == null)
            {
                var why = string.IsNullOrWhiteSpace(originalSkeletonName)
                    ? "Animation binding could not be matched to the source skeleton"
                    : $"Animation binding skeleton '{originalSkeletonName}' could not be matched to the source skeleton";
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, why, Array.Empty<BindingPatchPlan>());
            }

            // The largest *source* bone index is not a target-size requirement.
            // Bone names below decide which tracks the target can actually represent.
            var targetSkeleton = ResolveTargetSkeleton(originalSkeletonName, normalizedOriginalSkeleton, targetLookup, targetSkeletons, -1);
            if (targetSkeleton == null)
            {
                var why = string.IsNullOrWhiteSpace(originalSkeletonName)
                    ? "Animation binding could not be matched to the selected target skeleton"
                    : $"Animation binding skeleton '{originalSkeletonName}' could not be matched to the selected target skeleton";
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, why, Array.Empty<BindingPatchPlan>());
            }

            if (!TryValidateBindingSideArrayCounts(binding, animation, bindingIndex, out var sideArrayFailure))
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, sideArrayFailure, Array.Empty<BindingPatchPlan>());
            if (animation->NumberOfTransformTracks > 0 && animation->NumberOfTransformTracks != originalTracks.Length)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount, $"Animation binding skeleton '{originalSkeletonName}' had mismatched track metadata", Array.Empty<BindingPatchPlan>());

            var preserveAuthoredPose = physicsRequested && CanPreserveSourcePose(sourceSkeleton, targetSkeleton);
            var patchedTracks = new List<short>(originalTracks.Length);
            var keptTrackIndices = new List<int>(originalTracks.Length);
            for (int trackIndex = 0; trackIndex < originalTracks.Length; trackIndex++)
            {
                var sourceBoneIndex = originalTracks[trackIndex];
                if (preserveAuthoredPose)
                {
                    if (sourceBoneIndex < -1 || sourceBoneIndex >= targetSkeleton.BoneCount)
                        return new AnalysisOutcome(false, true, 0, 0, bindingCount, "Same-rig physics encountered an invalid authored bone index.", Array.Empty<BindingPatchPlan>());
                    patchedTracks.Add(sourceBoneIndex);
                    keptTrackIndices.Add(trackIndex);
                    remappedTracks++;
                    continue;
                }
                if (sourceBoneIndex < 0)
                {
                    droppedTracks++;
                    continue;
                }

                if (sourceBoneIndex >= sourceSkeleton.BoneCount)
                    return new AnalysisOutcome(false, true, 0, 0, bindingCount,
                        $"Animation references source bone {sourceBoneIndex} outside the authored skeleton '{sourceSkeleton.SkeletonName}'.", Array.Empty<BindingPatchPlan>());

                var boneName = sourceSkeleton.BoneNamesByIndex[sourceBoneIndex];
                if (string.IsNullOrWhiteSpace(boneName) || !targetSkeleton.BoneNameToIndex.TryGetValue(boneName, out var targetBoneIndex))
                {
                    droppedTracks++;
                    continue;
                }

                if (sourceBoneIndex >= sourceSkeleton.ReferencePoseByIndex.Count || targetBoneIndex >= targetSkeleton.ReferencePoseByIndex.Count)
                {
                    return new AnalysisOutcome(false, true, 0, 0, bindingCount,
                        $"Animation bone '{boneName}' had no complete source/target reference pose, so a proportion-safe retarget could not be proven.", Array.Empty<BindingPatchPlan>());
                }

                if (sourceSkeleton.ParentIndices.Count == sourceSkeleton.BoneCount
                    && targetSkeleton.ParentIndices.Count == targetSkeleton.BoneCount
                    && !string.Equals(sourceSkeleton.ParentBoneName(sourceBoneIndex), targetSkeleton.ParentBoneName(targetBoneIndex), StringComparison.OrdinalIgnoreCase))
                {
                    // A track authored in a different parent space is not safe
                    // to reuse. Keep every representable track and leave this
                    // target control at its native reference transform.
                    droppedTracks++;
                    continue;
                }

                var scale = targetSkeleton.ReferencePoseByIndex[targetBoneIndex].Scale;
                if (!float.IsFinite(scale.X) || !float.IsFinite(scale.Y) || !float.IsFinite(scale.Z))
                    return new AnalysisOutcome(false, true, 0, 0, bindingCount, $"Target bone '{boneName}' has a non-finite bind scale.", Array.Empty<BindingPatchPlan>());
                patchedTracks.Add(targetBoneIndex);
                keptTrackIndices.Add(trackIndex);
                remappedTracks++;
            }

            if (patchedTracks.Count <= 0)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount,
                    $"Animation binding skeleton '{originalSkeletonName}' had no common transform bones on the target skeleton", Array.Empty<BindingPatchPlan>());

            if (animation->Type != hkaAnimation.AnimationType.InterleavedAnimation && !IsSupportedSenderSideRebuildAnimationType(animation->Type))
                return new AnalysisOutcome(false, true, 0, 0, bindingCount,
                    $"Animation binding skeleton '{originalSkeletonName}' requires true retargeting, but Havok animation type '{animation->Type}' is not supported by the sender-side rebuild path", Array.Empty<BindingPatchPlan>());

            var blendHint = binding->BlendHint.Storage;
            if (blendHint is not 0 and not 2)
                return new AnalysisOutcome(false, true, 0, 0, bindingCount,
                    $"Animation binding uses unsupported blend mode {blendHint}; no unverified additive transform will be written.", Array.Empty<BindingPatchPlan>());
            var keptTrackIndexArray = keptTrackIndices.ToArray();
            bindingPatches.Add(new BindingPatchPlan(
                bindingIndex,
                (nint)animation,
                CreateTargetSkeletonCacheKey(sourceSkeleton),
                CreateTargetSkeletonCacheKey(targetSkeleton),
                sourceSkeleton,
                targetSkeleton,
                originalTracks,
                patchedTracks.ToArray(),
                keptTrackIndexArray,
                keptTrackIndexArray.Length,
                blendHint == 2, preserveAuthoredPose));
        }

        if (bindingPatches.Count == 0)
            return new AnalysisOutcome(false, false, 0, 0, bindingCount, "PAP had no transform bindings requiring retargeting", bindingPatches);

        var reason = droppedTracks > 0
            ? $"Retargeted {remappedTracks} transform tracks by bone name/reference pose and removed {droppedTracks} bones unavailable on the target skeleton"
            : $"Retargeted {remappedTracks} transform tracks by bone name and source/target reference pose";
        return new AnalysisOutcome(true, false, remappedTracks, droppedTracks, bindingCount, reason, bindingPatches);
    }

    private static unsafe AnimationTargetSkeletonSnapshot? CaptureEmbeddedSourceSkeleton(hkaSkeleton* skeleton)
    {
        if (skeleton == null || skeleton->Bones.Length <= 0 || skeleton->Bones.Length > 4096
            || skeleton->Bones.Data == null || skeleton->ReferencePose.Length != skeleton->Bones.Length
            || skeleton->ReferencePose.Data == null)
            return null;
        var name = skeleton->Name.String;
        if (string.IsNullOrWhiteSpace(name)) return null;
        var boneNames = new string?[skeleton->Bones.Length];
        var lookup = new Dictionary<string, short>(StringComparer.OrdinalIgnoreCase);
        for (short i = 0; i < boneNames.Length; i++)
        {
            var bone = skeleton->Bones[i].Name.String;
            if (string.IsNullOrWhiteSpace(bone)) continue;
            boneNames[i] = bone;
            lookup.TryAdd(bone, i);
        }
        var pose = AsSpan(skeleton->ReferencePose).ToArray();
        return new AnimationTargetSkeletonSnapshot("embedded/" + name, name, boneNames, lookup, pose, AnimationSkeletonService.CaptureParents(skeleton));
    }

    private unsafe bool ApplyBindingPatchesInMemory(hkaAnimationContainer* animationContainer, IReadOnlyList<BindingPatchPlan> bindingPatches, List<nint> allocatedBuffers, SecondaryMotionOptions secondaryMotion, bool isLoop, bool seamlessLoop, out List<SecondaryMotionEvidence> secondaryEvidence, out string failure)
    {
        failure = string.Empty;
        secondaryEvidence = [];
        var rebuiltAnimationLookup = new Dictionary<RebuildCacheKey, RebuiltMotion>();
        var rebuiltByOriginal = new Dictionary<nint, nint>();

        foreach (var patch in bindingPatches)
        {
            if (patch.BindingIndex < 0 || patch.BindingIndex >= animationContainer->Bindings.Length)
                continue;

            var binding = animationContainer->Bindings[patch.BindingIndex].ptr;
            if (binding == null)
                continue;

            var rebuildCacheKey = new RebuildCacheKey(
                patch.AnimationAddress,
                CreateTrackPlanKey(patch.KeptTrackIndices) + ">" + string.Join(",", patch.PatchedTracks) + (patch.Additive ? "|add" : "|normal") + (patch.PreserveAuthoredPose ? "|authored" : "|retarget"),
                patch.SourceSkeletonKey,
                patch.TargetSkeletonKey);

            hkaAnimation* animation;
            RebuiltMotion motion;
            if (rebuiltAnimationLookup.TryGetValue(rebuildCacheKey, out var cachedMotion))
            {
                motion = cachedMotion;
                animation = (hkaAnimation*)motion.Address;
                binding->Animation.ptr = animation;
            }
            else
            {
                animation = (hkaAnimation*)binding->Animation.ptr;
                if (animation == null)
                {
                    failure = $"Animation binding {patch.BindingIndex} lost its animation reference during sender-side rebuild";
                    return false;
                }

                if (!TryRebuildAnimationPayload(animationContainer, binding, animation, patch, allocatedBuffers, out var rebuiltAnimation, out failure))
                    return false;

                animation = rebuiltAnimation;
                if (seamlessLoop && !TryMakeSeamlessLoop(animation, patch, allocatedBuffers, out failure))
                    return false;
                if (!TryBakeSecondaryMotion(animation, binding, patch, secondaryMotion, isLoop, allocatedBuffers, out motion, out failure))
                    return false;
                if (seamlessLoop)
                    motion = motion with { SampleDigest = TransformSampleDigest((HkaInterleavedUncompressedAnimation*)animation) };
                rebuiltAnimationLookup[rebuildCacheKey] = motion;
                binding->Animation.ptr = animation;
            }

            if (animation == null)
            {
                failure = $"Animation binding {patch.BindingIndex} did not produce a rebuilt animation object";
                return false;
            }

            if (!TryCompactBindingPartitionIndices(binding, patch.KeptTrackIndices, patch.OriginalTracks.Length, animation->NumberOfFloatTracks, allocatedBuffers, out failure))
                return false;

            if (motion.Tracks.Length > patch.PatchedTracks.Length && binding->PartitionIndices.Length != 0)
            {
                failure = "Secondary motion could not add native tracks to this partition-bound PAP without an explicit target partition map.";
                return false;
            }
            binding->TransformTrackToBoneIndices = CreateOwnedArray<short>(motion.Tracks, allocatedBuffers);
            if (motion.SampleDigest is not null)
                secondaryEvidence.Add(new SecondaryMotionEvidence(patch.BindingIndex, motion.Tracks, motion.SampleDigest, motion.SkirtTracks, motion.TailTracks, patch.PreserveAuthoredPose, patch.PatchedTracks.Length));
            var nameBytes = Encoding.UTF8.GetBytes(patch.TargetSkeleton.SkeletonName + "\0");
            var skeletonName = Marshal.AllocHGlobal(nameBytes.Length);
            Marshal.Copy(nameBytes, 0, skeletonName, nameBytes.Length);
            allocatedBuffers.Add(skeletonName);
            binding->OriginalSkeletonName.StringAndFlag = (byte*)skeletonName;

            if (rebuiltByOriginal.TryGetValue(patch.AnimationAddress, out var prior) && prior != (nint)animation)
            {
                failure = "One PAP animation index would require conflicting target transforms across its bindings.";
                return false;
            }
            rebuiltByOriginal[patch.AnimationAddress] = (nint)animation;
        }

        // PAP info records index the container's Animations table, not just the bindings.
        // Preserve those indices and replace the corresponding original animation objects.
        if (animationContainer->Animations.Length <= 0 || animationContainer->Animations.Length > 8192)
        {
            failure = "PAP had no valid indexed animation table to rebuild.";
            return false;
        }
        var replaced = new HashSet<nint>();
        for (var slot = 0; slot < animationContainer->Animations.Length; slot++)
        {
            var original = (nint)animationContainer->Animations[slot].ptr;
            if (!rebuiltByOriginal.TryGetValue(original, out var replacement))
            {
                failure = $"PAP animation table entry {slot} was not bound to a verified target transform.";
                return false;
            }
            animationContainer->Animations.Data[slot].ptr = (hkaAnimation*)replacement;
            replaced.Add(original);
        }
        if (replaced.Count != rebuiltByOriginal.Count)
        {
            failure = "A patched binding did not correspond to an indexed PAP animation.";
            return false;
        }
        // Interleaved transforms use the selected external game skeleton. An embedded source
        // skeleton must never accompany the target binding; its source reference pose would
        // otherwise take precedence. Rebuilt interleaved animations no longer depend on it.
        animationContainer->Skeletons = default;
        return true;
    }

    private unsafe bool TryRebuildAnimationPayload(hkaAnimationContainer* animationContainer, hkaAnimationBinding* binding, hkaAnimation* animation, BindingPatchPlan patch, List<nint> allocatedBuffers, out hkaAnimation* rebuiltAnimation, out string failure)
    {
        rebuiltAnimation = animation;
        failure = string.Empty;

        if (animation == null)
        {
            failure = "Animation was null during sender-side rebuild";
            return false;
        }

        if (animation->Type == hkaAnimation.AnimationType.InterleavedAnimation)
        {
            if (!TryCloneInterleavedAnimationPayload(animation, allocatedBuffers, out var clonedAnimation, out failure))
                return false;

            return TryRebuildInterleavedAnimationPayload(clonedAnimation, patch, allocatedBuffers, out rebuiltAnimation, out failure);
        }

        if (!IsSupportedSenderSideRebuildAnimationType(animation->Type))
        {
            failure = $"Unsupported Havok animation type '{animation->Type}' for sender-side transform rebuild";
            return false;
        }

        return TryRebuildCompressedAnimationPayload(animationContainer, binding, animation, patch, allocatedBuffers, out rebuiltAnimation, out failure);
    }

    private unsafe bool TryRebuildCompressedAnimationPayload(hkaAnimationContainer* animationContainer, hkaAnimationBinding* binding, hkaAnimation* sourceAnimation, BindingPatchPlan patch, List<nint> allocatedBuffers, out hkaAnimation* rebuiltAnimation, out string failure)
    {
        rebuiltAnimation = null;
        failure = string.Empty;

        if (_havokInterleavedConversionCtor == null)
        {
            failure = "Compressed animation rebuild was unavailable because the Havok conversion constructor could not be resolved";
            return false;
        }

        if (!IsSupportedSenderSideRebuildAnimationType(sourceAnimation->Type))
        {
            failure = $"Unsupported Havok animation type '{sourceAnimation->Type}' for sender-side compressed rebuild";
            return false;
        }

        hkaSkeleton* injectedSkeleton = null;
        if (!TryEnsureCompressedAnimationSkeleton(binding, sourceAnimation, patch.SourceSkeleton, allocatedBuffers, out injectedSkeleton, out failure))
            return false;

        var interleavedSize = Marshal.SizeOf<HkaInterleavedUncompressedAnimation>();
        var convertedInterleaved = (HkaInterleavedUncompressedAnimation*)Marshal.AllocHGlobal(interleavedSize);
        new Span<byte>(convertedInterleaved, interleavedSize).Clear();

        HkaInterleavedUncompressedAnimation* ctorResult;
        try
        {
            ctorResult = _havokInterleavedConversionCtor(convertedInterleaved, sourceAnimation);
        }
        catch (Exception ex)
        {
            Marshal.FreeHGlobal((nint)convertedInterleaved);
            failure = $"Compressed animation conversion to interleaved form failed: {ex.Message}";
            return false;
        }
        finally
        {
            if (injectedSkeleton != null)
                ClearInjectedCompressedAnimationSkeleton(sourceAnimation, injectedSkeleton);
        }

        if (ctorResult == null)
        {
            Marshal.FreeHGlobal((nint)convertedInterleaved);
            failure = "Compressed animation conversion produced no interleaved animation object";
            return false;
        }

        if (ctorResult->Animation.Type != hkaAnimation.AnimationType.InterleavedAnimation)
        {
            Marshal.FreeHGlobal((nint)ctorResult);
            failure = $"Compressed animation conversion produced unexpected Havok animation type '{ctorResult->Animation.Type}'";
            return false;
        }

        if (ctorResult->Animation.NumberOfTransformTracks <= 0 || ctorResult->Transforms.Length <= 0)
        {
            Marshal.FreeHGlobal((nint)ctorResult);
            failure = "Compressed animation conversion produced no transform data";
            return false;
        }

        if (ctorResult->Animation.NumberOfTransformTracks != patch.OriginalTracks.Length)
        {
            Marshal.FreeHGlobal((nint)ctorResult);
            failure = $"Compressed animation conversion changed transform track count unexpectedly ({ctorResult->Animation.NumberOfTransformTracks} vs expected {patch.OriginalTracks.Length})";
            return false;
        }

        if (!TryValidateInterleavedFrameLayout(&ctorResult->Animation, patch.BindingIndex, out failure))
        {
            Marshal.FreeHGlobal((nint)ctorResult);
            return false;
        }

        allocatedBuffers.Add((nint)ctorResult);

        rebuiltAnimation = &ctorResult->Animation;
        if (!TryRebuildInterleavedAnimationPayload(rebuiltAnimation, patch, allocatedBuffers, out rebuiltAnimation, out failure))
            return false;

        return true;
    }

    private static string CreateTrackPlanKey(ReadOnlySpan<int> keptTrackIndices)
    {
        if (keptTrackIndices.Length == 0)
            return string.Empty;

        var builder = new StringBuilder(checked(keptTrackIndices.Length * 6));
        for (int i = 0; i < keptTrackIndices.Length; i++)
        {
            if (i > 0)
                builder.Append(',');

            builder.Append(keptTrackIndices[i]);
        }

        return builder.ToString();
    }

    private static unsafe bool TryCloneInterleavedAnimationPayload(hkaAnimation* sourceAnimation, List<nint> allocatedBuffers, out hkaAnimation* clonedAnimation, out string failure)
    {
        clonedAnimation = null;
        failure = string.Empty;

        if (sourceAnimation == null)
        {
            failure = "Interleaved animation clone source was null";
            return false;
        }

        if (sourceAnimation->Type != hkaAnimation.AnimationType.InterleavedAnimation)
        {
            failure = $"Unsupported Havok animation type '{sourceAnimation->Type}' for sender-side interleaved clone";
            return false;
        }

        if (!TryValidateInterleavedFrameLayout(sourceAnimation, -1, out failure))
            return false;

        var sourceInterleaved = (HkaInterleavedUncompressedAnimation*)sourceAnimation;
        var cloneSize = Marshal.SizeOf<HkaInterleavedUncompressedAnimation>();
        var clonedInterleaved = (HkaInterleavedUncompressedAnimation*)Marshal.AllocHGlobal(cloneSize);
        new Span<byte>(clonedInterleaved, cloneSize).Clear();
        *clonedInterleaved = *sourceInterleaved;
        allocatedBuffers.Add((nint)clonedInterleaved);

        clonedInterleaved->Transforms = CreateOwnedArray<hkQsTransformf>(AsSpan(sourceInterleaved->Transforms), allocatedBuffers);
        clonedInterleaved->Floats = CreateOwnedArray<float>(AsSpan(sourceInterleaved->Floats), allocatedBuffers);
        clonedInterleaved->Animation.AnnotationTracks = CreateOwnedArray<hkaAnnotationTrack>(AsSpan(sourceAnimation->AnnotationTracks), allocatedBuffers);

        clonedAnimation = &clonedInterleaved->Animation;
        return true;
    }

    private static unsafe ReadOnlySpan<T> AsSpan<T>(hkArray<T> array) where T : unmanaged
    {
        if (array.Length <= 0 || array.Data == null)
            return ReadOnlySpan<T>.Empty;

        return new ReadOnlySpan<T>(array.Data, array.Length);
    }

    private static unsafe bool TryRebuildInterleavedAnimationPayload(hkaAnimation* animation, BindingPatchPlan patch, List<nint> allocatedBuffers, out hkaAnimation* rebuiltAnimation, out string failure)
    {
        rebuiltAnimation = animation;
        failure = string.Empty;

        if (animation->Type != hkaAnimation.AnimationType.InterleavedAnimation)
        {
            failure = $"Unsupported Havok animation type '{animation->Type}' for sender-side transform rebuild";
            return false;
        }

        var oldTrackCount = patch.OriginalTracks.Length;
        if (oldTrackCount <= 0)
        {
            failure = "Interleaved animation had no transform tracks";
            return false;
        }

        if (!TryValidateInterleavedFrameLayout(animation, patch.BindingIndex, out failure))
            return false;

        if (animation->NumberOfTransformTracks != oldTrackCount)
        {
            failure = $"Interleaved animation track count {animation->NumberOfTransformTracks} did not match expected track count {oldTrackCount}";
            return false;
        }

        var interleaved = (HkaInterleavedUncompressedAnimation*)animation;
        var transformCount = interleaved->Transforms.Length;

        if (patch.KeptTrackIndices.Length <= 0)
        {
            failure = "Track stripping removed every transform track";
            return false;
        }

        var frameCount = transformCount / oldTrackCount;
        var compactedTransformCount = checked(frameCount * patch.KeptTrackIndices.Length);
        var compactedTransforms = ArrayPool<hkQsTransformf>.Shared.Rent(compactedTransformCount);

        try
        {
            var compactedTransformIndex = 0;
            for (int frame = 0; frame < frameCount; frame++)
            {
                var frameOffset = frame * oldTrackCount;
                for (int i = 0; i < patch.KeptTrackIndices.Length; i++)
                {
                    var sourceTrackIndex = patch.KeptTrackIndices[i];
                    var transform = interleaved->Transforms[frameOffset + sourceTrackIndex];
                    var sourceBoneIndex = patch.OriginalTracks[sourceTrackIndex];
                    var targetBoneIndex = patch.PatchedTracks[i];
                    compactedTransforms[compactedTransformIndex++] = patch.PreserveAuthoredPose || sourceBoneIndex < 0 || targetBoneIndex < 0
                        ? transform
                        : RetargetTransform(transform, patch.SourceSkeleton.ReferencePoseByIndex[sourceBoneIndex], patch.TargetSkeleton.ReferencePoseByIndex[targetBoneIndex], patch.Additive);
                }
            }

            if (!TryCompactAnnotationTracksForStrippedTransforms(animation, patch.KeptTrackIndices, oldTrackCount, allocatedBuffers, out failure))
                return false;

            interleaved->Transforms = CreateOwnedArray<hkQsTransformf>(compactedTransforms.AsSpan(0, compactedTransformCount), allocatedBuffers);
            animation->NumberOfTransformTracks = patch.NewTrackCount;
            rebuiltAnimation = animation;
            return true;
        }
        finally
        {
            ArrayPool<hkQsTransformf>.Shared.Return(compactedTransforms);
        }
    }

    private static unsafe bool TryBakeSecondaryMotion(hkaAnimation* animation, hkaAnimationBinding* binding,
        BindingPatchPlan patch, SecondaryMotionOptions options, bool isLoop, List<nint> allocatedBuffers,
        out RebuiltMotion motion, out string failure)
    {
        motion = new((nint)animation, patch.PatchedTracks,
            patch.PreserveAuthoredPose ? TransformSampleDigest((HkaInterleavedUncompressedAnimation*)animation) : null, 0, 0);
        failure = string.Empty;
        if (options == SecondaryMotionOptions.None || patch.Additive) return true;
        // An additive-only clip lacks the absolute pose required for secondary physics.
        // The service reports no generated tracks if all selected PAPs are additive/upper-body/static.
        var interleaved = (HkaInterleavedUncompressedAnimation*)animation;
        int trackCount = animation->NumberOfTransformTracks;
        int frameCount = interleaved->Transforms.Length / trackCount;
        if (frameCount < 3 || animation->Duration <= 0f) return true;
        if (interleaved->Transforms.Length > MaxHavokBytes / sizeof(hkQsTransformf))
        {
            failure = "Secondary motion exceeds the supported PAP transform sample budget.";
            return false;
        }
        if (patch.TargetSkeleton.ParentIndices.Count != patch.TargetSkeleton.BoneCount)
        {
            failure = "Selected target skeleton lacks a complete native parent hierarchy for secondary bone physics.";
            return false;
        }

        static AnimationRetargetMath.Pose Convert(hkQsTransformf t) => new(
            new Vector3(t.Translation.X, t.Translation.Y, t.Translation.Z),
            new Quaternion(t.Rotation.X, t.Rotation.Y, t.Rotation.Z, t.Rotation.W),
            new Vector3(t.Scale.X, t.Scale.Y, t.Scale.Z));
        SecondaryMotionBaker.Result baked;
        try
        {
            var samples = new AnimationRetargetMath.Pose[interleaved->Transforms.Length];
            for (var i = 0; i < samples.Length; i++) samples[i] = Convert(interleaved->Transforms[i]);
            baked = SecondaryMotionBaker.Bake(
                patch.TargetSkeleton.BoneNamesByIndex, patch.TargetSkeleton.ParentIndices,
                patch.TargetSkeleton.ReferencePoseByIndex.Select(Convert).ToArray(),
                patch.PatchedTracks, samples, frameCount, animation->Duration, options, loop: isLoop);
        }
        catch (Exception ex)
        {
            failure = $"Secondary bone motion could not be baked from this target clip: {ex.Message}";
            return false;
        }
        if (baked.ChangedSkirtTracks.Length + baked.ChangedTailTracks.Length == 0) return true;
        int appended = baked.Tracks.Length - trackCount;
        if (appended > 0 && binding->PartitionIndices.Length != 0)
        {
            failure = "Secondary motion requires adding native tracks, but this PAP uses explicit partition bindings. No unverified partition map was invented.";
            return false;
        }
        if (baked.Frames.Length > MaxHavokBytes / sizeof(hkQsTransformf))
        {
            failure = "Secondary motion exceeds the supported PAP transform sample budget.";
            return false;
        }
        // Keep unrelated transforms byte-for-byte unchanged. Existing secondary channels retain
        // their translation/scale and authored rotations as the baseline; only sampled rotations
        // receive the generated bounded delta. New channels start at the native target rest pose.
        var generated = new hkQsTransformf[baked.Frames.Length];
        var changed = baked.ChangedSkirtTracks.Concat(baked.ChangedTailTracks).ToHashSet();
        for (int frame = 0; frame < frameCount; frame++)
        {
            for (int j = 0; j < baked.Tracks.Length; j++)
            {
                var value = j < trackCount
                    ? interleaved->Transforms[frame * trackCount + j]
                    : patch.TargetSkeleton.ReferencePoseByIndex[baked.Tracks[j]];
                if (changed.Contains(j))
                {
                    var q = baked.Frames[frame * baked.Tracks.Length + j].Rotation;
                    value.Rotation = new hkQuaternionf { X = q.X, Y = q.Y, Z = q.Z, W = q.W };
                }
                generated[frame * baked.Tracks.Length + j] = value;
            }
        }
        if (appended > 0 && animation->AnnotationTracks.Length > 0)
        {
            var oldCount = animation->AnnotationTracks.Length;
            var annotations = new hkaAnnotationTrack[checked(oldCount + appended)];
            for (var i = 0; i < trackCount; i++) annotations[i] = animation->AnnotationTracks[i];
            // Appended transform tracks have empty native annotation tracks; float annotations
            // remain after all transform annotations, in their original order.
            for (var i = trackCount; i < oldCount; i++) annotations[i + appended] = animation->AnnotationTracks[i];
            animation->AnnotationTracks = CreateOwnedArray<hkaAnnotationTrack>(annotations, allocatedBuffers);
        }
        interleaved->Transforms = CreateOwnedArray<hkQsTransformf>(generated, allocatedBuffers);
        animation->NumberOfTransformTracks = baked.Tracks.Length;
        motion = new((nint)animation, baked.Tracks, TransformSampleDigest(interleaved),
            baked.ChangedSkirtTracks.Length, baked.ChangedTailTracks.Length);
        return true;
    }

    private static unsafe string TransformSampleDigest(HkaInterleavedUncompressedAnimation* animation)
    {
        // Hash semantic IEEE samples (not unused SIMD padding). Serialization is verified before
        // registration, including the exact baked channels and every unrelated transform.
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<int> metadata = stackalloc int[5] { BitConverter.SingleToInt32Bits(animation->Animation.Duration),
            animation->Animation.NumberOfTransformTracks, animation->Animation.NumberOfFloatTracks,
            animation->Transforms.Length, animation->Floats.Length };
        hash.AppendData(MemoryMarshal.AsBytes(metadata));
        Span<float> values = stackalloc float[10];
        for (int i = 0; i < animation->Transforms.Length; i++)
        {
            var t = animation->Transforms[i];
            values[0] = t.Translation.X; values[1] = t.Translation.Y; values[2] = t.Translation.Z;
            values[3] = t.Rotation.X; values[4] = t.Rotation.Y; values[5] = t.Rotation.Z; values[6] = t.Rotation.W;
            values[7] = t.Scale.X; values[8] = t.Scale.Y; values[9] = t.Scale.Z;
            for (int j = 0; j < values.Length; j++) if (values[j] == 0f) values[j] = 0f;
            hash.AppendData(MemoryMarshal.AsBytes(values));
        }
        for (int i = 0; i < animation->Floats.Length; i++)
        {
            values[0] = animation->Floats[i];
            if (values[0] == 0f) values[0] = 0f;
            hash.AppendData(MemoryMarshal.AsBytes(values[..1]));
        }
        return System.Convert.ToHexString(hash.GetHashAndReset());
    }

    private static hkQsTransformf RetargetTransform(hkQsTransformf animated, hkQsTransformf sourceReference, hkQsTransformf targetReference, bool additive)
    {
        static AnimationRetargetMath.Pose Convert(hkQsTransformf transform) => new(
            new Vector3(transform.Translation.X, transform.Translation.Y, transform.Translation.Z),
            new Quaternion(transform.Rotation.X, transform.Rotation.Y, transform.Rotation.Z, transform.Rotation.W),
            new Vector3(transform.Scale.X, transform.Scale.Y, transform.Scale.Z));

        var output = AnimationRetargetMath.Retarget(Convert(animated), Convert(sourceReference), Convert(targetReference), additive);
        return new hkQsTransformf
        {
            Translation = new hkVector4f { X = output.Translation.X, Y = output.Translation.Y, Z = output.Translation.Z, W = animated.Translation.W },
            Rotation = new hkQuaternionf { X = output.Rotation.X, Y = output.Rotation.Y, Z = output.Rotation.Z, W = output.Rotation.W },
            Scale = new hkVector4f { X = output.Scale.X, Y = output.Scale.Y, Z = output.Scale.Z, W = additive ? 0f : targetReference.Scale.W },
        };
    }


    private static unsafe bool TryValidateInterleavedFrameLayout(hkaAnimation* animation, int bindingIndex, out string failure)
    {
        failure = string.Empty;

        if (animation == null)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had a null interleaved animation"
                : "Interleaved animation pointer was null";
            return false;
        }

        if (animation->Type != hkaAnimation.AnimationType.InterleavedAnimation)
            return true;

        var interleaved = (HkaInterleavedUncompressedAnimation*)animation;
        if (animation->NumberOfTransformTracks <= 0)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had no transform tracks after interleaved rebuild"
                : "Interleaved animation had no transform tracks";
            return false;
        }

        if (interleaved->Transforms.Length <= 0 || interleaved->Transforms.Length % animation->NumberOfTransformTracks != 0)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had an invalid interleaved transform buffer length {interleaved->Transforms.Length} for track count {animation->NumberOfTransformTracks}"
                : $"Interleaved transform buffer length {interleaved->Transforms.Length} was not divisible by track count {animation->NumberOfTransformTracks}";
            return false;
        }

        var frameCount = interleaved->Transforms.Length / animation->NumberOfTransformTracks;
        if (frameCount <= 0)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had no animation frames after interleaved rebuild"
                : "Interleaved animation had no animation frames";
            return false;
        }

        if (animation->NumberOfFloatTracks <= 0)
        {
            if (interleaved->Floats.Length != 0)
            {
                failure = bindingIndex >= 0
                    ? $"Patched PAP binding {bindingIndex} kept float samples without any float tracks"
                    : "Interleaved animation had float samples without any float tracks";
                return false;
            }

            return true;
        }

        if (interleaved->Floats.Length <= 0 || interleaved->Floats.Length % animation->NumberOfFloatTracks != 0)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had an invalid float buffer length {interleaved->Floats.Length} for float track count {animation->NumberOfFloatTracks}"
                : $"Interleaved float buffer length {interleaved->Floats.Length} was not divisible by float track count {animation->NumberOfFloatTracks}";
            return false;
        }

        var floatFrameCount = interleaved->Floats.Length / animation->NumberOfFloatTracks;
        if (floatFrameCount != frameCount)
        {
            failure = bindingIndex >= 0
                ? $"Patched PAP binding {bindingIndex} had mismatched transform frame count {frameCount} and float frame count {floatFrameCount}"
                : $"Interleaved transform frame count {frameCount} did not match float frame count {floatFrameCount}";
            return false;
        }

        return true;
    }

    private static unsafe bool TryValidateBindingSideArrayCounts(hkaAnimationBinding* binding, hkaAnimation* animation, int bindingIndex, out string failure)
    {
        failure = string.Empty;

        if (binding == null || animation == null)
            return true;

        var expectedTransformTrackCount = animation->NumberOfTransformTracks;
        var expectedCombinedTrackCount = expectedTransformTrackCount + Math.Max(0, animation->NumberOfFloatTracks);

        if (animation->AnnotationTracks.Length > 0
            && animation->AnnotationTracks.Length != expectedTransformTrackCount
            && animation->AnnotationTracks.Length != expectedCombinedTrackCount)
        {
            failure = $"PAP binding {bindingIndex} had an invalid annotation track count {animation->AnnotationTracks.Length} for transform/float track counts {expectedTransformTrackCount}/{animation->NumberOfFloatTracks}";
            return false;
        }

        if (binding->PartitionIndices.Length > 0
            && binding->PartitionIndices.Length != expectedTransformTrackCount
            && binding->PartitionIndices.Length != expectedCombinedTrackCount)
        {
            failure = $"PAP binding {bindingIndex} had an invalid partition index count {binding->PartitionIndices.Length} for transform/float track counts {expectedTransformTrackCount}/{animation->NumberOfFloatTracks}";
            return false;
        }

        return true;
    }

    private static unsafe bool TryCompactAnnotationTracksForStrippedTransforms(hkaAnimation* animation, ReadOnlySpan<int> keptTrackIndices, int oldTrackCount, List<nint> allocatedBuffers, out string failure)
    {
        failure = string.Empty;

        var annotationTrackCount = animation->AnnotationTracks.Length;
        if (annotationTrackCount == 0)
            return true;

        if (annotationTrackCount != oldTrackCount && annotationTrackCount != oldTrackCount + animation->NumberOfFloatTracks)
        {
            failure = $"Annotation track count {annotationTrackCount} did not align with transform/float track counts ({oldTrackCount}, {animation->NumberOfFloatTracks})";
            return false;
        }

        var compactedAnnotationTrackCount = checked(keptTrackIndices.Length + Math.Max(0, annotationTrackCount - oldTrackCount));
        var compactedAnnotationTracks = ArrayPool<hkaAnnotationTrack>.Shared.Rent(compactedAnnotationTrackCount);

        try
        {
            var compactedIndex = 0;
            for (int i = 0; i < keptTrackIndices.Length; i++)
                compactedAnnotationTracks[compactedIndex++] = animation->AnnotationTracks[keptTrackIndices[i]];

            for (int i = oldTrackCount; i < annotationTrackCount; i++)
                compactedAnnotationTracks[compactedIndex++] = animation->AnnotationTracks[i];

            animation->AnnotationTracks = CreateOwnedArray<hkaAnnotationTrack>(compactedAnnotationTracks.AsSpan(0, compactedAnnotationTrackCount), allocatedBuffers);
            return true;
        }
        finally
        {
            ArrayPool<hkaAnnotationTrack>.Shared.Return(compactedAnnotationTracks);
        }
    }

    private static unsafe bool TryCompactBindingPartitionIndices(hkaAnimationBinding* binding, ReadOnlySpan<int> keptTrackIndices, int oldTrackCount, int floatTrackCount, List<nint> allocatedBuffers, out string failure)
    {
        failure = string.Empty;

        var partitionCount = binding->PartitionIndices.Length;
        if (partitionCount == 0)
            return true;

        if (partitionCount != oldTrackCount && partitionCount != oldTrackCount + floatTrackCount)
        {
            failure = $"Partition index count {partitionCount} did not align with transform/float track counts ({oldTrackCount}, {floatTrackCount})";
            return false;
        }

        var compactedPartitionCount = checked(keptTrackIndices.Length + Math.Max(0, partitionCount - oldTrackCount));
        var compactedPartitionIndices = ArrayPool<short>.Shared.Rent(compactedPartitionCount);

        try
        {
            var compactedIndex = 0;
            for (int i = 0; i < keptTrackIndices.Length; i++)
                compactedPartitionIndices[compactedIndex++] = binding->PartitionIndices[keptTrackIndices[i]];

            for (int i = oldTrackCount; i < partitionCount; i++)
                compactedPartitionIndices[compactedIndex++] = binding->PartitionIndices[i];

            binding->PartitionIndices = CreateOwnedArray<short>(compactedPartitionIndices.AsSpan(0, compactedPartitionCount), allocatedBuffers);
            return true;
        }
        finally
        {
            ArrayPool<short>.Shared.Return(compactedPartitionIndices);
        }
    }

    private static bool IsSupportedSenderSideRebuildAnimationType(hkaAnimation.AnimationType animationType)
    {
        return animationType is hkaAnimation.AnimationType.SplineCompressedAnimation
            or hkaAnimation.AnimationType.PredictiveCompressedAnimation
            or hkaAnimation.AnimationType.QuantizedCompressedAnimation;
    }

    private static HavokInterleavedConversionCtorDelegate? ResolveHavokInterleavedConversionCtor(ISigScanner sigScanner)
    {
        try
        {
            var ctorAddress = sigScanner.ScanText(HavokInterleavedConversionCtorSig);
            return Marshal.GetDelegateForFunctionPointer<HavokInterleavedConversionCtorDelegate>(ctorAddress);
        }
        catch
        {
            return null;
        }
    }

    private static bool RequiresDummySkeletonForCompressedConversion(hkaAnimation.AnimationType animationType)
    {
        return animationType is hkaAnimation.AnimationType.PredictiveCompressedAnimation
            or hkaAnimation.AnimationType.QuantizedCompressedAnimation;
    }

    private static unsafe bool TryEnsureCompressedAnimationSkeleton(hkaAnimationBinding* binding,hkaAnimation* animation,AnimationTargetSkeletonSnapshot targetSkeleton,List<nint> allocatedBuffers,out hkaSkeleton* injectedSkeleton,out string failure)
    {
        injectedSkeleton = null;
        failure = string.Empty;

        if (animation == null)
        {
            failure = "Compressed animation pointer was null";
            return false;
        }

        if (!RequiresDummySkeletonForCompressedConversion(animation->Type))
            return true;

        var skeletonField = GetCompressedAnimationSkeletonField(animation);
        if (skeletonField == null)
        {
            failure = $"Compressed animation type '{animation->Type}' did not expose a skeleton field for conversion";
            return false;
        }

        if (*skeletonField != null)
            return true;

        if (targetSkeleton == null || targetSkeleton.ReferencePoseByIndex.Count <= 0)
        {
            failure = $"Compressed animation rebuild could not inject a dummy target skeleton because '{targetSkeleton?.SkeletonName ?? "<unknown>"}' had no reference pose data";
            return false;
        }

        var requiredBoneCount = Math.Max(1, GetMaxReferencedBoneIndex(binding) + 1);
        injectedSkeleton = AllocateDummyCompressedAnimationSkeleton(targetSkeleton.ReferencePoseByIndex, requiredBoneCount, allocatedBuffers);
        if (injectedSkeleton == null)
        {
            failure = "Compressed animation rebuild could not allocate a dummy target skeleton for conversion";
            return false;
        }

        *skeletonField = injectedSkeleton;
        return true;
    }

    private static unsafe hkaSkeleton** GetCompressedAnimationSkeletonField(hkaAnimation* animation)
    {
        if (animation == null)
            return null;

        return animation->Type switch
        {
            hkaAnimation.AnimationType.PredictiveCompressedAnimation => &((HkaPredictiveCompressedAnimation*)animation)->Skeleton,
            hkaAnimation.AnimationType.QuantizedCompressedAnimation => &((HkaQuantizedCompressedAnimation*)animation)->Skeleton,
            _ => null,
        };
    }

    private static unsafe hkaSkeleton* AllocateDummyCompressedAnimationSkeleton(IReadOnlyList<hkQsTransformf> targetReferencePoseByIndex,int requiredBoneCount,List<nint> allocatedBuffers)
    {
        requiredBoneCount = Math.Max(1, requiredBoneCount);

        var skeleton = (hkaSkeleton*)Marshal.AllocHGlobal(sizeof(hkaSkeleton));
        new Span<byte>(skeleton, sizeof(hkaSkeleton)).Clear();
        allocatedBuffers.Add((nint)skeleton);

        var poseBuffer = (hkQsTransformf*)Marshal.AllocHGlobal(requiredBoneCount * sizeof(hkQsTransformf));
        new Span<byte>(poseBuffer, requiredBoneCount * sizeof(hkQsTransformf)).Clear();
        allocatedBuffers.Add((nint)poseBuffer);

        var identityTransform = new hkQsTransformf
        {
            Translation = new hkVector4f { X = 0f, Y = 0f, Z = 0f, W = 0f },
            Rotation = new hkQuaternionf { X = 0f, Y = 0f, Z = 0f, W = 1f },
            Scale = new hkVector4f { X = 1f, Y = 1f, Z = 1f, W = 0f },
        };

        var sharedCount = Math.Min(targetReferencePoseByIndex.Count, requiredBoneCount);
        for (int i = 0; i < sharedCount; i++)
            poseBuffer[i] = targetReferencePoseByIndex[i];

        for (int i = sharedCount; i < requiredBoneCount; i++)
            poseBuffer[i] = identityTransform;

        skeleton->ReferencePose = new hkArray<hkQsTransformf>
        {
            Data = poseBuffer,
            Length = requiredBoneCount,
            CapacityAndFlags = requiredBoneCount | unchecked((int)hkArray<hkQsTransformf>.hkArrayFlags.DontDeallocate),
        };

        return skeleton;
    }

    private static unsafe void ClearInjectedCompressedAnimationSkeleton(hkaAnimation* animation, hkaSkeleton* injectedSkeleton)
    {
        if (animation == null || injectedSkeleton == null)
            return;

        var skeletonField = GetCompressedAnimationSkeletonField(animation);
        if (skeletonField != null && *skeletonField == injectedSkeleton)
            *skeletonField = null;
    }

    private static unsafe int GetMaxReferencedBoneIndex(hkaAnimationBinding* binding)
    {
        if (binding == null)
            return -1;

        var transformTracks = binding->TransformTrackToBoneIndices;
        var maxReferencedIndex = -1;
        for (int trackIndex = 0; trackIndex < transformTracks.Length; trackIndex++)
        {
            var boneIndex = transformTracks[trackIndex];
            if (boneIndex > maxReferencedIndex)
                maxReferencedIndex = boneIndex;
        }

        return maxReferencedIndex;
    }
    private static unsafe hkArray<T> CreateOwnedArray<T>(ReadOnlySpan<T> data, List<nint> allocatedBuffers) where T : unmanaged
    {
        var count = data.Length;
        T* buffer = null;

        if (count > 0)
        {
            var bytes = checked(count * sizeof(T));
            buffer = (T*)Marshal.AllocHGlobal(bytes);
            data.CopyTo(new Span<T>(buffer, count));
            allocatedBuffers.Add((nint)buffer);
        }

        return new hkArray<T>
        {
            Data = buffer,
            Length = count,
            CapacityAndFlags = count | unchecked((int)hkArray<T>.hkArrayFlags.DontDeallocate),
        };
    }

    private static Dictionary<string, AnimationTargetSkeletonSnapshot> BuildTargetLookup(IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons)
    {
        var output = new Dictionary<string, AnimationTargetSkeletonSnapshot>(StringComparer.Ordinal);
        foreach (var skeleton in targetSkeletons.OrderByDescending(static s => s.BoneCount))
        {
            AddTargetLookupEntry(output, skeleton.NormalizedSkeletonName, skeleton);
            AddTargetLookupEntry(output, skeleton.NormalizedResourceName, skeleton);
            AddTargetLookupEntry(output, skeleton.HumanAnimationFamilyKey, skeleton);
        }

        return output;
    }

    private static AnimationTargetSkeletonSnapshot? ResolveTargetSkeleton(string originalSkeletonName, string normalizedOriginalSkeleton, IReadOnlyDictionary<string, AnimationTargetSkeletonSnapshot> targetLookup, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, int maxReferencedIndex)
    {
        if (!string.IsNullOrWhiteSpace(normalizedOriginalSkeleton) && targetLookup.TryGetValue(normalizedOriginalSkeleton, out var exact))
            return exact;

        var markerBoneName = ExtractBindingMarkerBoneName(originalSkeletonName);
        if (!string.IsNullOrWhiteSpace(markerBoneName))
        {
            var markerMatch = ChooseBestTargetSkeletonCandidate(
                targetSkeletons.Where(snapshot => snapshot.BoneNameToIndex.ContainsKey(markerBoneName)),
                maxReferencedIndex);
            if (markerMatch != null)
                return markerMatch;
        }

        var humanAnimationFamilyKey = XivAnimationSkeletonIdentity.NormalizeHumanAnimationFamilyKey(originalSkeletonName);
        if (!string.IsNullOrWhiteSpace(humanAnimationFamilyKey))
        {
            var familyMatch = ChooseBestTargetSkeletonCandidate(
                targetSkeletons.Where(snapshot => string.Equals(snapshot.HumanAnimationFamilyKey, humanAnimationFamilyKey, StringComparison.Ordinal)),
                maxReferencedIndex);
            if (familyMatch != null)
                return familyMatch;

            if (humanAnimationFamilyKey.StartsWith("human-partial:", StringComparison.Ordinal))
                return null;
        }

        if (!string.IsNullOrWhiteSpace(normalizedOriginalSkeleton))
        {
            var fuzzyMatch = ChooseBestTargetSkeletonCandidate(
                targetSkeletons.Where(target =>
                    target.NormalizedSkeletonName.Contains(normalizedOriginalSkeleton, StringComparison.Ordinal)
                    || normalizedOriginalSkeleton.Contains(target.NormalizedSkeletonName, StringComparison.Ordinal)
                    || target.NormalizedResourceName.Contains(normalizedOriginalSkeleton, StringComparison.Ordinal)
                    || normalizedOriginalSkeleton.Contains(target.NormalizedResourceName, StringComparison.Ordinal)),
                maxReferencedIndex);
            if (fuzzyMatch != null)
                return fuzzyMatch;
        }

        var preferredHumanAnimation = ChooseBestTargetSkeletonCandidate(
            targetSkeletons.Where(static s => s.IsHumanAnimationSkeleton),
            maxReferencedIndex);
        if (preferredHumanAnimation != null)
            return preferredHumanAnimation;

        if (targetSkeletons.Count == 1)
            return targetSkeletons[0];

        return null;
    }

    private static string ExtractBindingMarkerBoneName(string? skeletonName)
    {
        if (string.IsNullOrWhiteSpace(skeletonName))
            return string.Empty;

        var normalized = skeletonName.Replace('\\', '/').Trim();
        var lastColon = normalized.LastIndexOf(':');
        if (lastColon >= 0 && lastColon < normalized.Length - 1)
            return normalized[(lastColon + 1)..].Trim().ToLowerInvariant();

        return XivAnimationSkeletonIdentity.NormalizeSkeletonKey(normalized);
    }

    private static AnimationTargetSkeletonSnapshot? ChooseBestTargetSkeletonCandidate(IEnumerable<AnimationTargetSkeletonSnapshot> candidates, int maxReferencedIndex)
    {
        AnimationTargetSkeletonSnapshot? bestAdequate = null;
        AnimationTargetSkeletonSnapshot? bestFallback = null;

        foreach (var candidate in candidates)
        {
            if (candidate == null || candidate.BoneCount <= 0)
                continue;

            if (candidate.BoneCount > maxReferencedIndex)
            {
                if (bestAdequate == null || candidate.BoneCount < bestAdequate.BoneCount)
                    bestAdequate = candidate;
            }
            else
            {
                if (bestFallback == null || candidate.BoneCount > bestFallback.BoneCount)
                    bestFallback = candidate;
            }
        }

        return bestAdequate ?? bestFallback;
    }

    private static PapContainerReadStatus TryReadPapContainer(string filePath, out PapContainerData papContainer, out string failure)
    {
        papContainer = default!;
        failure = string.Empty;

        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(filePath);
        }
        catch (Exception ex)
        {
            failure = $"Could not read PAP from disk: {ex.Message}";
            return PapContainerReadStatus.Invalid;
        }

        if (bytes.Length < 64)
        {
            failure = "PAP file was too small to be valid";
            return PapContainerReadStatus.Invalid;
        }

        using var reader = new BinaryReader(new MemoryStream(bytes, writable: false));

        if (reader.ReadUInt32() != 0x20706170)
        {
            failure = "PAP magic was invalid";
            return PapContainerReadStatus.Invalid;
        }

        reader.ReadUInt16();
        reader.ReadUInt16();
        reader.ReadUInt16();
        reader.ReadUInt16();

        byte type = reader.ReadByte();
        reader.ReadByte();

        int headerSize = reader.ReadInt32();
        int havokOffset = reader.ReadInt32();
        int footerOffset = reader.ReadInt32();

        if (headerSize <= 0 || headerSize > havokOffset)
        {
            failure = "PAP header contained an invalid header size";
            return PapContainerReadStatus.Invalid;
        }

        if (havokOffset <= 0 || footerOffset <= 0 || footerOffset <= havokOffset)
        {
            failure = "PAP header contained invalid Havok offsets";
            return PapContainerReadStatus.Invalid;
        }

        if (havokOffset >= bytes.Length || footerOffset > bytes.Length)
        {
            failure = "PAP offsets pointed outside the file";
            return PapContainerReadStatus.Invalid;
        }

        int havokSize = footerOffset - havokOffset;
        if (havokSize <= 32 || havokSize > MaxHavokBytes)
        {
            failure = "PAP Havok section had an invalid size";
            return PapContainerReadStatus.Invalid;
        }

        var havokBytes = new byte[havokSize];
        Buffer.BlockCopy(bytes, havokOffset, havokBytes, 0, havokSize);

        var headerBytes = new byte[havokOffset];
        Buffer.BlockCopy(bytes, 0, headerBytes, 0, havokOffset);

        var footerBytes = new byte[bytes.Length - footerOffset];
        Buffer.BlockCopy(bytes, footerOffset, footerBytes, 0, footerBytes.Length);

        papContainer = new PapContainerData(headerSize, havokOffset, footerOffset, type == 0, headerBytes, havokBytes, footerBytes);
        return PapContainerReadStatus.Valid;
    }


    private static byte[] BuildPapFromRewrittenHkx(PapContainerData originalPap, byte[] rewrittenHkx)
    {
        var unpaddedFooterOffset = originalPap.HavokOffset + rewrittenHkx.Length;
        var originalFooterRemainder = originalPap.FooterOffset & 3;
        var padding = (originalFooterRemainder - (unpaddedFooterOffset & 3) + 4) & 3;
        var rewrittenFooterOffset = unpaddedFooterOffset + padding;

        var output = new byte[originalPap.HeaderBytes.Length + rewrittenHkx.Length + padding + originalPap.FooterBytes.Length];
        Buffer.BlockCopy(originalPap.HeaderBytes, 0, output, 0, originalPap.HeaderBytes.Length);
        Buffer.BlockCopy(rewrittenHkx, 0, output, originalPap.HeaderBytes.Length, rewrittenHkx.Length);
        Buffer.BlockCopy(originalPap.FooterBytes, 0, output, rewrittenFooterOffset, originalPap.FooterBytes.Length);
        BinaryPrimitives.WriteInt32LittleEndian(output.AsSpan(22, sizeof(int)), rewrittenFooterOffset);
        return output;
    }

    private unsafe bool TryVerifyMaterializedPap(string rewrittenPath, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, PapTargetHeader header, int expectedBindingCount, IReadOnlyList<SecondaryMotionEvidence> secondaryEvidence, out string failure, bool startupBypass = false)
    {
        failure = string.Empty;
        var readStatus = TryReadPapContainer(rewrittenPath, out var papContainer, out var readFailure);
        if (readStatus != PapContainerReadStatus.Valid)
        {
            failure = readStatus == PapContainerReadStatus.PassThroughOriginal
                ? "Rewritten PAP verification produced an unsupported Havok payload"
                : readFailure;
            return false;
        }

        var tempHkxPath = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()) + ".hkx";
        File.WriteAllBytes(tempHkxPath, papContainer.HavokBytes);
        var tempHkxPathAnsi = Marshal.StringToHGlobalAnsi(tempHkxPath);
        hkResource* resource = null;
        try
        {
            var loadOptions = stackalloc hkSerializeUtil.LoadOptions[1];
            loadOptions->TypeInfoRegistry = hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry();
            loadOptions->ClassNameRegistry = hkBuiltinTypeRegistry.Instance()->GetClassNameRegistry();
            loadOptions->Flags = new hkFlags<hkSerializeUtil.LoadOptionBits, int>
            {
                Storage = (int)hkSerializeUtil.LoadOptionBits.Default
            };

            resource = hkSerializeUtil.LoadFromFile((byte*)tempHkxPathAnsi, null, loadOptions);
            if (resource == null)
            {
                failure = "Rewritten PAP verification could not reload the emitted Havok payload";
                return false;
            }

            var rootLevelName = "hkRootLevelContainer"u8;
            fixed (byte* rootName = rootLevelName)
            {
                var container = (hkRootLevelContainer*)resource->GetContentsPointer(rootName, hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry());
                if (container == null)
                {
                    failure = "Rewritten PAP verification could not resolve the Havok root container";
                    return false;
                }

                var animationName = "hkaAnimationContainer"u8;
                fixed (byte* animName = animationName)
                {
                    var animationContainer = (hkaAnimationContainer*)container->findObjectByName(animName, null);
                    if (animationContainer == null)
                    {
                        failure = "Rewritten PAP verification could not resolve the animation container";
                        return false;
                    }

                    if (header.HavokIndices.Any(index => index >= animationContainer->Animations.Length))
                    {
                        failure = "The selected target PAP lookup names reference an absent Havok animation index.";
                        return false;
                    }
                    if (!TryValidatePatchedBindingsInMemory(animationContainer, targetSkeletons, expectedBindingCount, secondaryEvidence, out failure))
                        return false;
                    if (startupBypass && !VerifyShortenedStartup(animationContainer, out failure))
                        return false;
                    foreach (var evidence in secondaryEvidence)
                    {
                        if (evidence.BindingIndex < 0 || evidence.BindingIndex >= animationContainer->Bindings.Length)
                        {
                            failure = "Secondary motion verification lost a target animation binding.";
                            return false;
                        }
                        var binding = animationContainer->Bindings[evidence.BindingIndex].ptr;
                        if (binding == null || !AsSpan(binding->TransformTrackToBoneIndices).SequenceEqual(evidence.Tracks)
                            || binding->Animation.ptr == null || binding->Animation.ptr->Type != hkaAnimation.AnimationType.InterleavedAnimation
                            || TransformSampleDigest((HkaInterleavedUncompressedAnimation*)binding->Animation.ptr) != evidence.SampleDigest)
                        {
                            failure = "Secondary motion verification did not recover the exact baked target transform keys and binding.";
                            return false;
                        }
                    }
                }
            }

            return true;
        }
        finally
        {
            if (resource != null)
                ((hkReferencedObject*)resource)->RemoveReference();
            Marshal.FreeHGlobal(tempHkxPathAnsi);
            try { File.Delete(tempHkxPath); } catch { }
        }
    }

    private static unsafe bool TrySaveResourceToHkx(hkResource* resource, out byte[] rewrittenHkx, out string failure)
    {
        rewrittenHkx = Array.Empty<byte>();
        failure = string.Empty;

        string tempFile = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()) + ".hkx";
        var tempFileAnsi = Marshal.StringToHGlobalAnsi(tempFile);

        try
        {
            var rootLevelName = "hkRootLevelContainer"u8;
            fixed (byte* rootName = rootLevelName)
            {
                var rootPointer = (hkRootLevelContainer*)resource->GetContentsPointer(rootName, hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry());
                if (rootPointer == null)
                {
                    failure = "Havok root pointer was unavailable during save";
                    return false;
                }

                var rootClass = hkBuiltinTypeRegistry.Instance()->GetClassNameRegistry()->GetClassByName(rootName);
                if (rootClass == null)
                {
                    failure = "Havok root class was unavailable during save";
                    return false;
                }

                hkOstream* outputStream = stackalloc hkOstream[1];
                outputStream->Ctor((byte*)tempFileAnsi);

                try
                {
                    hkResult* result = stackalloc hkResult[1];
                    var options = new hkSerializeUtil.SaveOptions
                    {
                        Flags = new hkFlags<hkSerializeUtil.SaveOptionBits, int>
                        {
                            Storage = (int)hkSerializeUtil.SaveOptionBits.Default
                        }
                    };

                    hkSerializeUtil.Save(result, rootPointer, rootClass, outputStream->StreamWriter.ptr, options);
                    if (result->Result != hkResult.hkResultEnum.Success)
                    {
                        failure = "Havok serializer returned failure";
                        return false;
                    }
                }
                finally
                {
                    outputStream->Dtor();
                }
            }

            rewrittenHkx = File.ReadAllBytes(tempFile);
            if (rewrittenHkx.Length == 0)
            {
                failure = "Havok serializer returned an empty HKX payload";
                return false;
            }

            return true;
        }
        catch (Exception ex)
        {
            failure = ex.Message;
            return false;
        }
        finally
        {
            Marshal.FreeHGlobal(tempFileAnsi);
            try { File.Delete(tempFile); } catch { }
        }
    }


    private unsafe bool TryValidatePatchedBindingsInMemory(hkaAnimationContainer* animationContainer, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons, int expectedBindingCount, IReadOnlyList<SecondaryMotionEvidence> secondaryEvidence, out string failure)
    {
        failure = string.Empty;

        if (animationContainer == null)
        {
            failure = "Animation container was null during in-memory verification";
            return false;
        }

        var indexedAnimations = new HashSet<nint>();
        for (var i = 0; i < animationContainer->Animations.Length; i++)
        {
            var item = animationContainer->Animations[i].ptr;
            if (item == null || item->Type != hkaAnimation.AnimationType.InterleavedAnimation)
            {
                failure = $"PAP animation table entry {i} did not contain a rebuilt target motion.";
                return false;
            }
            indexedAnimations.Add((nint)item);
        }
        if (indexedAnimations.Count == 0 || animationContainer->Skeletons.Length != 0)
        {
            failure = "Patched PAP has no indexed target animation or still embeds the source skeleton.";
            return false;
        }

        var actualBindingCount = animationContainer->Bindings.Length;
        if (expectedBindingCount > 0 && actualBindingCount != expectedBindingCount)
        {
            failure = $"Patched animation binding count changed unexpectedly ({expectedBindingCount} -> {actualBindingCount})";
            return false;
        }

        for (int bindingIndex = 0; bindingIndex < actualBindingCount; bindingIndex++)
        {
            var binding = animationContainer->Bindings[bindingIndex].ptr;
            if (binding == null)
                continue;

            var animation = (hkaAnimation*)binding->Animation.ptr;
            if (animation == null || !indexedAnimations.Contains((nint)animation))
            {
                failure = $"Patched PAP binding {bindingIndex} does not reference a rebuilt indexed animation";
                return false;
            }

            if (animation->NumberOfTransformTracks != binding->TransformTrackToBoneIndices.Length)
            {
                failure = $"Patched PAP binding {bindingIndex} track map length {binding->TransformTrackToBoneIndices.Length} did not match animation track count {animation->NumberOfTransformTracks}";
                return false;
            }

            if (animation->Type == hkaAnimation.AnimationType.InterleavedAnimation
                && !TryValidateInterleavedFrameLayout(animation, bindingIndex, out failure))
            {
                return false;
            }

            if (!TryValidateBindingSideArrayCounts(binding, animation, bindingIndex, out failure))
                return false;
        }

        var targetLookup = BuildTargetLookup(targetSkeletons);
        for (int bindingIndex = 0; bindingIndex < actualBindingCount; bindingIndex++)
        {
            var binding = animationContainer->Bindings[bindingIndex].ptr;
            if (binding == null)
                continue;
            var tracks = binding->TransformTrackToBoneIndices;
            short maxIndex = -1;
            for (int i = 0; i < tracks.Length; i++)
                if (tracks[i] > maxIndex) maxIndex = tracks[i];
            var originalSkeletonName = binding->OriginalSkeletonName.String ?? string.Empty;
            var targetSkeleton = ResolveTargetSkeleton(originalSkeletonName, XivAnimationSkeletonIdentity.NormalizeSkeletonKey(originalSkeletonName), targetLookup, targetSkeletons, maxIndex);
            if (targetSkeleton == null || !string.Equals(originalSkeletonName, targetSkeleton.SkeletonName, StringComparison.Ordinal))
            {
                failure = $"Patched PAP binding {bindingIndex} did not name the selected target skeleton during verification";
                return false;
            }
            var motion = (HkaInterleavedUncompressedAnimation*)binding->Animation.ptr;
            var preserved = secondaryEvidence.FirstOrDefault(e => e.BindingIndex == bindingIndex && e.PreserveAuthoredPose);
            for (int i = 0; i < tracks.Length; i++)
            {
                var boneIndex = tracks[i];
                if (boneIndex >= 0 && boneIndex >= targetSkeleton.BoneCount)
                {
                    failure = $"Patched PAP binding {bindingIndex} still referenced target bone index {boneIndex} outside skeleton '{targetSkeleton.SkeletonName}'";
                    return false;
                }
                if (boneIndex < 0 || (preserved is not null && i < preserved.BaseTrackCount)) continue;
                if (boneIndex >= targetSkeleton.ReferencePoseByIndex.Count)
                {
                    failure = $"Patched PAP binding {bindingIndex} has no target reference scale for bone {boneIndex}.";
                    return false;
                }
                var expected = targetSkeleton.ReferencePoseByIndex[boneIndex].Scale;
                bool additive = binding->BlendHint.Storage == 2;
                for (var frameIndex = i; frameIndex < motion->Transforms.Length; frameIndex += tracks.Length)
                {
                    var scale = motion->Transforms[frameIndex].Scale;
                    if (scale.X != (additive ? 1f : expected.X) || scale.Y != (additive ? 1f : expected.Y) || scale.Z != (additive ? 1f : expected.Z))
                    {
                        failure = $"Patched PAP binding {bindingIndex} still contains unintended source scale keys for target bone {boneIndex}.";
                        return false;
                    }
                }
            }
        }

        return true;
    }

}
