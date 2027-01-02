using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using RavaFit.Core.Animation;
using FFXIVClientStructs.Havok.Animation;
using FFXIVClientStructs.Havok.Animation.Animation;
using FFXIVClientStructs.Havok.Animation.Rig;
using FFXIVClientStructs.Havok.Common.Base.Math.QsTransform;
using FFXIVClientStructs.Havok.Common.Base.Math.Vector;
using FFXIVClientStructs.Havok.Common.Base.Math.Quaternion;
using FFXIVClientStructs.Havok.Common.Base.Object;
using FFXIVClientStructs.Havok.Common.Base.Types;
using FFXIVClientStructs.Havok.Common.Serialize.Resource;
using FFXIVClientStructs.Havok.Common.Serialize.Util;

namespace RavaFit.Services.Animation;

internal sealed partial class AnimationPapRetargeter
{
    private sealed record EditorNativeResult(EditableAnimationTimeline Timeline, byte[]? Hkx, SecondaryMotionEvidence? Evidence);

    internal async Task<EditableAnimationTimeline> LoadEditorTimelineAsync(string sourcePath,
        IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig, IReadOnlyList<AnimationTargetSkeletonSnapshot> targetRig,
        PapTargetHeader targetHeader, CancellationToken token)
    {
        var result = await ProcessEditorTimelineAsync(sourcePath,sourceRig,targetRig,targetHeader,null,token).ConfigureAwait(false);
        return result.Timeline;
    }

    internal async Task SaveEditorTimelineAsync(string sourcePath,string destinationPath,
        IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig,IReadOnlyList<AnimationTargetSkeletonSnapshot> targetRig,
        PapTargetHeader targetHeader,EditableAnimationTimeline timeline,CancellationToken token)
    {
        var preparation=PreparePapRewrite(sourcePath);
        var prepared=preparation.Context ?? throw new InvalidDataException(preparation.ImmediateResult?.Reason);
        try
        {
            var sourceHeader=PapTargetHeader.Read(await File.ReadAllBytesAsync(sourcePath,token).ConfigureAwait(false));
            sourceHeader.ValidateSelectedTarget(targetHeader,targetHeader.RaceCode);
            var result=await ProcessEditorTimelineAsync(sourcePath,sourceRig,targetRig,targetHeader,timeline,token).ConfigureAwait(false);
            var rebuilt=BuildPapFromRewrittenHkx(prepared.PapContainer,result.Hkx!);
            var bytes=sourceHeader.ApplySelectedTargetAndTimeline(rebuilt,targetHeader,targetHeader.RaceCode);
            if (timeline.TimingChanged)
            {
                int offset=BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(22));
                PapEditableTiming.Resize(bytes.AsSpan(offset),targetHeader.Names[0],result.Timeline.DurationSeconds).CopyTo(bytes,offset);
            }
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);
            string temp=destinationPath+".tmp";
            try
            {
                await File.WriteAllBytesAsync(temp,bytes,token).ConfigureAwait(false);
                await NativeHavokGate.WaitAsync(token).ConfigureAwait(false);
                try
                {
                    var verify=await RunOnFrameworkThread(()=>TryVerifyMaterializedPap(temp,targetRig,PapTargetHeader.Read(bytes),1,[result.Evidence!],out var failure)?(true,""):(false,failure)).ConfigureAwait(false);
                    if(!verify.Item1) throw new InvalidDataException(verify.Item2);
                }
                finally {NativeHavokGate.Release();}
                File.Move(temp,destinationPath,true);
            }
            finally {try{File.Delete(temp);}catch{}}
        }
        finally {CleanupPreparedPapRewrite(prepared);}
    }

    private async Task<EditorNativeResult> ProcessEditorTimelineAsync(string sourcePath,
        IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig,IReadOnlyList<AnimationTargetSkeletonSnapshot> targetRig,
        PapTargetHeader targetHeader,EditableAnimationTimeline? editor,CancellationToken token)
    {
        var sourceHeader=PapTargetHeader.Read(await File.ReadAllBytesAsync(sourcePath,token).ConfigureAwait(false));
        sourceHeader.ValidateSelectedTarget(targetHeader,targetHeader.RaceCode);
        if(sourceHeader.AnimationCount!=1 || sourceHeader.HavokIndices[0]!=0)
            throw new InvalidDataException("This file contains several animation clips. Individual editing is not supported for this file.");
        var preparation=PreparePapRewrite(sourcePath);
        var prepared=preparation.Context ?? throw new InvalidDataException(preparation.ImmediateResult?.Reason);
        try
        {
            await NativeHavokGate.WaitAsync(token).ConfigureAwait(false);
            try
            {
                return await RunOnFrameworkThread(()=>ProcessEditorOnFramework(prepared,sourceRig,targetRig,
                    sourceHeader,editor)).ConfigureAwait(false);
            }
            finally {NativeHavokGate.Release();}
        }
        finally {CleanupPreparedPapRewrite(prepared);}
    }

    private unsafe EditorNativeResult ProcessEditorOnFramework(PapRewritePreparedContext prepared,
        IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig,IReadOnlyList<AnimationTargetSkeletonSnapshot> targetRig,
        PapTargetHeader sourceHeader,EditableAnimationTimeline? editor)
    {
        var path=Marshal.StringToHGlobalAnsi(prepared.TempHkxPath);
        hkResource* resource=null;
        try
        {
            var options=stackalloc hkSerializeUtil.LoadOptions[1];
            options->TypeInfoRegistry=hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry();
            options->ClassNameRegistry=hkBuiltinTypeRegistry.Instance()->GetClassNameRegistry();
            options->Flags=new hkFlags<hkSerializeUtil.LoadOptionBits,int>{Storage=(int)hkSerializeUtil.LoadOptionBits.Default};
            resource=hkSerializeUtil.LoadFromFile((byte*)path,null,options);
            if(resource==null) throw new InvalidDataException("Could not read the animation.");
            fixed(byte* rootName="hkRootLevelContainer"u8)
            fixed(byte* animName="hkaAnimationContainer"u8)
            {
                var root=(hkRootLevelContainer*)resource->GetContentsPointer(rootName,hkBuiltinTypeRegistry.Instance()->GetTypeInfoRegistry());
                var container=root==null?null:(hkaAnimationContainer*)root->findObjectByName(animName,null);
                if(container==null || container->Animations.Length!=1 || container->Bindings.Length!=1
                    || container->Animations.Data==null || container->Bindings.Data==null)
                    throw new InvalidDataException("This animation has several bound motions and cannot be edited as one clip.");
                var binding=container->Bindings[0].ptr;
                var anim=container->Animations[0].ptr;
                if(binding==null || anim==null || binding->Animation.ptr!=anim || binding->BlendHint.Storage!=0)
                    throw new InvalidDataException("This animation uses layered movement. It cannot be edited independently.");
                var analysis=AnalyzeAnimationBindings(container,sourceRig,targetRig,prepared.SourcePath,true);
                if(analysis.Blocked || analysis.BindingPatches.Count!=1)
                    throw new InvalidDataException("The animation's bones could not be matched safely.");
                var patch=analysis.BindingPatches[0];
                // A general-purpose editor must preserve the original authored
                // transform coordinate space. Port mismatched skeletons first.
                if(!patch.PreserveAuthoredPose || !CanPreserveSourcePose(patch.SourceSkeleton,patch.TargetSkeleton)
                    || patch.OriginalTracks.Any(index=>index<0)
                    || patch.OriginalTracks.Distinct().Count()!=patch.OriginalTracks.Length)
                    throw new InvalidDataException("Port this animation to its matching character first, then edit its poses.");
                var originalSkeletons=container->Skeletons;
                var originalAnimation=container->Animations[0];
                var originalBinding=*binding;
                var owned=new List<nint>();
                try
                {
                    if(!ApplyBindingPatchesInMemory(container,analysis.BindingPatches,owned,SecondaryMotionOptions.None,false,false,out _,out var failure))
                        throw new InvalidDataException(failure);
                    anim=container->Animations[0].ptr;
                    binding=container->Bindings[0].ptr;
                    if(anim==null || anim->Type!=hkaAnimation.AnimationType.InterleavedAnimation
                        || !TryValidateInterleavedFrameLayout(anim,0,out failure))
                        throw new InvalidDataException("The animation samples could not be decoded.");
                    var native=(HkaInterleavedUncompressedAnimation*)anim;
                    if(native->Transforms.Length>MaxHavokBytes/sizeof(hkQsTransformf))
                        throw new InvalidDataException("The animation is too large to edit safely.");
                    var rig=patch.TargetSkeleton;
                    var canTime=anim->ExtractedMotion.ptr==null
                        && AsSpan(anim->AnnotationTracks).ToArray().All(track=>track.Annotations.Length==0)
                        && PapEditableTiming.CanResize(prepared.PapContainer.FooterBytes,sourceHeader.Names[0]);
                    var timeline=new EditableAnimationTimeline(anim->Duration,
                        rig.BoneNamesByIndex.Select(b=>b??string.Empty).ToArray(),rig.ParentIndices,
                        rig.ReferencePoseByIndex.Select(ToEditorPose).ToArray(),AsSpan(binding->TransformTrackToBoneIndices).ToArray(),
                        AsSpan(native->Transforms).ToArray().Select(ToEditorPose).ToArray(),AsSpan(native->Floats).ToArray(),anim->NumberOfFloatTracks,canTime,anim->ExtractedMotion.ptr==null,canTime);
                    // Managed pose checks prove the semantic sentinel; also
                    // require the complete native record (including unused W
                    // components and NaN bits) to be identical across frames.
                    // It can then be copied verbatim even after trimming or a
                    // repeat operation changes frame count.
                    var raw=AsSpan(native->Transforms);
                    for(int track=0;track<timeline.TrackCount;track++)
                    {
                        if(timeline.IsTrackEditable(track)) continue;
                        var first=MemoryMarshal.AsBytes(raw.Slice(track,1));
                        for(int i=track+timeline.TrackCount;i<raw.Length;i+=timeline.TrackCount)
                            if(!first.SequenceEqual(MemoryMarshal.AsBytes(raw.Slice(i,1))))
                                throw new InvalidDataException("An unavailable animation control contains changing native data.");
                    }
                    if(editor==null) return new(timeline,null,null);
                    if(!editor.TrackBoneIndices.SequenceEqual(timeline.TrackBoneIndices)
                        || !editor.BoneNames.SequenceEqual(timeline.BoneNames)
                        || editor.FloatTrackCount!=timeline.FloatTrackCount
                        || editor.OriginalDurationSeconds!=timeline.OriginalDurationSeconds
                        || Enumerable.Range(0,timeline.TrackCount).Any(i=>editor.IsTrackEditable(i)!=timeline.IsTrackEditable(i))
                        || (editor.TimingChanged && !canTime))
                        throw new InvalidDataException("This animation changed while the editor was open.");
                    if(checked(editor.FrameCount*editor.TrackCount)>MaxHavokBytes/sizeof(hkQsTransformf))
                        throw new InvalidDataException("This edited animation is too large.");
                    var samples=editor.CopyTransforms().Select(FromEditorPose).ToArray();
                    for(int i=0;i<samples.Length;i++)
                    {
                        int track=i%editor.TrackCount;
                        if(!timeline.IsTrackEditable(track))
                        {
                            samples[i]=native->Transforms[track];
                            continue;
                        }
                        var prior=native->Transforms[Math.Min(timeline.FrameCount-1,i/editor.TrackCount)*editor.TrackCount+track];
                        samples[i].Translation.W=prior.Translation.W;
                        samples[i].Scale.W=prior.Scale.W;
                    }
                    native->Transforms=CreateOwnedArray<hkQsTransformf>(samples,owned);
                    native->Floats=CreateOwnedArray<float>(editor.CopyFloats(),owned);
                    // Match the embedded 30Hz game timeline exactly after a
                    // timing edit; a pose-only edit keeps original duration.
                    anim->Duration=editor.TimingChanged ? Math.Max(1,MathF.Round(editor.DurationSeconds*30))/30f : editor.DurationSeconds;
                    var evidence=new SecondaryMotionEvidence(0,AsSpan(binding->TransformTrackToBoneIndices).ToArray(),
                        TransformSampleDigest(native),0,0,true,editor.TrackCount);
                    if(!TryValidatePatchedBindingsInMemory(container,targetRig,1,[evidence],out failure)
                        || !TrySaveResourceToHkx(resource,out var hkx,out failure))
                        throw new InvalidDataException(failure);
                    // Duration in returned timeline is the serialized duration,
                    // used by the game timeline resize.
                    var emitted=new EditableAnimationTimeline(anim->Duration,timeline.BoneNames,timeline.ParentIndices,timeline.ReferencePose,
                        timeline.TrackBoneIndices,editor.CopyTransforms(),editor.CopyFloats(),editor.FloatTrackCount,canTime,timeline.CanMakeLoop,timeline.CanFindLoop);
                    return new(emitted,hkx,evidence);
                }
                finally
                {
                    *binding=originalBinding;
                    container->Animations.Data[0]=originalAnimation;
                    container->Skeletons=originalSkeletons;
                    foreach(var pointer in owned) if(pointer!=0) Marshal.FreeHGlobal(pointer);
                }
            }
        }
        finally
        {
            if(resource!=null) ((hkReferencedObject*)resource)->RemoveReference();
            Marshal.FreeHGlobal(path);
        }
    }

    private static AnimationPose ToEditorPose(hkQsTransformf pose)=>new(
        new Vector3(pose.Translation.X,pose.Translation.Y,pose.Translation.Z),
        new Quaternion(pose.Rotation.X,pose.Rotation.Y,pose.Rotation.Z,pose.Rotation.W),
        new Vector3(pose.Scale.X,pose.Scale.Y,pose.Scale.Z));
    private static hkQsTransformf FromEditorPose(AnimationPose pose)=>new()
    {
        Translation=new hkVector4f{X=pose.Translation.X,Y=pose.Translation.Y,Z=pose.Translation.Z,W=0},
        Rotation=new hkQuaternionf{X=pose.Rotation.X,Y=pose.Rotation.Y,Z=pose.Rotation.Z,W=pose.Rotation.W},
        Scale=new hkVector4f{X=pose.Scale.X,Y=pose.Scale.Y,Z=pose.Scale.Z,W=0}
    };
}
