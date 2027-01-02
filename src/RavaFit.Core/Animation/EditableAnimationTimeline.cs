using System.Numerics;

namespace RavaFit.Core.Animation;

public readonly record struct AnimationPose(Vector3 Translation, Quaternion Rotation, Vector3 Scale)
{
    public static AnimationPose Interpolate(AnimationPose a, AnimationPose b, float amount)
        => new(Vector3.Lerp(a.Translation, b.Translation, amount),
            Quaternion.Normalize(Quaternion.Slerp(a.Rotation, b.Rotation, amount)), Vector3.Lerp(a.Scale, b.Scale, amount));

    internal bool Valid => float.IsFinite(Translation.X) && float.IsFinite(Translation.Y) && float.IsFinite(Translation.Z)
        && float.IsFinite(Scale.X) && float.IsFinite(Scale.Y) && float.IsFinite(Scale.Z)
        && float.IsFinite(Rotation.LengthSquared()) && Rotation.LengthSquared() > 1e-8f;
}

/// <summary>Uniformly sampled local-space transforms and float curves. The original
/// sequence remains independent, allowing a non-destructive editor reset.</summary>
public sealed class EditableAnimationTimeline
{
    private readonly AnimationPose[] originalTransforms;
    private readonly float[] originalFloats;
    private readonly float originalDuration;
    private AnimationPose[] transforms;
    private float[] floats;
    private float duration;
    private readonly HashSet<(int Frame, int Track)> editedSamples = [];
    public EditableAnimationTimeline(float durationSeconds, IReadOnlyList<string> boneNames,
        IReadOnlyList<short> parentIndices, IReadOnlyList<AnimationPose> referencePose,
        IReadOnlyList<short> trackBoneIndices, AnimationPose[] frames, float[] floatFrames, int floatTrackCount,
        bool canChangeTiming = true, bool canMakeLoop = true, bool canFindLoop = true)
    {
        BoneNames = Array.AsReadOnly(boneNames.ToArray());
        ParentIndices = Array.AsReadOnly(parentIndices.ToArray());
        ReferencePose = Array.AsReadOnly(referencePose.ToArray());
        TrackBoneIndices = Array.AsReadOnly(trackBoneIndices.ToArray());
        FloatTrackCount = floatTrackCount;
        CanChangeTiming = canChangeTiming;
        CanMakeLoop = canMakeLoop;
        CanFindLoop = canFindLoop;
        if (BoneNames.Count == 0 || ParentIndices.Count != BoneNames.Count || ReferencePose.Count != BoneNames.Count
            || TrackCount <= 0 || frames.Length % TrackCount != 0 || frames.Length / TrackCount < 2
            || FloatTrackCount < 0 || floatFrames.Length != checked(frames.Length / TrackCount * FloatTrackCount)
            || TrackBoneIndices.Any(x => x < 0 || x >= BoneNames.Count)
            || TrackBoneIndices.Distinct().Count() != TrackCount
            || !float.IsFinite(durationSeconds) || durationSeconds <= 0
            || frames.Any(x => !x.Valid) || ReferencePose.Any(x => !x.Valid)
            || floatFrames.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("This animation has unreadable pose data.");
        for (int i = 0; i < ParentIndices.Count; i++)
        {
            int parent = ParentIndices[i], count = 0;
            while (parent >= 0)
            {
                if (parent >= ParentIndices.Count || ++count > ParentIndices.Count)
                    throw new InvalidDataException("The animation's bone hierarchy is invalid.");
                parent = ParentIndices[parent];
            }
        }
        transforms = (AnimationPose[])frames.Clone();
        floats = (float[])floatFrames.Clone();
        originalTransforms = (AnimationPose[])frames.Clone();
        originalFloats = (float[])floatFrames.Clone();
        duration = originalDuration = durationSeconds;
    }
    public IReadOnlyList<string> BoneNames { get; }
    public IReadOnlyList<short> ParentIndices { get; }
    public IReadOnlyList<AnimationPose> ReferencePose { get; }
    public IReadOnlyList<short> TrackBoneIndices { get; }
    public int FloatTrackCount { get; }
    public int TrackCount => TrackBoneIndices.Count;
    public int FrameCount => transforms.Length / TrackCount;
    public float DurationSeconds => duration;
    public float OriginalDurationSeconds => originalDuration;
    public bool CanChangeTiming { get; }
    public bool CanMakeLoop { get; }
    public bool CanFindLoop { get; }
    public bool TimingChanged { get; private set; }
    public bool HasChanges => TimingChanged || !transforms.AsSpan().SequenceEqual(originalTransforms) || !floats.AsSpan().SequenceEqual(originalFloats);
    public float TimeOfFrame(int frame) => Math.Clamp(frame, 0, FrameCount-1) * duration / (FrameCount-1);
    public int FrameAt(float seconds)
    {
        if(!float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
        return (int)MathF.Round(Math.Clamp(seconds/duration,0,1)*(FrameCount-1));
    }
    public AnimationPose GetPose(int frame,int track)
    {
        if(frame<0||frame>=FrameCount||track<0||track>=TrackCount) throw new ArgumentOutOfRangeException(nameof(track));
        return transforms[checked(frame*TrackCount+track)];
    }
    public void SetPose(int frame, int track, AnimationPose pose)
    {
        if (frame < 0 || frame >= FrameCount || track < 0 || track >= TrackCount || !pose.Valid)
            throw new ArgumentOutOfRangeException(nameof(pose));
        int index=frame*TrackCount+track;
        var prior=transforms[index];
        // Preserve unmodified quaternion bytes on position/scale changes.
        var next=pose.Rotation==prior.Rotation ? pose : pose with { Rotation = Quaternion.Normalize(pose.Rotation) };
        if (prior==next) return;
        transforms[index] = next;
        editedSamples.Add((frame,track));
    }
    /// <summary>Markers for explicitly edited samples only. Original PAP samples
    /// are dense baked animation data, not reconstructed authored keyframes.</summary>
    public IEnumerable<int> EditedFrames(int track = -1) => editedSamples
        .Where(x => track < 0 || x.Track == track).Select(x => x.Frame).Distinct().Order();

    public IReadOnlyList<AnimationPose> SampleFrame(int frame)
    {
        var result=ReferencePose.ToArray();
        for (int track=0;track<TrackCount;track++)
            result[TrackBoneIndices[track]]=GetPose(frame,track);
        return result;
    }
    public IReadOnlyList<AnimationPose> Sample(float seconds)
    {
        var result = ReferencePose.ToArray();
        for (int track = 0; track < TrackCount; track++)
            result[TrackBoneIndices[track]] = SampleTrack(seconds,track);
        return result;
    }
    public AnimationPose SampleTrack(float seconds, int track)
    {
        var (a,b,t) = Bracket(seconds);
        return t == 0 ? GetPose(a,track) : AnimationPose.Interpolate(GetPose(a,track), GetPose(b,track), t);
    }
    private (int,int,float) Bracket(float seconds)
    {
        if (!float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
        var f = Math.Clamp(seconds / duration, 0, 1) * (FrameCount - 1);
        int a = (int)MathF.Floor(f);
        return (a,Math.Min(a + 1,FrameCount - 1),f-a);
    }
    private float SampleFloat(float seconds, int track)
    {
        var (a,b,t) = Bracket(seconds);
        return floats[a*FloatTrackCount+track] + (floats[b*FloatTrackCount+track]-floats[a*FloatTrackCount+track])*t;
    }
    public void Trim(float start, float end)
    {
        RequireTiming();
        int a = FrameAt(start), b = FrameAt(end);
        if (a >= b) throw new InvalidOperationException("Keep at least two timeline frames.");
        if (a == 0 && b == FrameCount-1) return;
        Replace(Enumerable.Range(a,b-a+1).ToArray(), TimeOfFrame(b)-TimeOfFrame(a));
    }
    public void RemoveRange(float start,float end)
    {
        RequireTiming();
        int a = FrameAt(start), b = FrameAt(end);
        if (a >= b) throw new InvalidOperationException("Select a range to remove.");
        // Remove all samples inside the selection, including its start but
        // excluding its end. Surviving samples retain their exact values.
        var kept = Enumerable.Range(0,FrameCount).Where(f => f < a || f >= b).ToArray();
        if (kept.Length < 2) throw new InvalidOperationException("Keep at least two timeline frames.");
        Replace(kept, duration * (kept.Length-1)/(FrameCount-1));
    }
    public void ChangeSpeed(float multiplier)
    {
        RequireTiming();
        if (!float.IsFinite(multiplier) || multiplier <= 0) throw new ArgumentOutOfRangeException(nameof(multiplier));
        if (multiplier == 1f) return;
        var next = duration / multiplier;
        if (next < 1f/30f || next > 1000f) throw new InvalidOperationException("Choose a speed that leaves at least one frame of animation.");
        duration = next;
        TimingChanged = true;
    }
    private void RequireTiming()
    {
        if (!CanChangeTiming) throw new InvalidOperationException("This animation contains timed effects or movement that cannot be edited safely.");
    }
    private void Replace(int[] kept,float nextDuration)
    {
        var next = new AnimationPose[checked(kept.Length*TrackCount)];
        var nextFloats = new float[checked(kept.Length*FloatTrackCount)];
        for (int i=0;i<kept.Length;i++)
        {
            transforms.AsSpan(kept[i]*TrackCount,TrackCount).CopyTo(next.AsSpan(i*TrackCount));
            floats.AsSpan(kept[i]*FloatTrackCount,FloatTrackCount).CopyTo(nextFloats.AsSpan(i*FloatTrackCount));
        }
        // Keep explicit sample markers on the surviving frame indices, rather
        // than labeling every resampled frame as an authored key.
        var mapping=kept.Select((old,index)=>(old,index)).ToDictionary(x=>x.old,x=>x.index);
        var marks=editedSamples.Where(x=>mapping.ContainsKey(x.Frame)).Select(x=>(mapping[x.Frame],x.Track)).ToArray();
        editedSamples.Clear();
        editedSamples.UnionWith(marks);
        transforms = next; floats = nextFloats; duration=nextDuration; TimingChanged = true;
    }
    public sealed record LoopRange(float StartSeconds,float EndSeconds,int Cycles,float SeamCost);
    public LoopRange SuggestLoopRange()
    {
        var result=BuildLoop(true);
        var factor=duration/(result.FrameCount-1);
        return new(result.Start*factor,result.End*factor,result.Cycles,result.SeamCost);
    }
    public void MakeLoop(bool autoFind)
    {
        var result=BuildLoop(autoFind);
        transforms=result.Frames.Select(p=>new AnimationPose(p.Translation,p.Rotation,p.Scale)).ToArray();
        floats=result.Floats;
        // A new blended sequence no longer has a one-to-one set of edits.
        editedSamples.Clear();
    }
    private AnimationLoopBuilder.Result BuildLoop(bool autoFind)
    {
        if(!CanMakeLoop) throw new InvalidOperationException("This animation has separate root movement that cannot be looped safely.");
        static AnimationRetargetMath.Pose Convert(AnimationPose p)=>new(p.Translation,p.Rotation,p.Scale);
        return AnimationLoopBuilder.Build(transforms.Select(Convert).ToArray(),CopyFloats(),FrameCount,TrackCount,FloatTrackCount,duration,
            new(BoneNames,ParentIndices,ReferencePose.Select(Convert).ToArray(),TrackBoneIndices),allowInteriorWindow:autoFind&&CanFindLoop);
    }
    /// <summary>Preview the same physics baker used during export, without
    /// mutating the editable source. The preview can include additional bones;
    /// keep editing/saving the original timeline, not this derived copy.</summary>
    public EditableAnimationTimeline PreviewPhysics(SecondaryMotionOptions options,bool loop)
    {
        static AnimationRetargetMath.Pose Convert(AnimationPose p)=>new(p.Translation,p.Rotation,p.Scale);
        var baked=SecondaryMotionBaker.Bake(BoneNames,ParentIndices,ReferencePose.Select(Convert).ToArray(),
            TrackBoneIndices.ToArray(),transforms.Select(Convert).ToArray(),FrameCount,duration,options,loop);
        if((options.HasFlag(SecondaryMotionOptions.Skirt)&&baked.ChangedSkirtTracks.Length==0)
            || (options.HasFlag(SecondaryMotionOptions.Tail)&&baked.ChangedTailTracks.Length==0))
            throw new InvalidOperationException("No natural movement could be generated for the selected physics bones.");
        return new(duration,BoneNames,ParentIndices,ReferencePose,baked.Tracks,
            baked.Frames.Select(p=>new AnimationPose(p.Translation,p.Rotation,p.Scale)).ToArray(),CopyFloats(),FloatTrackCount,
            false,false,false);
    }

    public void Reset()
    {
        transforms=(AnimationPose[])originalTransforms.Clone();
        floats=(float[])originalFloats.Clone();
        duration=originalDuration;
        TimingChanged=false;
        editedSamples.Clear();
    }
    public EditableAnimationTimeline Clone()
    {
        var result = new EditableAnimationTimeline(originalDuration,BoneNames,ParentIndices,ReferencePose,TrackBoneIndices,originalTransforms,originalFloats,FloatTrackCount,CanChangeTiming,CanMakeLoop,CanFindLoop);
        result.transforms = (AnimationPose[])transforms.Clone(); result.floats=(float[])floats.Clone();
        result.duration=duration; result.TimingChanged=TimingChanged;
        result.editedSamples.UnionWith(editedSamples);
        return result;
    }
    public AnimationPose[] CopyTransforms() => (AnimationPose[])transforms.Clone();
    public float[] CopyFloats() => (float[])floats.Clone();
}
