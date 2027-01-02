using System.Numerics;
using System.Runtime.InteropServices;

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
    private readonly bool[] opaqueControls;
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
            || ReferencePose.Any(x => !x.Valid)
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
        // FFXIV's native throw marker is a root-attached, non-deforming
        // leaf. Some authored clips encode an intentionally absent marker
        // with the same all-NaN quaternion / zero translation+scale record
        // at every frame. This is opaque authored data, not a broken pose to
        // repair. Unknown controls, descendants, mixed valid/invalid keys or
        // other malformed samples still fail closed.
        opaqueControls = new bool[TrackCount];
        for (int track=0;track<TrackCount;track++)
        {
            int bone=TrackBoneIndices[track];
            bool invalid=false;
            for(int i=track;i<frames.Length;i+=TrackCount) invalid |= !frames[i].Valid;
            if(!invalid) continue;
            int parent=ParentIndices[bone];
            bool nativeMarker=string.Equals(BoneNames[bone],"n_throw",StringComparison.OrdinalIgnoreCase)
                && parent>=0 && string.Equals(BoneNames[parent],"n_root",StringComparison.OrdinalIgnoreCase)
                && ParentIndices[parent]<0 && !ParentIndices.Contains((short)bone);
            var sentinel=frames[track];
            bool constantPlaceholder=nativeMarker && sentinel.Translation==Vector3.Zero && sentinel.Scale==Vector3.Zero
                && float.IsNaN(sentinel.Rotation.X) && float.IsNaN(sentinel.Rotation.Y)
                && float.IsNaN(sentinel.Rotation.Z) && float.IsNaN(sentinel.Rotation.W);
            for(int i=track;i<frames.Length && constantPlaceholder;i+=TrackCount)
                constantPlaceholder=PoseBits(sentinel,frames[i]);
            if(!constantPlaceholder)
                throw new InvalidDataException($"This animation has unreadable pose data on bone '{BoneNames[bone]}'.");
            opaqueControls[track]=true;
        }
        if (opaqueControls.All(x=>x))
            throw new InvalidDataException("This animation has no readable movement.");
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
    public bool HasChanges => TimingChanged
        || !MemoryMarshal.AsBytes(transforms.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(originalTransforms.AsSpan()))
        || !MemoryMarshal.AsBytes(floats.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(originalFloats.AsSpan()));
    public bool HasOpaqueControls => opaqueControls.Any(x=>x);
    public bool IsTrackEditable(int track) => track>=0 && track<TrackCount && !opaqueControls[track];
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
        if (frame < 0 || frame >= FrameCount || !IsTrackEditable(track) || !pose.Valid)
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
            if(IsTrackEditable(track)) result[TrackBoneIndices[track]]=GetPose(frame,track);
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
        if(track<0||track>=TrackCount) throw new ArgumentOutOfRangeException(nameof(track));
        // The native constant placeholder is preserved in the raw timeline.
        // Only viewer sampling uses the valid native reference instead.
        if(!IsTrackEditable(track)) return ReferencePose[TrackBoneIndices[track]];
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
        if(!HasOpaqueControls)
            return AnimationLoopBuilder.Build(transforms.Select(Convert).ToArray(),CopyFloats(),FrameCount,TrackCount,FloatTrackCount,duration,
                new(BoneNames,ParentIndices,ReferencePose.Select(Convert).ToArray(),TrackBoneIndices),allowInteriorWindow:autoFind&&CanFindLoop);
        // Exclude unavailable static marker records completely from seam
        // analysis and interpolation. Reinsert the identical original record
        // on every selected/output frame (including any upsampled frames).
        var editable=Enumerable.Range(0,TrackCount).Where(IsTrackEditable).ToArray();
        var input=new AnimationRetargetMath.Pose[checked(FrameCount*editable.Length)];
        for(int frame=0;frame<FrameCount;frame++)
            for(int track=0;track<editable.Length;track++)
                input[frame*editable.Length+track]=Convert(GetPose(frame,editable[track]));
        var result=AnimationLoopBuilder.Build(input,CopyFloats(),FrameCount,editable.Length,FloatTrackCount,duration,
            new(BoneNames,ParentIndices,ReferencePose.Select(Convert).ToArray(),
                editable.Select(i=>TrackBoneIndices[i]).ToArray()),allowInteriorWindow:autoFind&&CanFindLoop);
        int outputCount=checked(result.FrameCount*TrackCount);
        if(outputCount>6_000_000) throw new InvalidDataException("The animation exceeds the supported repeat sample budget.");
        var expanded=new AnimationRetargetMath.Pose[outputCount];
        for(int frame=0;frame<result.FrameCount;frame++)
        {
            int slot=0;
            for(int track=0;track<TrackCount;track++)
                expanded[frame*TrackCount+track]=IsTrackEditable(track)
                    ? result.Frames[frame*editable.Length+slot++] : Convert(GetPose(0,track));
        }
        return result with {Frames=expanded};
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
    /// <summary>Compare decoded authored tracks exactly, independent of unused
    /// extra skeleton bones. This is evidence for an ambiguous compressed
    /// same-rig edit, not proof that either full rig is the original.</summary>
    public bool DecodedMotionEquals(EditableAnimationTimeline other)
    {
        if (!Bits(DurationSeconds,other.DurationSeconds) || FloatTrackCount != other.FloatTrackCount
            || FrameCount != other.FrameCount || !TrackBoneIndices.SequenceEqual(other.TrackBoneIndices)
            || transforms.Length != other.transforms.Length || floats.Length != other.floats.Length)
            return false;
        for(int i=0;i<transforms.Length;i++)
            if(!PoseBits(transforms[i],other.transforms[i])) return false;
        for(int i=0;i<floats.Length;i++)
            if(!Bits(floats[i],other.floats[i])) return false;
        return true;
    }

    /// <summary>Called only after exact native binding/parent and unbound
    /// physics-reference consensus. The independently decoded original
    /// motion must agree bit-for-bit. The two candidate physics previews may
    /// differ only on requested generated bones and only within these explicit
    /// sub-visible limits: 0.1 mm, 0.05 degrees, 1e-5 relative scale.</summary>
    public static bool PhysicsPreviewsAgree(EditableAnimationTimeline originalA, EditableAnimationTimeline originalB,
        EditableAnimationTimeline previewA, EditableAnimationTimeline previewB, SecondaryMotionOptions options)
    {
        if (!originalA.DecodedMotionEquals(originalB) || options==SecondaryMotionOptions.None
            || previewA.FrameCount!=originalA.FrameCount || previewB.FrameCount!=originalB.FrameCount
            || !Bits(originalA.DurationSeconds,previewA.DurationSeconds) || !Bits(originalB.DurationSeconds,previewB.DurationSeconds)
            || previewA.FloatTrackCount!=originalA.FloatTrackCount || previewB.FloatTrackCount!=originalB.FloatTrackCount
            || previewA.floats.Length!=originalA.floats.Length || previewB.floats.Length!=originalB.floats.Length
            || !previewA.TrackBoneIndices.SequenceEqual(previewB.TrackBoneIndices)
            || !previewA.TrackBoneIndices.Take(originalA.TrackCount).SequenceEqual(originalA.TrackBoneIndices))
            return false;
        for(int i=0;i<originalA.floats.Length;i++)
            if(!Bits(previewA.floats[i],originalA.floats[i]) || !Bits(previewB.floats[i],originalB.floats[i])) return false;
        for(int track=0;track<previewA.TrackCount;track++)
        {
            int bone=previewA.TrackBoneIndices[track];
            if (!string.Equals(previewA.BoneNames[bone],previewB.BoneNames[bone],StringComparison.OrdinalIgnoreCase)
                || previewA.ParentIndices[bone]!=previewB.ParentIndices[bone]) return false;
            bool physics=SecondaryMotionBaker.IsRequestedPhysicsBone(previewA.BoneNames[bone],options);
            for(int frame=0;frame<previewA.FrameCount;frame++)
            {
                var a=previewA.GetPose(frame,track); var b=previewB.GetPose(frame,track);
                if (!physics)
                {
                    // A newly appended unrelated control or changed existing
                    // control invalidates this entire candidate comparison.
                    if (track>=originalA.TrackCount || !PoseBits(a,originalA.GetPose(frame,track))
                        || !PoseBits(b,originalB.GetPose(frame,track))) return false;
                }
                else
                {
                    // Native baker changes only rotations on existing
                    // controls. Authored translations/scales remain exact.
                    if (track<originalA.TrackCount
                        && (!PositionScaleBits(a,originalA.GetPose(frame,track))
                            || !PositionScaleBits(b,originalB.GetPose(frame,track)))) return false;
                    if (!WithinPhysicsTolerance(a,b)) return false;
                }
            }
        }
        return true;
    }

    private static bool Bits(float a,float b)
        => BitConverter.SingleToInt32Bits(a)==BitConverter.SingleToInt32Bits(b);
    private static bool PositionScaleBits(AnimationPose a,AnimationPose b)
        => Bits(a.Translation.X,b.Translation.X) && Bits(a.Translation.Y,b.Translation.Y)
            && Bits(a.Translation.Z,b.Translation.Z) && Bits(a.Scale.X,b.Scale.X)
            && Bits(a.Scale.Y,b.Scale.Y) && Bits(a.Scale.Z,b.Scale.Z);
    private static bool PoseBits(AnimationPose a,AnimationPose b)
        => PositionScaleBits(a,b) && Bits(a.Rotation.X,b.Rotation.X)
            && Bits(a.Rotation.Y,b.Rotation.Y) && Bits(a.Rotation.Z,b.Rotation.Z)
            && Bits(a.Rotation.W,b.Rotation.W);
    private static bool WithinPhysicsTolerance(AnimationPose a,AnimationPose b)
    {
        if (!a.Valid || !b.Valid) return false;
        const double translationTolerance=0.0001; // game coordinates are metres
        const double scaleTolerance=0.00001;
        static double Square(double x)=>x*x;
        var t=a.Translation-b.Translation; var s=a.Scale-b.Scale;
        if (Square(t.X)+Square(t.Y)+Square(t.Z)>Square(translationTolerance)
            || Math.Abs(s.X)>scaleTolerance || Math.Abs(s.Y)>scaleTolerance || Math.Abs(s.Z)>scaleTolerance) return false;
        var q=a.Rotation; var r=b.Rotation;
        double dot=(double)q.X*r.X+(double)q.Y*r.Y+(double)q.Z*r.Z+(double)q.W*r.W;
        double norm=Math.Sqrt((Square(q.X)+Square(q.Y)+Square(q.Z)+Square(q.W))*
            (Square(r.X)+Square(r.Y)+Square(r.Z)+Square(r.W)));
        double angle=2*Math.Acos(Math.Clamp(Math.Abs(dot)/norm,0,1));
        return angle<=0.05*Math.PI/180;
    }

    public AnimationPose[] CopyTransforms() => (AnimationPose[])transforms.Clone();
    public float[] CopyFloats() => (float[])floats.Clone();
}
