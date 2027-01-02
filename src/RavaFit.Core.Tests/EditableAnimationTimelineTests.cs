using System.Numerics;
using System.Buffers.Binary;
using System.Text;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;
public sealed class EditableAnimationTimelineTests
{
    static AnimationPose Pose(float x)=>new(new(x,0,0),Quaternion.Identity,Vector3.One);
    static EditableAnimationTimeline Clip(bool timing=true)=>new(4,["root","arm","unanimated"],[-1,0,0],
        [Pose(0),Pose(0),Pose(42)],[1,0],Enumerable.Range(0,5).SelectMany(i=>new[]{Pose(i),Pose(i*10)}).ToArray(),
        [0,10,20,30,40],1,timing);
    [Fact]
    public void PreviewUsesNativeMappingsAndRestForUnanimatedBones()
    {
        var clip=Clip(); var sampled=clip.Sample(1.5f);
        Assert.Equal(15,sampled[0].Translation.X); Assert.Equal(1.5f,sampled[1].Translation.X);
        Assert.Equal(42,sampled[2].Translation.X);
        clip.SetPose(2,0,Pose(9));
        Assert.Equal(9,clip.Sample(2)[1].Translation.X);
        Assert.True(clip.HasChanges);
        Assert.Equal(1,clip.TrackBoneIndices[0]);
    }
    [Fact]
    public void DecodedMotionConsensusIgnoresUnusedRigExtensionsButRejectsChangingSamples()
    {
        var baseline=Clip();
        var extended=new EditableAnimationTimeline(4,["root","arm","unanimated","extra"],[-1,0,0,1],
            [Pose(0),Pose(0),Pose(500),Pose(2)],[1,0],baseline.CopyTransforms(),baseline.CopyFloats(),1);
        Assert.True(baseline.DecodedMotionEquals(extended));
        // One binary float step is enough to reject a candidate decoder.
        extended.SetPose(2,0,Pose(MathF.BitIncrement(2)));
        Assert.False(baseline.DecodedMotionEquals(extended));
        extended.Reset();
        extended.ChangeSpeed(2);
        Assert.False(baseline.DecodedMotionEquals(extended));
        var alteredFloats=baseline.CopyFloats(); alteredFloats[1]=MathF.BitIncrement(alteredFloats[1]);
        var floatMismatch=new EditableAnimationTimeline(4,baseline.BoneNames,baseline.ParentIndices,
            baseline.ReferencePose,baseline.TrackBoneIndices,baseline.CopyTransforms(),alteredFloats,1);
        Assert.False(baseline.DecodedMotionEquals(floatMismatch));
        var trackMismatch=new EditableAnimationTimeline(4,baseline.BoneNames,baseline.ParentIndices,
            baseline.ReferencePose,[0,1],baseline.CopyTransforms(),baseline.CopyFloats(),1);
        Assert.False(baseline.DecodedMotionEquals(trackMismatch));
    }

    [Fact]
    public void PhysicsParityAllowsOnlyTinyDifferencesOnGeneratedPhysics()
    {
        string[] names=["root","j_sk_b_a_l","j_sk_b_b_l"]; short[] parents=[-1,0,1]; short[] tracks=[0,1];
        AnimationPose[] rest=[Pose(0),Pose(1),Pose(2)];
        var original=new EditableAnimationTimeline(1,names,parents,rest,tracks,
            [Pose(0),Pose(1),Pose(0),Pose(1)],[0,0],1);
        EditableAnimationTimeline Preview(float angle) {
            var result=new EditableAnimationTimeline(1,names,parents,rest,[0,1,2],
                [Pose(0),Pose(1),Pose(2),Pose(0),Pose(1),Pose(2)],[0,0],1);
            result.SetPose(1,1,Pose(1) with {Rotation=Quaternion.CreateFromAxisAngle(Vector3.UnitX,angle)});
            result.SetPose(1,2,Pose(2) with {Rotation=Quaternion.CreateFromAxisAngle(Vector3.UnitX,angle)});
            return result;
        }
        var a=Preview(.1f); var b=Preview(.1005f); // 0.029 degrees
        Assert.True(EditableAnimationTimeline.PhysicsPreviewsAgree(original,original.Clone(),a,b,SecondaryMotionOptions.Skirt));
        Assert.False(EditableAnimationTimeline.PhysicsPreviewsAgree(original,original.Clone(),a,Preview(.102f),SecondaryMotionOptions.Skirt));
        b.SetPose(0,2,Pose(2.0002f)); // 0.2 mm newly emitted translation mismatch
        Assert.False(EditableAnimationTimeline.PhysicsPreviewsAgree(original,original,b,a,SecondaryMotionOptions.Skirt));
        b=Preview(.1f); b.SetPose(0,0,Pose(.000001f)); // never tolerate unrelated authored changes
        Assert.False(EditableAnimationTimeline.PhysicsPreviewsAgree(original,original,a,b,SecondaryMotionOptions.Skirt));
        var differentOriginal=original.Clone(); differentOriginal.SetPose(1,0,Pose(.0000001f));
        Assert.False(EditableAnimationTimeline.PhysicsPreviewsAgree(original,differentOriginal,a,a,SecondaryMotionOptions.Skirt));
        b=Preview(.1f); b.SetPose(0,1,Pose(1.0000001f)); // existing secondary translation must remain authored
        Assert.False(EditableAnimationTimeline.PhysicsPreviewsAgree(original,original,a,b,SecondaryMotionOptions.Skirt));
    }

    private static AnimationPose MissingMarker(float nan = float.NaN)
        => new(Vector3.Zero,new Quaternion(nan,nan,nan,nan),Vector3.Zero);
    private static EditableAnimationTimeline MarkerClip(AnimationPose[]? data=null, string markerName="n_throw", bool child=false)
    {
        string[] names=child?["n_root",markerName,"j_arm"]:["n_root",markerName,"j_arm"];
        short[] parents=child?[-1,0,1]:[-1,0,0];
        var marker=MissingMarker(BitConverter.Int32BitsToSingle(unchecked((int)0x7fc00000)));
        var frames=data??Enumerable.Range(0,5).SelectMany(i=>new[]{Pose(i),marker,Pose(.1f*i)}).ToArray();
        return new(1,names,parents,[Pose(0),Pose(8),Pose(1)],[0,1,2],frames,[],0);
    }

    [Fact]
    public void ConstantNativeMarkerIsHiddenFromEditingButItsRawKeysSurvive()
    {
        var clip=MarkerClip();
        Assert.True(clip.HasOpaqueControls);
        Assert.False(clip.HasChanges);
        Assert.False(clip.IsTrackEditable(1)); Assert.True(clip.IsTrackEditable(2));
        Assert.Equal(Pose(8),clip.SampleFrame(2)[1]); Assert.Equal(Pose(8),clip.Sample(.3f)[1]);
        Assert.Equal(Pose(8),clip.SampleTrack(.2f,1));
        Assert.Throws<ArgumentOutOfRangeException>(()=>clip.SetPose(1,1,Pose(9)));
        void CheckMarker(EditableAnimationTimeline c) {
            for(int frame=0;frame<c.FrameCount;frame++)
            {
                var raw=c.CopyTransforms()[frame*c.TrackCount+1];
                Assert.Equal(0x7fc00000,BitConverter.SingleToInt32Bits(raw.Rotation.X));
                Assert.Equal(0x7fc00000,BitConverter.SingleToInt32Bits(raw.Rotation.W));
                Assert.Equal(Vector3.Zero,raw.Translation); Assert.Equal(Vector3.Zero,raw.Scale);
            }
        }
        CheckMarker(clip);
        var clone=clip.Clone(); Assert.True(clone.DecodedMotionEquals(clip)); Assert.False(clone.HasChanges);
        clip.SetPose(2,2,Pose(99)); Assert.True(clip.HasChanges); CheckMarker(clip);
        clip.Trim(.25f,.75f); Assert.Equal(3,clip.FrameCount); CheckMarker(clip);
        clip.ChangeSpeed(2); CheckMarker(clip);
        clip.MakeLoop(false); // short clip may be upsampled, marker must still be unchanged
        CheckMarker(clip); Assert.Equal(Pose(8),clip.Sample(.1f)[1]);
        clip.Reset(); Assert.False(clip.HasChanges); Assert.Equal(5,clip.FrameCount); CheckMarker(clip);
        clip.MakeLoop(true); CheckMarker(clip);
    }

    [Fact]
    public void MalformedDeformingOrVaryingPoseDataIsStillRejected()
    {
        Assert.Throws<InvalidDataException>(()=>MarkerClip(markerName:"j_asi_a_l"));
        Assert.Throws<InvalidDataException>(()=>MarkerClip(child:true));
        var data=MarkerClip().CopyTransforms();
        data[4]=Pose(8); // mixture of valid and invalid samples
        Assert.Throws<InvalidDataException>(()=>MarkerClip(data));
        data=MarkerClip().CopyTransforms();
        data[4]=MissingMarker(BitConverter.Int32BitsToSingle(unchecked((int)0x7fc00001)));
        Assert.Throws<InvalidDataException>(()=>MarkerClip(data));
        data=MarkerClip().CopyTransforms();
        data[5]=MissingMarker(); // actual edited arm, not the constant marker
        Assert.Throws<InvalidDataException>(()=>MarkerClip(data));
    }

    [Fact]
    public void TrimAndSpeedPreserveExactlySelectedSamples()
    {
        var clip=Clip(); clip.Trim(1,3);
        Assert.Equal(3,clip.FrameCount); Assert.Equal(2,clip.DurationSeconds);
        Assert.Equal(new float[]{10,20,30},clip.CopyFloats());
        Assert.Equal(1,clip.GetPose(0,0).Translation.X);
        clip.ChangeSpeed(2); Assert.Equal(1,clip.DurationSeconds);
        Assert.Equal(2,clip.Sample(.5f)[1].Translation.X);
        clip.Reset(); Assert.Equal(5,clip.FrameCount); Assert.False(clip.HasChanges);
    }
    [Fact]
    public void RemoveRangeKeepsUnaffectedFramesAndFloatCurves()
    {
        var clip=Clip();clip.RemoveRange(1,3);
        Assert.Equal(3,clip.FrameCount);Assert.Equal(2,clip.DurationSeconds);
        Assert.Equal(new float[]{0,30,40},clip.CopyFloats());
        Assert.Equal(3,clip.GetPose(1,0).Translation.X);
        var copy=clip.Clone();copy.SetPose(0,0,Pose(99));Assert.Equal(0,clip.GetPose(0,0).Translation.X);
        copy.Reset();Assert.Equal(5,copy.FrameCount);
    }
    [Fact]
    public void UnsafeTimingIsBlockedButPoseChangesRemainAvailable()
    {
        var clip=Clip(false);
        Assert.Throws<InvalidOperationException>(()=>clip.Trim(1,2));
        Assert.Throws<InvalidOperationException>(()=>clip.RemoveRange(1,2));
        Assert.Throws<InvalidOperationException>(()=>clip.ChangeSpeed(2));
        clip.SetPose(2,1,Pose(99)); Assert.True(clip.HasChanges);
    }
    [Fact]
    public void ManualLoopPreservesDurationAndClosesActualSamples()
    {
        var clip=Clip();var before=clip.DurationSeconds;
        clip.MakeLoop(false);
        Assert.Equal(before,clip.DurationSeconds);
        Assert.Equal(clip.GetPose(0,0).Translation,clip.GetPose(clip.FrameCount-1,0).Translation);
        Assert.Equal(clip.CopyFloats()[0],clip.CopyFloats()[^1]);
    }
    [Fact]
    public void TimingResizeRetainsLookupAndRejectsDelayedCommands()
    {
        const int h=12,r=28,a=44,t=72,c=96,ids=120,name=126;
        var b=new byte[name+5];
        void I32(int p,int x)=>BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(p),x);
        void I16(int p,short x)=>BinaryPrimitives.WriteInt16LittleEndian(b.AsSpan(p),x);
        void Item(int p,string magic,int size){Encoding.ASCII.GetBytes(magic).CopyTo(b,p);I32(p+4,size);}
        Item(0,"TMLB",b.Length); I32(8,5);Item(h,"TMDH",16);I16(h+12,60);
        Item(r,"TMAL",16);I32(r+8,ids-r-8);I32(r+12,1);
        Item(a,"TMAC",28);I16(a+8,2);I32(a+20,ids+2-a-8);I32(a+24,1);
        Item(t,"TMTR",24);I16(t+8,3);I32(t+12,ids+4-t-8);I32(t+16,1);
        Item(c,"C009",24);I16(c+8,4);I32(c+12,60);I32(c+20,name-c-8);
        I16(ids,2);I16(ids+2,3);I16(ids+4,4);Encoding.ASCII.GetBytes("test\0").CopyTo(b,name);
        var resized=PapEditableTiming.Resize(b,"test",3);
        Assert.Equal(90,BinaryPrimitives.ReadInt32LittleEndian(resized.AsSpan(c+12)));
        Assert.Equal((short)90,BinaryPrimitives.ReadInt16LittleEndian(resized.AsSpan(h+12)));
        Assert.Equal(new[]{"test"},PapTimelineBinding.ReadAnimationReferences(resized,1));
        I16(c+10,2);
        Assert.False(PapEditableTiming.CanResize(b,"test"));
    }
}
