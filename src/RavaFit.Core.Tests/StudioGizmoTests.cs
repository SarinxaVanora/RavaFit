using System.Numerics;
using RavaFit.Core.Animation;
using RavaFit.Core.Preview;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class StudioGizmoTests
{
    [Fact]
    public void ProjectUsesDisplayedTextureAspectCameraAndPan()
    {
        var camera=new PreviewCamera(new Vector3(0,1,0),1,MathF.PI/2,0,2,new Vector2(20,-15));
        var view=new StudioViewport(new Vector2(10,30),new Vector2(410,230),camera,200,100,[],true,5);
        var origin=view.Project(camera.Centre);
        Assert.Equal(new Vector2(250,100),origin);
        var delta=view.Project(camera.Centre+Vector3.UnitZ)-origin;
        // Renderer yaw rotates Z onto X. 100*.43*2*2 texture-to-screen.
        Assert.InRange(delta.X,171.999f,172.001f);
        Assert.InRange(delta.Y,-.001f,.001f);
        Assert.InRange(Vector2.Distance(delta,view.ProjectDirection(Vector3.UnitZ)),0,.001f);
    }

    [Fact]
    public void AxisMovementUsesMappedParentBasisUnderRotatedCamera()
    {
        var world=Matrix4x4.CreateScale(2,3,1)*Matrix4x4.CreateRotationZ(MathF.PI/2);
        var view=new StudioViewport(Vector2.Zero,new Vector2(600,500),new PreviewCamera(Vector3.Zero,1,.5f,.2f,1,Vector2.Zero),600,500,[],true);
        var pixels=view.ProjectDirection(Vector3.TransformNormal(Vector3.UnitX,world));
        var start=new AnimationPose(new Vector3(1,2,3),Quaternion.CreateFromAxisAngle(Vector3.UnitZ,.5f),Vector3.One);
        var next=StudioGizmoMath.Move(start,0,pixels*.2f,pixels);
        Assert.InRange(next.Translation.X,1.199999f,1.200001f);
        Assert.Equal(start.Translation.Y,next.Translation.Y);Assert.Equal(start.Translation.Z,next.Translation.Z);
        Assert.Equal(start.Rotation,next.Rotation);Assert.Equal(start.Scale,next.Scale);
        Assert.Equal(start,StudioGizmoMath.Move(start,0,new Vector2(100),Vector2.Zero));
    }

    [Fact]
    public void RotationsUseLocalAxesAndScaleOnlySelectedComponent()
    {
        var prior=new AnimationPose(new Vector3(1,2,3),Quaternion.CreateFromAxisAngle(Vector3.UnitZ,MathF.PI/2),new Vector3(2,3,4));
        var rotated=StudioGizmoMath.Rotate(prior,0,MathF.PI/2);
        // Rotating local X leaves the direction of the bone's local X fixed,
        // unlike pre-composing a world-space X rotation.
        var before=Vector3.Transform(Vector3.UnitX,prior.Rotation);
        var after=Vector3.Transform(Vector3.UnitX,rotated.Rotation);
        Assert.InRange(Vector3.Distance(before,after),0,1e-5f);
        Assert.Equal(prior.Translation,rotated.Translation);Assert.Equal(prior.Scale,rotated.Scale);
        var scaled=StudioGizmoMath.Scale(prior,1,90);
        Assert.Equal(new Vector3(2,6,4),scaled.Scale);
        Assert.Equal(prior.Rotation,scaled.Rotation);Assert.Equal(prior.Translation,scaled.Translation);
    }

    [Fact]
    public void GestureAndMarkerAffectOnlySelectedFrameAndTrackAndSurviveTrimAndUndo()
    {
        var rest=new AnimationPose(Vector3.Zero,new Quaternion(0,0,0,.99999f),Vector3.One);
        var clip=new EditableAnimationTimeline(3,["root","hand"],[-1,0],[rest,rest],[0,1],
            Enumerable.Repeat(rest,8).ToArray(),[],0);
        var undo=clip.Clone();
        var initial=clip.GetPose(2,1);
        clip.SetPose(2,1,StudioGizmoMath.Move(initial,0,new Vector2(20,0),new Vector2(100,0)));
        clip.SetPose(2,1,StudioGizmoMath.Scale(initial,2,90));
        var output=clip.CopyTransforms();
        for(int i=0;i<output.Length;i++)if(i!=5)Assert.Equal(rest,output[i]);
        Assert.Equal(rest.Rotation,output[5].Rotation);
        Assert.Equal(new Vector3(1,1,2),clip.SampleFrame(2)[1].Scale);
        Assert.Equal(new[]{2},clip.EditedFrames(1));Assert.Empty(clip.EditedFrames(0));
        Assert.Empty(undo.EditedFrames());Assert.Equal(initial,undo.GetPose(2,1));
        clip.Trim(1,3);Assert.Equal(new[]{1},clip.EditedFrames(1));
        clip.RemoveRange(0,1);Assert.Equal(new[]{0},clip.EditedFrames(1));
        clip.Reset();Assert.Empty(clip.EditedFrames());Assert.False(clip.HasChanges);
    }
}
