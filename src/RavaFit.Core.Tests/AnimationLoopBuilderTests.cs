using System.Numerics;
using RavaFit.Core.Animation;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationLoopBuilderTests
{
    private static Pose P(float t = 0, float angle = 0) =>
        new(new Vector3(t, 0, 0), Quaternion.CreateFromAxisAngle(Vector3.UnitZ, angle), Vector3.One);

    [Fact]
    public void OneShotRequiresGenuineLoopDestination()
    {
        const string source = "chara/human/c0201/animation/a0001/bt_common/emote/wave.pap";
        const string oneShot = "chara/human/c1801/animation/a0001/bt_common/emote/wave.pap";
        const string repeat = "chara/human/c1801/animation/a0001/bt_common/emote/dance03_loop.pap";
        Assert.Null(AnimationPathPlan.TryBuildFamily([source], "0201", "1801", [oneShot], false, out _, requireLoopDestination: true));
        Assert.Null(AnimationPathPlan.TryBuildFamily([source], "0201", "1801", null, false, out _, requireLoopDestination: true));
        Assert.Equal(repeat, Assert.Single(AnimationPathPlan.BuildFamily([source], "0201", "1801", [oneShot, repeat], requireLoopDestination: true)).Value);
    }

    [Fact]
    public void FullClipBridgePreservesOriginalUntilTransitionAndMatchesVelocity()
    {
        var input = Enumerable.Range(0, 121).Select(i => P(.001f * i, .003f * i)).ToArray();
        var floats = Enumerable.Range(0, 121).Select(i => i / 120f).ToArray();
        var result = AnimationLoopBuilder.Build(input, floats, 121, 1, 1, 2f, allowInteriorWindow: false);
        Assert.Equal(121, result.FrameCount);
        Assert.True(result.BridgeFrames >= 4);
        Assert.Equal(input.Take(121 - result.BridgeFrames), result.Frames.Take(121 - result.BridgeFrames));
        Assert.Equal(result.Frames[0], result.Frames[^1]);
        Assert.True(Vector3.Distance(result.Frames[1].Translation - result.Frames[0].Translation,
            result.Frames[^1].Translation - result.Frames[^2].Translation) < 1e-6f);
        var incoming = Quaternion.Inverse(result.Frames[^2].Rotation) * result.Frames[^1].Rotation;
        var outgoing = Quaternion.Inverse(result.Frames[0].Rotation) * result.Frames[1].Rotation;
        Assert.True(MathF.Abs(Quaternion.Dot(incoming, outgoing)) > .999999f);
        Assert.Equal(result.Floats[0], result.Floats[^1]);
        Assert.True(MathF.Abs((result.Floats[1] - result.Floats[0]) - (result.Floats[^1] - result.Floats[^2])) < 1e-6f);
    }

    [Fact]
    public void TemporalAnalysisFindsInteriorCycleInsteadOfOppositeVelocityPose()
    {
        var samples = Enumerable.Range(0, 121).Select(i =>
        {
            float x = i < 20 ? 1.4f - i * .07f : i <= 100
                ? MathF.Sin((i - 20) * MathF.PI / 10f) * .15f
                : (i - 100) * .08f;
            return P(x, x);
        }).ToArray();
        var result = AnimationLoopBuilder.Build(samples, [], 121, 1, 0, 2f);
        Assert.True(result.Start > 0 || result.End < 120);
        Assert.True(result.SeamCost < result.WholeClipCost);
        Assert.True(result.End - result.Start >= 24);
        // A good interior cycle should have consistent velocity, not simply
        // happen to be at the same pose travelling in opposite directions.
        float ds = samples[Math.Min(120, result.Start + 1)].Translation.X - samples[Math.Max(0, result.Start - 1)].Translation.X;
        float de = samples[Math.Min(120, result.End + 1)].Translation.X - samples[Math.Max(0, result.End - 1)].Translation.X;
        Assert.True(MathF.Abs(ds - de) < .08f);
        Assert.Equal(result.Frames[0], result.Frames[^1]);
    }

    [Fact]
    public void NativeRootDriftIsClosedWithoutMovingChildTracks()
    {
        var rig = new AnimationLoopBuilder.Rig(["n_root", "j_kosi", "j_asi_d_l"], [-1, 0, 1],
            [P(), P(), P()], [0, 1, 2]);
        var samples = Enumerable.Range(0, 61).SelectMany(i => new[]
        {
            new Pose(new Vector3(i * .01f, MathF.Sin(i * MathF.PI / 30f) * .03f, 0), Quaternion.Identity, Vector3.One),
            P(0, .02f * MathF.Sin(i * .2f)), P(0, .08f * MathF.Sin(i * .2f))
        }).ToArray();
        var result = AnimationLoopBuilder.Build(samples, [], 61, 3, 0, 1f, rig, allowInteriorWindow: false);
        Assert.True(result.InPlaceRoot);
        Assert.Equal(0f, result.Frames[60 * 3].Translation.X, 6);
        Assert.Equal(samples[3 + 1], result.Frames[3 + 1]);
        Assert.Equal(samples[3 + 2], result.Frames[3 + 2]);
        Assert.Equal(samples[3].Translation.Y, result.Frames[3].Translation.Y);
    }

    [Fact]
    public void VeryShortClipKeepsDurationAndStaticClipIsExact()
    {
        var samples = new[] { P(), P(.2f, .4f), P(.3f, .8f) };
        var result = AnimationLoopBuilder.Build(samples, [.1f, .8f, .3f], 3, 1, 1, .06f);
        Assert.True(result.FrameCount >= 8);
        Assert.Equal(result.FrameCount, result.Floats.Length);
        Assert.Equal(result.Frames[0], result.Frames[^1]);
        var stationary = new[] { P(), P(), P() };
        var original = AnimationLoopBuilder.Build(stationary, [], 3, 1, 0, .06f);
        Assert.Same(stationary, original.Frames);
        Assert.Equal(0, original.BridgeFrames);
    }

    [Fact]
    public void AlreadyPeriodicClipIsNotChanged()
    {
        var samples = Enumerable.Range(0, 121).Select(i => P(.01f * MathF.Sin(i * MathF.PI / 60f))).ToArray();
        samples[^1] = samples[0];
        samples[^2] = samples[0] with { Translation = 2 * samples[0].Translation - samples[1].Translation };
        var result = AnimationLoopBuilder.Build(samples, [], 121, 1, 0, 2, allowInteriorWindow: false);
        Assert.Equal(0, result.BridgeFrames);
        Assert.Equal(samples, result.Frames);
    }
}
