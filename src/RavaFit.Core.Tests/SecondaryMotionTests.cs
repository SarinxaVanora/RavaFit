using System.Numerics;
using RavaFit.Core.Animation;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class SecondaryMotionTests
{
    private const int Frames = 121;
    private const float Duration = 2f;
    private static Pose P(float x = 0, float y = 0, float z = 0)
        => new(new(x, y, z), Quaternion.Identity, Vector3.One);

    // Native naming and a complete synthetic hierarchy. No protected game animation bytes.
    private static readonly string[] Names =
    [
        "n_root", "j_kosi", "j_asi_a_l", "j_asi_c_l", "j_asi_a_r", "j_asi_c_r",
        "j_sk_f_a", "j_sk_f_b", "n_sippo_a", "n_sippo_b", "n_sippo_c", "j_sebo_a",
        "j_tailored_custom", "n_tail",
    ];
    private static readonly short[] Parents = [-1, 0, 1, 2, 1, 4, 1, 6, 1, 8, 9, 1, 1, 1];
    private static readonly Pose[] Rest =
    [
        P(), P(0, 1, 0), P(-.12f, 0, 0), P(0, -.42f, 0), P(.12f, 0, 0), P(0, -.42f, 0),
        P(0, -.06f, .13f), P(0, -.28f, 0), P(0, -.02f, -.16f), P(0, -.02f, -.21f),
        P(0, -.02f, -.18f), P(0, .22f, 0), P(0, .03f, -.03f), P(0, .02f, -.03f),
    ];

    private static Pose[] Clip(short[] tracks, bool moving = true, bool rootLinearOnly = false)
    {
        var data = new Pose[Frames * tracks.Length];
        for (int i = 0; i < Frames; i++)
        {
            var phase = 2 * MathF.PI * i / (Frames - 1);
            for (int j = 0; j < tracks.Length; j++)
            {
                int bone = tracks[j];
                var p = bone < 0 ? P(8, 9, 10) : Rest[bone];
                if (moving)
                {
                    if (bone == 0 && rootLinearOnly)
                        p = p with { Translation = new Vector3(i * .01f, 0, 0) };
                    if (!rootLinearOnly)
                    {
                        if (bone == 1)
                            p = p with { Translation = p.Translation + new Vector3(.08f * MathF.Sin(phase), 0, 0),
                                Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitY, .35f * MathF.Sin(phase)) };
                        if (bone == 2 || bone == 4)
                            p = p with { Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitX, (bone == 2 ? .7f : -.7f) * MathF.Sin(phase)) };
                        if (bone == 11)
                            p = p with { Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, .15f * MathF.Sin(phase)),
                                Scale = new Vector3(.9f, 1.1f, 1f) };
                        if (bone == 8)
                            p = p with { Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitX, .15f * MathF.Sin(phase)),
                                Scale = new Vector3(.98f, 1.02f, 1f) };
                    }
                }
                data[i * tracks.Length + j] = p;
            }
        }
        return data;
    }

    [Fact]
    public void RealPoseDrivingBakesMissingNativeSkirtAndTailTracksWithoutChangingUnrelatedKeys()
    {
        short[] tracks = [0, 1, 2, 4, 8, 11, -1];
        var frames = Clip(tracks);
        var output = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        Assert.NotEmpty(output.ChangedSkirtTracks);
        Assert.NotEmpty(output.ChangedTailTracks);
        Assert.True(output.AddedTracks(tracks.Length) > 0);
        Assert.Equal(tracks, output.Tracks.Take(tracks.Length));
        Assert.DoesNotContain((short)12, output.Tracks);
        Assert.DoesNotContain((short)13, output.Tracks);
        Assert.DoesNotContain(output.ChangedSkirtTracks, index => !Names[output.Tracks[index]].StartsWith("j_sk_"));
        Assert.DoesNotContain(output.ChangedTailTracks, index => !Names[output.Tracks[index]].StartsWith("n_sippo_"));

        for (int frame = 0; frame < Frames; frame++)
        {
            // All channels except the explicitly requested native secondary rotation tracks remain
            // bit-identical to the baseline, including unbound keys, translation and authored scale.
            for (int j = 0; j < tracks.Length; j++)
            {
                var a = frames[frame * tracks.Length + j];
                var b = output.Frames[frame * output.Tracks.Length + j];
                Assert.Equal(a.Translation, b.Translation);
                Assert.Equal(a.Scale, b.Scale);
                if (tracks[j] != 8) Assert.Equal(a.Rotation, b.Rotation);
            }

            foreach (int j in output.ChangedSkirtTracks.Concat(output.ChangedTailTracks))
            {
                var bone = output.Tracks[j];
                var actual = output.Frames[frame * output.Tracks.Length + j];
                var prior = j < tracks.Length ? frames[frame * tracks.Length + j] : Rest[bone];
                Assert.Equal(prior.Translation, actual.Translation);
                Assert.Equal(prior.Scale, actual.Scale);
                var angle = 2f * MathF.Acos(Math.Clamp(MathF.Abs(Quaternion.Dot(Quaternion.Normalize(prior.Rotation), actual.Rotation)), 0f, 1f));
                Assert.InRange(angle, 0f, 24.1f * MathF.PI / 180f);
                if (frame == 0 || frame == Frames - 1) Assert.Equal(prior.Rotation, actual.Rotation);
            }
        }

        var repeated = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        Assert.Equal(output.Tracks, repeated.Tracks);
        Assert.Equal(output.Frames, repeated.Frames);
        Assert.Equal(output.ChangedSkirtTracks, repeated.ChangedSkirtTracks);
        Assert.Equal(output.ChangedTailTracks, repeated.ChangedTailTracks);
    }

    [Fact]
    public void UnrelatedNonFiniteBranchDoesNotBlockPhysicsOrRewriteOriginalSamples()
    {
        short[] tracks = [0, 1, 2, 4, 8, 11, -1];
        var original = Clip(tracks);
        var frames = original.ToArray();
        int at = 28 * tracks.Length + 5; // Upper-body branch, neither candidate nor ancestor.
        frames[at] = frames[at] with { Translation = new(float.NaN, 2, 3) };
        frames[at + 1] = frames[at + 1] with { Rotation = new(float.NaN, 0, 0, 1) }; // unbound
        var rest = Rest.ToArray();
        rest[11] = rest[11] with { Scale = new(float.NaN, 1, 1) };
        var normal = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, original, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail, loop: true);
        var output = SecondaryMotionBaker.Bake(Names, Parents, rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail, loop: true);
        Assert.Equal(normal.Tracks, output.Tracks);
        Assert.Equal(normal.ChangedTailTracks, output.ChangedTailTracks);
        Assert.Equal(normal.ChangedSkirtTracks, output.ChangedSkirtTracks);
        for (int frame = 0; frame < Frames; frame++)
            for (int j = 0; j < output.Tracks.Length; j++)
            {
                var expected = j is 5 or 6 ? frames[frame * tracks.Length + j] : normal.Frames[frame * output.Tracks.Length + j];
                var actual = output.Frames[frame * output.Tracks.Length + j];
                Assert.Equal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(new[] { expected }.AsSpan()).ToArray(),
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(new[] { actual }.AsSpan()).ToArray());
            }
    }

    [Fact]
    public void NonFiniteRequiredDriverFailsWithBoneAndFrameInsteadOfInventedPose()
    {
        short[] tracks = [0, 1, 2, 4, 8, 11];
        var frames = Clip(tracks);
        const int frame = 21;
        int at = frame * tracks.Length + 1;
        frames[at] = frames[at] with { Translation = new(float.NaN, 1, 0) };
        var failure = Assert.Throws<InvalidDataException>(() => SecondaryMotionBaker.Bake(Names, Parents, Rest,
            tracks, frames, Frames, Duration, SecondaryMotionOptions.Skirt));
        Assert.Contains("j_kosi", failure.Message);
        Assert.Contains("frame 22", failure.Message);
    }

    [Fact]
    public void SameRigPhysicsConsensusIgnoresOnlyNonDrivingReferenceDifferences()
    {
        short[] tracks = [0, 1, 2, 4, 8, 11];
        var changed = Rest.ToArray();
        changed[11] = P(.13f, .22f, 0); // raw preserved unrelated track
        Assert.True(SecondaryRigConsensus.Matches(Names, Parents, Rest, Names, Parents, changed, tracks,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail));
        changed[1] = P(.001f, 1, 0); // chain driver bind
        Assert.False(SecondaryRigConsensus.Matches(Names, Parents, Rest, Names, Parents, changed, tracks,
            SecondaryMotionOptions.Tail));

        // A bound driver pose may differ only for independently decoded,
        // independently baked comparison, but an unbound driver never may.
        Assert.True(SecondaryRigConsensus.Matches(Names, Parents, Rest, Names, Parents, changed, tracks,
            SecondaryMotionOptions.Tail, allowBoundReferenceDifferences:true));
        changed[9] = P(.01f, .02f, 0); // unbound tail segment
        Assert.False(SecondaryRigConsensus.Matches(Names, Parents, Rest, Names, Parents, changed, tracks,
            SecondaryMotionOptions.Tail, allowBoundReferenceDifferences:true));

        var names = Names.ToArray();
        names[11] = "not_the_same_native_bone";
        Assert.False(SecondaryRigConsensus.Matches(Names, Parents, Rest, names, Parents, Rest, tracks,
            SecondaryMotionOptions.Tail));
        var parents = Parents.ToArray();
        parents[11] = 0;
        Assert.False(SecondaryRigConsensus.Matches(Names, Parents, Rest, Names, parents, Rest, tracks,
            SecondaryMotionOptions.Tail));
        names = Names.ToArray();
        names[9] = "not_a_tail_segment";
        Assert.False(SecondaryRigConsensus.Matches(Names, Parents, Rest, names, Parents, Rest, tracks,
            SecondaryMotionOptions.Tail));
    }

    [Fact]
    public void IndependentActualPhysicsBakesCanCertifyBoundReferenceVariation()
    {
        short[] tracks=[1,2,4,6,7,8,9,10,11];
        var frames=Clip(tracks);
        var alternative=Rest.ToArray();
        alternative[1]=alternative[1] with {Translation=alternative[1].Translation+new Vector3(.0000001f,0,0)};
        static AnimationPose Convert(Pose p)=>new(p.Translation,p.Rotation,p.Scale);
        var a=new EditableAnimationTimeline(Duration,Names,Parents,Rest.Select(Convert).ToArray(),tracks,
            frames.Select(Convert).ToArray(),[],0);
        var b=new EditableAnimationTimeline(Duration,Names,Parents,alternative.Select(Convert).ToArray(),tracks,
            frames.Select(Convert).ToArray(),[],0);
        var options=SecondaryMotionOptions.Skirt|SecondaryMotionOptions.Tail;
        Assert.True(SecondaryRigConsensus.Matches(Names,Parents,Rest,Names,Parents,alternative,tracks,options,
            allowBoundReferenceDifferences:true));
        Assert.True(a.DecodedMotionEquals(b));
        Assert.True(EditableAnimationTimeline.PhysicsPreviewsAgree(a,b,a.PreviewPhysics(options,true),
            b.PreviewPhysics(options,true),options));
    }

    [Fact]
    public void ClosedDanceLoopKeepsSecondaryMotionContinuousRatherThanResettingEveryRepeat()
    {
        short[] tracks = [0, 1, 2, 4, 8, 11];
        var frames = Clip(tracks);
        var output = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail, loop: true);
        Assert.NotEmpty(output.ChangedSkirtTracks);
        Assert.NotEmpty(output.ChangedTailTracks);
        bool motionAtBoundary = false;
        int width = output.Tracks.Length;
        foreach (int slot in output.ChangedSkirtTracks.Concat(output.ChangedTailTracks))
        {
            var first = output.Frames[slot].Rotation;
            var last = output.Frames[(Frames - 1) * width + slot].Rotation;
            Assert.True(MathF.Abs(Quaternion.Dot(first, last)) > 0.99999f);
            var baseline = slot < tracks.Length ? frames[slot] : Rest[output.Tracks[slot]];
            motionAtBoundary |= MathF.Abs(Quaternion.Dot(Quaternion.Normalize(baseline.Rotation), first)) < .999999f;
            var prev = output.Frames[(Frames - 2) * width + slot].Rotation;
            var next = output.Frames[width + slot].Rotation;
            var beforeStep = 2 * MathF.Acos(Math.Clamp(MathF.Abs(Quaternion.Dot(prev, last)), 0f, 1f));
            var afterStep = 2 * MathF.Acos(Math.Clamp(MathF.Abs(Quaternion.Dot(first, next)), 0f, 1f));
            Assert.True(MathF.Abs(beforeStep - afterStep) < .04f, $"Loop step lengths {beforeStep} vs {afterStep}");
        }
        Assert.True(motionAtBoundary);
        // Every non-secondary original channel is preserved, and all local translations/scales survive.
        var changed = output.ChangedSkirtTracks.Concat(output.ChangedTailTracks).ToHashSet();
        for (int frame = 0; frame < Frames; frame++)
            for (int slot = 0; slot < tracks.Length; slot++)
            {
                var original = frames[frame * tracks.Length + slot];
                var actual = output.Frames[frame * width + slot];
                Assert.Equal(original.Translation, actual.Translation);
                Assert.Equal(original.Scale, actual.Scale);
                if (!changed.Contains(slot)) Assert.Equal(original.Rotation, actual.Rotation);
            }
    }

    [Fact]
    public void LoopFlagDoesNotOverwriteOpenAuthoredTransitionEndpoints()
    {
        short[] tracks = [0, 1, 2, 4, 8];
        var frames = Clip(tracks);
        frames[(Frames - 1) * tracks.Length + 1] = P(.12f, 1, 0);
        var ordinary = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Tail);
        var flagged = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration,
            SecondaryMotionOptions.Tail, loop: true);
        Assert.Equal(ordinary.Tracks, flagged.Tracks);
        Assert.Equal(ordinary.Frames, flagged.Frames);
    }

    [Theory]
    [InlineData(SecondaryMotionOptions.Skirt)]
    [InlineData(SecondaryMotionOptions.Tail)]
    public void IndependentOptionsDoNotModifyOtherChains(SecondaryMotionOptions option)
    {
        short[] tracks = [0, 1, 2, 4, 6, 8, 11];
        var frames = Clip(tracks);
        var output = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, frames, Frames, Duration, option);
        if (option == SecondaryMotionOptions.Skirt)
        {
            Assert.NotEmpty(output.ChangedSkirtTracks);
            Assert.Empty(output.ChangedTailTracks);
            Assert.DoesNotContain((short)9, output.Tracks);
        }
        else
        {
            Assert.NotEmpty(output.ChangedTailTracks);
            Assert.Empty(output.ChangedSkirtTracks);
            Assert.DoesNotContain((short)7, output.Tracks);
        }
        var untouched = option == SecondaryMotionOptions.Skirt ? 5 : 4;
        for (int f = 0; f < Frames; f++)
            Assert.Equal(frames[f * tracks.Length + untouched], output.Frames[f * output.Tracks.Length + untouched]);
    }

    [Fact]
    public void StaticOrUnobservedLowerBodyAndLinearRootMotionDoNotInventWobble()
    {
        short[] full = [0, 1, 2, 4, 11];
        var still = Clip(full, moving: false);
        var output = SecondaryMotionBaker.Bake(Names, Parents, Rest, full, still, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        Assert.Same(still, output.Frames);
        Assert.Empty(output.ChangedSkirtTracks);
        Assert.Empty(output.ChangedTailTracks);

        var upper = new short[] { 11 };
        var upperKeys = Clip(upper);
        output = SecondaryMotionBaker.Bake(Names, Parents, Rest, upper, upperKeys, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        Assert.Same(upperKeys, output.Frames);

        var linear = Clip(full, rootLinearOnly: true);
        output = SecondaryMotionBaker.Bake(Names, Parents, Rest, full, linear, Frames, Duration,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        Assert.Empty(output.ChangedSkirtTracks);
        Assert.Empty(output.ChangedTailTracks);
    }

    [Fact]
    public void MissingRequestedNativeChainDoesNotFabricateBones()
    {
        var tracks = new short[] { 0, 1, 2, 4 };
        var samples = Clip(tracks);
        var output = SecondaryMotionBaker.Bake(Names.Take(8).ToArray(), Parents.Take(8).ToArray(),
            Rest.Take(8).ToArray(), tracks, samples, Frames, Duration, SecondaryMotionOptions.Tail);
        Assert.Same(samples, output.Frames);
        Assert.Empty(output.ChangedTailTracks);
    }

    [Fact]
    public void TailOnlyAuthoredMovementCanDriveNativeSippoChain()
    {
        short[] tracks = [8];
        var output = SecondaryMotionBaker.Bake(Names, Parents, Rest, tracks, Clip(tracks), Frames, Duration,
            SecondaryMotionOptions.Tail);
        Assert.NotEmpty(output.ChangedTailTracks);
        Assert.Empty(output.ChangedSkirtTracks);
        Assert.True(SecondaryMotionBaker.GetSupportedChains(Names, Parents, Rest).HasFlag(SecondaryMotionOptions.Tail));
        Assert.False(SecondaryMotionBaker.GetSupportedChains(Names.Take(8).ToArray(), Parents.Take(8).ToArray(),
            Rest.Take(8).ToArray()).HasFlag(SecondaryMotionOptions.Tail));
    }

    [Fact]
    public void LegacyTailNamesRemainSupportedButZeroLengthPlaceholdersDoNot()
    {
        var aliasNames = Names.Select(n => n.Replace("n_sippo_", "j_sippo_")).ToArray();
        Assert.True(SecondaryMotionBaker.GetSupportedChains(aliasNames, Parents, Rest).HasFlag(SecondaryMotionOptions.Tail));
        var zeroLength = Rest.ToArray();
        zeroLength[9] = P();
        zeroLength[10] = P();
        Assert.False(SecondaryMotionBaker.GetSupportedChains(Names, Parents, zeroLength).HasFlag(SecondaryMotionOptions.Tail));
    }

    [Fact]
    public void MissingHierarchyRejectedRatherThanFabricatingPhysics()
    {
        var tracks = new short[] { 0, 1, 2, 4 };
        Assert.Throws<InvalidDataException>(() => SecondaryMotionBaker.Bake(Names, [], Rest, tracks, Clip(tracks),
            Frames, Duration, SecondaryMotionOptions.Skirt));
    }
}
