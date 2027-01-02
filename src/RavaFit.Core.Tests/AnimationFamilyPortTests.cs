using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationFamilyPortTests
{
    private static string Pap(string race, string name, string root = "bt_common")
        => $"chara/human/c{race}/animation/a0001/{root}/emote/{name}.pap";

    [Fact]
    public void StartupAndLoopAreMappedTogetherAndExtraPhasesRemainUntouched()
    {
        var source = new[] { Pap("0201", "dance16_start"), Pap("0201", "dance16_loop") };
        var target = new[] { Pap("1801", "dance03_start"), Pap("1801", "dance03_loop"), Pap("1801", "dance03_end") };
        var result = AnimationPathPlan.BuildFamily(source, "0201", "1801", target);
        Assert.Equal(2, result.Count);
        Assert.Equal(target[0], result[source[0]]);
        Assert.Equal(target[1], result[source[1]]);
        Assert.DoesNotContain(target[2], result.Values);
        Assert.Null(AnimationPathPlan.TryBuildFamily(source, "0201", "1801", [target[1]], false, out _));
    }

    [Fact]
    public void IgnoreStartupOnlyPortsTheLoopAndAllowsLoopOnlyDestinations()
    {
        var source = new[] { Pap("0201", "dance16_start"), Pap("0201", "dance16_loop"), Pap("0201", "dance16_end") };
        var target = new[] { Pap("1801", "dance03_loop") };
        var result = AnimationPathPlan.BuildFamily(source, "0201", "1801", target, ignoreStartup: true);
        Assert.Equal(target[0], result[source[1]]);
        Assert.Single(result);
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.SelectSourcePhases([source[0]], true));
    }

    [Fact]
    public void LoopOnlySourceCanReplaceALoopingEmoteWithItsOwnStartup()
    {
        var source = Pap("0201", "dance16_loop");
        var start = Pap("1801", "dance03_start");
        var loop = Pap("1801", "dance03_loop");
        var result = AnimationPathPlan.BuildFamily([source], "0201", "1801", [start, loop]);
        Assert.Equal(loop, Assert.Single(result).Value);
        Assert.Null(AnimationPathPlan.TryBuildFamily([source], "0201", "1801", [start], false, out _));
    }

    [Fact]
    public void SingleMotionCanReplaceLoopButNeverStartupAndAmbiguousFamiliesAreRejected()
    {
        var source = Pap("0201", "custom");
        var start = Pap("1801", "dance03_start");
        var loop = Pap("1801", "dance03_loop");
        Assert.Equal(loop, Assert.Single(AnimationPathPlan.BuildFamily([source], "0201", "1801", [start, loop])).Value);
        Assert.Null(AnimationPathPlan.TryBuildFamily([source], "0201", "1801",
            [loop, Pap("1801", "dance04_loop")], false, out _));
        Assert.Null(AnimationPathPlan.TryBuildFamily([source], "0201", "1801", [start], false, out _));
    }

    [Fact]
    public void RolesAndRootDirectoriesDoNotAccidentallyConflateFamilies()
    {
        var source = new[] { Pap("0201", "dance16_start"), Pap("0201", "dance16_loop"), Pap("0201", "u_dance16_loop") };
        var targets = new[] { Pap("1801", "dance03_start"), Pap("1801", "dance03_loop"), Pap("1801", "u_dance03_loop"),
            Pap("1801", "j_dance03_loop"), Pap("1801", "dance03_loop", "bt_swd_sld") };
        var result = AnimationPathPlan.BuildFamily(source, "0201", "1801", targets);
        Assert.Equal(targets[2], result[source[2]]);
        Assert.Equal(targets[1], result[source[1]]);
        Assert.Equal(3, result.Count);
    }

    [Fact]
    public void FamilyIdentitySeparatesNamedSingleEmoteFromPhasedSibling()
    {
        Assert.Equal(AnimationPathPlan.FamilyKey(Pap("0201", "dance16_start")), AnimationPathPlan.FamilyKey(Pap("1801", "dance16_loop")));
        Assert.NotEqual(AnimationPathPlan.FamilyKey(Pap("0201", "dance16")), AnimationPathPlan.FamilyKey(Pap("1801", "dance16_loop")));
        Assert.NotEqual(AnimationPathPlan.FamilyKey(Pap("0201", "u_dance16_loop")), AnimationPathPlan.FamilyKey(Pap("1801", "dance16_loop")));
    }
}
