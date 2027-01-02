using System.Buffers.Binary;
using System.Text;
using System.Text.Json.Nodes;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationEditPlanTests
{
    private const string Loop = "chara/human/c0201/animation/a0001/bt_common/emote/dance16_loop.pap";
    private const string Start = "chara/human/c0201/animation/a0001/bt_common/emote/dance16_start.pap";
    private JObjectFixture Fixture() => new();
    private sealed class JObjectFixture
    {
        public JsonObject Default { get; } = new() { ["Files"] = new JsonObject { [Loop] = "default-loop.pap", [Start] = "original-start.pap" } };
        public JsonObject Alternative { get; } = new() { ["FileSwaps"] = new JsonObject { [Loop] = Loop.Replace("c0201", "c0101") } };
        public JsonObject Root { get; }
        public JObjectFixture()
        {
            Root = new() { ["DefaultData"] = Default, ["Groups"] = new JsonArray(new JsonObject { ["Options"] = new JsonArray(Alternative) }) };
        }
    }

    [Fact]
    public void FailedLoopKeepsOwnStartupOriginalButNotIndependentOption()
    {
        var f = Fixture();
        var edits = AnimationEditPlan.Build(f.Root, [Loop, Start], true, true, _ => true);
        var loop = Assert.Single(edits, edit => !edit.Startup && ReferenceEquals(edit.Container, f.Default));
        var blocked = AnimationEditPlan.FailedDependencies(edits, [loop]);
        Assert.Equal(2, blocked.Count);
        Assert.All(blocked, edit => Assert.Same(f.Default, edit.Container));
        Assert.DoesNotContain(edits.Where(edit => ReferenceEquals(edit.Container, f.Alternative)), blocked.Contains);
        var startup = Assert.Single(edits, edit => edit.Startup && ReferenceEquals(edit.Container, f.Alternative));
        blocked = AnimationEditPlan.FailedDependencies(edits, [startup]);
        Assert.Equal(2, blocked.Count);
        Assert.All(blocked, edit => Assert.Same(f.Alternative, edit.Container));
        Assert.Empty(AnimationEditPlan.FailedDependencies(edits, []));
    }

    [Fact]
    public void StartupUsesMatchingLoopInEachOptionAndNeverDeletesOriginalPayload()
    {
        var f = Fixture();
        var edits = AnimationEditPlan.Build(f.Root, [Loop, Start], true, true, _ => true);
        Assert.Equal(4, edits.Count);
        Assert.Equal(2, edits.Count(edit => edit.Startup));
        var own = Assert.Single(edits, edit => edit.Startup && ReferenceEquals(edit.Container, f.Default));
        var alt = Assert.Single(edits, edit => edit.Startup && ReferenceEquals(edit.Container, f.Alternative));
        Assert.Equal("default-loop.pap", own.Source.SourceReference);
        Assert.Equal(Loop.Replace("c0201", "c0101"), alt.Source.SourceReference);
        Assert.Equal(alt.ContainerIndex, alt.SourceContainerIndex);
        AnimationEditPlan.SetGenerated(own, "new-short-intro.pap");
        Assert.Equal("new-short-intro.pap", f.Default["Files"]![Start]!.GetValue<string>());
        Assert.Equal("default-loop.pap", f.Default["Files"]![Loop]!.GetValue<string>());
        // This modifies only the option redirect, not source file names/payloads.
        AnimationEditPlan.SetGenerated(alt, "new-alt-intro.pap");
        Assert.Equal("new-alt-intro.pap", f.Alternative["Files"]![Start]!.GetValue<string>());
        Assert.NotNull(f.Alternative["FileSwaps"]![Loop]);
    }

    [Fact]
    public void LoopOnlyModCanBypassOriginalGameStartButCannotInventAbsentStart()
    {
        var f = Fixture();
        f.Default["Files"]!.AsObject().Remove(Start);
        Assert.Equal(2, AnimationEditPlan.Build(f.Root, [Loop], true, false, path => path == Start).Count);
        Assert.Throws<InvalidDataException>(() => AnimationEditPlan.Build(f.Root, [Loop], true, false, _ => false));
    }

    [Fact]
    public void StartupOnlyMappingCanHoldActualGameLoopFirstPose()
    {
        var root = new JsonObject { ["DefaultData"] = new JsonObject { ["Files"] = new JsonObject { [Start] = "my-start.pap" } } };
        var edit = Assert.Single(AnimationEditPlan.Build(root, [Start], true, false, path => path == Start || path == Loop));
        Assert.Equal(Loop, edit.Source.SourceReference);
        Assert.True(edit.Source.GameFile);
        Assert.Null(edit.SourceContainerIndex);
    }

    [Fact]
    public void PhysicsOnlyDoesNotAddStartupAndLeavesUnrelatedOptions()
    {
        var f = Fixture();
        string unrelated = Loop.Replace("dance16", "dance17");
        f.Default["Files"]![unrelated] = "unrelated.pap";
        var edits = AnimationEditPlan.Build(f.Root, [Loop], false, true, _ => true);
        Assert.All(edits, edit => Assert.False(edit.Startup));
        Assert.Equal(2, edits.Count);
        AnimationEditPlan.SetGenerated(edits.Single(edit => ReferenceEquals(edit.Container, f.Alternative)), "baked-alt.pap");
        Assert.Null(f.Alternative["FileSwaps"]![Loop]);
        Assert.Equal("baked-alt.pap", f.Alternative["Files"]![Loop]!.GetValue<string>());
        Assert.Equal("original-start.pap", f.Default["Files"]![Start]!.GetValue<string>());
        Assert.Equal("unrelated.pap", f.Default["Files"]![unrelated]!.GetValue<string>());
        Assert.Single(AnimationEditPlan.Families([Loop, Start, Loop.Replace("c0201", "c1801")]));
    }

    [Fact]
    public void SeamlessEditTargetsOnlyRealLoopAndRejectsOneShot()
    {
        var f = Fixture();
        var edits = AnimationEditPlan.Build(f.Root, [Loop, Start], false, false, _ => true, seamlessLoop: true);
        Assert.Equal(2, edits.Count);
        Assert.All(edits, edit => Assert.Equal(Loop, edit.TargetPath));
        Assert.Throws<InvalidDataException>(() => AnimationEditPlan.Build(f.Root, [Start], false, false, _ => true, seamlessLoop: true));
    }

    private static int I32(byte[] bytes, int offset) => BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset));
    private static void I32(byte[] bytes, int offset, int value) => BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(offset), value);
    private static short I16(byte[] bytes, int offset) => BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(offset));
    private static void I16(byte[] bytes, int offset, short value) => BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(offset), value);
    private static void Magic(byte[] bytes, int offset, string value) => Encoding.ASCII.GetBytes(value).CopyTo(bytes, offset);

    // Synthetic but structurally native TMB: actor -> track -> C009 + one
    // unrelated startup command. The latter must not survive the bypass.
    private static byte[] StartupTimeline(string name)
    {
        const int h = 12, r = h + 16, a = r + 16, t = a + 28, c = t + 24, other = c + 24, ids = other + 32, names = ids + 8;
        var text = Encoding.UTF8.GetBytes(name + "\0");
        var bytes = new byte[names + text.Length];
        Magic(bytes, 0, "TMLB"); I32(bytes, 4, bytes.Length); I32(bytes, 8, 6);
        Magic(bytes, h, "TMDH"); I32(bytes, h + 4, 16); I16(bytes, h + 8, 1); I16(bytes, h + 10, 8); I16(bytes, h + 12, 90);
        Magic(bytes, r, "TMAL"); I32(bytes, r + 4, 16); I32(bytes, r + 8, ids - (r + 8)); I32(bytes, r + 12, 1);
        Magic(bytes, a, "TMAC"); I32(bytes, a + 4, 28); I16(bytes, a + 8, 2); I16(bytes, a + 10, 1);
        I32(bytes, a + 12, 40); I32(bytes, a + 20, ids + 2 - (a + 8)); I32(bytes, a + 24, 1);
        Magic(bytes, t, "TMTR"); I32(bytes, t + 4, 24); I16(bytes, t + 8, 3); I16(bytes, t + 10, 4);
        I32(bytes, t + 12, ids + 4 - (t + 8)); I32(bytes, t + 16, 2);
        Magic(bytes, c, "C009"); I32(bytes, c + 4, 24); I16(bytes, c + 8, 4); I16(bytes, c + 10, 6);
        I32(bytes, c + 12, 80); I32(bytes, c + 20, names - (c + 8));
        Magic(bytes, other, "C063"); I32(bytes, other + 4, 32); I16(bytes, other + 8, 5);
        I16(bytes, ids, 2); I16(bytes, ids + 2, 3); I16(bytes, ids + 4, 4); I16(bytes, ids + 6, 5);
        text.CopyTo(bytes, names);
        return bytes;
    }

    private static byte[] Pap(string name, byte[] timeline)
    {
        const int info = 26, hkx = 66, footer = 106;
        var bytes = new byte[footer + timeline.Length];
        Magic(bytes, 0, "pap "); I32(bytes, 4, 0x20001); I16(bytes, 8, 1); I16(bytes, 10, 201);
        I32(bytes, 14, info); I32(bytes, 18, hkx); I32(bytes, 22, footer);
        Encoding.UTF8.GetBytes(name).CopyTo(bytes, info);
        timeline.CopyTo(bytes, footer);
        return bytes;
    }

    [Fact]
    public void StartupTimelineIsOneFrameAndHoldsExactGameLookupWithNoOriginalEvents()
    {
        var loop = Pap("cbem_dance16_2lp", StartupTimeline("cbem_dance16_2lp"));
        var startup = Pap("cbem_dance16_2st", StartupTimeline("cbem_dance16_2st"));
        var rewritten = PapStartupBypass.ReplaceTimeline(loop, PapTargetHeader.Read(loop), startup, "0201");
        var footer = rewritten[I32(rewritten, 22)..];
        Assert.Equal(5, I32(footer, 8));
        Assert.Equal((short)0, I16(footer, 12 + 10));
        Assert.Equal(PapStartupBypass.DurationFrames, I16(footer, 12 + 12));
        Assert.Equal(0, I32(footer, 44 + 12));
        Assert.Equal(1, I32(footer, 72 + 16));
        Assert.Equal((short)0, I16(footer, 96 + 10));
        Assert.Equal(1, I32(footer, 96 + 12));
        Assert.DoesNotContain("C063", Encoding.ASCII.GetString(footer));
        Assert.Equal(new[] { "cbem_dance16_2st" }, PapTimelineBinding.ReadAnimationReferences(footer, 1));
        Assert.Equal(new[] { "cbem_dance16_2st" }, PapTargetHeader.Read(rewritten).Names);
        Assert.Equal(loop[66..106], rewritten[66..106]); // underlying shortened HKX untouched here
    }

    [Fact]
    public void StartupWithUnknownOrWrongReachableCommandFailsClosed()
    {
        var template = StartupTimeline("start");
        Assert.Throws<InvalidDataException>(() => PapStartupBypass.BuildTimeline(template, "wrong"));
        I32(template, 44 + 20, int.MaxValue);
        Assert.Throws<InvalidDataException>(() => PapStartupBypass.BuildTimeline(template, "start"));
    }
}
