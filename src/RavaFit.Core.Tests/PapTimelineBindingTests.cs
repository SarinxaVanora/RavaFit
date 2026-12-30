using System.Buffers.Binary;
using System.Text;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class PapTimelineBindingTests
{
    private static int I32(ReadOnlySpan<byte> data, int offset) => BinaryPrimitives.ReadInt32LittleEndian(data[offset..]);
    private static void I32(Span<byte> data, int offset, int value) => BinaryPrimitives.WriteInt32LittleEndian(data[offset..], value);
    private static void U16(Span<byte> data, int offset, ushort value) => BinaryPrimitives.WriteUInt16LittleEndian(data[offset..], value);
    private static void Magic(Span<byte> data, int offset, string value) => Encoding.ASCII.GetBytes(value).CopyTo(data[offset..]);

    // Two animation commands plus an unrelated pointer-bearing command. Its
    // pointer intentionally shares the C009 source string, which must never
    // be overwritten in place even if the replacement happens to fit.
    private static byte[] Timeline(string motion, string face)
    {
        const int cmd1 = 12, cmd2 = cmd1 + 24, cmd3 = cmd2 + 40, strings = cmd3 + 32;
        var motionBytes = Encoding.UTF8.GetBytes(motion + "\0");
        var faceBytes = Encoding.UTF8.GetBytes(face + "\0");
        var result = new byte[strings + motionBytes.Length + faceBytes.Length];
        Magic(result, 0, "TMLB");
        I32(result, 4, result.Length); I32(result, 8, 3);
        Magic(result, cmd1, "C009"); I32(result, cmd1 + 4, 24); I32(result, cmd1 + 20, strings - (cmd1 + 8));
        Magic(result, cmd2, "C010"); I32(result, cmd2 + 4, 40); I32(result, cmd2 + 32, strings + motionBytes.Length - (cmd2 + 8));
        Magic(result, cmd3, "C063"); I32(result, cmd3 + 4, 32); I32(result, cmd3 + 20, strings - (cmd3 + 8));
        motionBytes.CopyTo(result, strings);
        faceBytes.CopyTo(result, strings + motionBytes.Length);
        return result;
    }

    private static byte[] Pap(ushort race, string name, byte[] footer)
    {
        const int info = 26, hkx = 66, footerOffset = 82;
        var bytes = new byte[footerOffset + footer.Length];
        Magic(bytes, 0, "pap "); I32(bytes, 4, 0x20001);
        U16(bytes, 8, 1); U16(bytes, 10, race);
        I32(bytes, 14, info); I32(bytes, 18, hkx); I32(bytes, 22, footerOffset);
        Encoding.UTF8.GetBytes(name).CopyTo(bytes, info);
        U16(bytes, info + 34, 3); // source HKX index must be preserved
        for (int i = hkx; i < footerOffset; i++) bytes[i] = (byte)i;
        footer.CopyTo(bytes, footerOffset);
        return bytes;
    }

    [Theory]
    [InlineData("source_motion", "target")]
    [InlineData("source_motion", "target_motion_with_longer_name")]
    [InlineData("cbem_dance16_2lp", "cbem_dance03_2lp")]
    public void DifferentLookupRebasesOnlyLocalAnimationCommand(string sourceName, string targetName)
    {
        var footer = Timeline(sourceName, "cfxf_grin");
        var source = Pap(101, sourceName, footer);
        var target = Pap(1801, targetName, Timeline(targetName, "target_face"));
        var sourceHeader = PapTargetHeader.Read(source);
        var rewritten = sourceHeader.ApplySelectedTargetAndTimeline(source, PapTargetHeader.Read(target), "1801");
        var header = PapTargetHeader.Read(rewritten);
        Assert.Equal("1801", header.RaceCode);
        Assert.Equal(new[] { targetName }, header.Names);
        Assert.Equal(new short[] { 3 }, header.HavokIndices);
        Assert.Equal(source.AsSpan(66, 16).ToArray(), rewritten.AsSpan(66, 16).ToArray());
        Assert.Equal(82, I32(rewritten, 22));
        var result = rewritten[82..];
        Assert.Equal(result.Length, I32(result, 4));
        Assert.Equal(new[] { targetName, "cfxf_grin" }, PapTimelineBinding.ReadAnimationReferences(result, 1));
        // All original bytes remain identical except TMLB size and C009
        // offset. The unknown C063 pointer still resolves the original data.
        for (var i = 0; i < footer.Length; i++)
            if ((i < 4 || i >= 8) && (i < 32 || i >= 36)) Assert.Equal(footer[i], result[i]);
        Assert.True(result.Length > footer.Length);
    }

    [Fact]
    public void SameLookupPreservesTimelineExactly()
    {
        var footer = Timeline("motion", "face");
        var source = Pap(201, "motion", footer);
        var target = Pap(1801, "motion", Timeline("motion", "other"));
        var rewritten = PapTargetHeader.Read(source).ApplySelectedTargetAndTimeline(source, PapTargetHeader.Read(target), "1801");
        Assert.Equal(footer, rewritten[82..]);
        Assert.Equal("1801", PapTargetHeader.Read(rewritten).RaceCode);
    }

    [Fact]
    public void C010LocalNameIsRebasedButExternalPathIsNot()
    {
        var footer = Timeline("old", "old");
        var source = Pap(101, "old", footer);
        var target = Pap(1801, "new", Timeline("new", "new"));
        var renamed = PapTargetHeader.Read(source).ApplySelectedTargetAndTimeline(source, PapTargetHeader.Read(target), "1801");
        Assert.Equal(new[] { "new", "new" }, PapTimelineBinding.ReadAnimationReferences(renamed.AsSpan(82), 1));
        var external = Pap(101, "old", Timeline("old", "bt_common/emote/old.pap"));
        var preserved = PapTargetHeader.Read(external).ApplySelectedTargetAndTimeline(external, PapTargetHeader.Read(target), "1801");
        Assert.Equal(new[] { "new", "bt_common/emote/old.pap" }, PapTimelineBinding.ReadAnimationReferences(preserved.AsSpan(82), 1));
    }

    [Fact]
    public void MalformedTimelineFailsClosedInsteadOfProducingUnplayableReplacement()
    {
        var broken = Timeline("old", "face");
        I32(broken, 32, int.MaxValue);
        var source = Pap(101, "old", broken);
        var target = Pap(1801, "new", Timeline("new", "face"));
        Assert.Throws<InvalidDataException>(() => PapTargetHeader.Read(source).ApplySelectedTargetAndTimeline(source, PapTargetHeader.Read(target), "1801"));
    }
}
