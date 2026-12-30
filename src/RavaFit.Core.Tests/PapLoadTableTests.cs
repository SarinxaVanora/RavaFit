using System.Buffers.Binary;
using System.Text;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class PapLoadTableTests
{
    private static string Pap(string race, string key) => $"chara/human/c{race}/animation/a0001/bt_common/{key}.pap";

    [Fact]
    public void BeeKneesRowsResolvePhysicalGamePapsForSharedActorRoutesWithoutInventingRaceFiles()
    {
        // Installed Emote row 216, ActionTimeline rows 7392 and 7391.
        // The synthetic PLT models a shared route; it is not a claim about
        // the unobserved contents of the user's installed game's PLT.
        var table = PapLoadTable.Read(Table());
        Assert.Equal(Pap("0101", "emote/dance16_loop"), table.Resolve(Pap("1801", "emote/dance16_loop")));
        Assert.Equal(Pap("0101", "emote/dance16_start"), table.Resolve(Pap("1801", "emote/dance16_start")));
        Assert.Equal(Pap("0201", "emote/dance16_loop"), table.Resolve(Pap("0201", "emote/dance16_loop")));
        Assert.Equal(Pap("1801", "emote/dance03_loop"), table.Resolve(Pap("1801", "emote/dance03_loop")));

        var present = new HashSet<string> {
            Pap("0101", "emote/dance16_loop"), Pap("0101", "emote/dance16_start"),
            // Even if a nominal path is present, the game uses the PLT target instead.
            Pap("1801", "emote/dance16_loop"), Pap("1801", "emote/dance16_start")
        };
        var chooser = new PlayerEmoteCatalogue(present.Contains, _ => null, [], table);
        var selections = chooser.Resolve(new(216, "Bee's Knees", "/beesknees",
            [new("emote/dance16_loop", 2, 1), new("emote/dance16_start", 2, 0)]));
        var loop = Assert.Single(selections, choice => choice.Name.Contains("Loop only"));
        Assert.Equal(new[] { Pap("0101", "emote/dance16_loop") }, loop.PathsByRace["0101"]);
        Assert.False(loop.PathsByRace.ContainsKey("1801"));
        Assert.Contains("/beesknees", loop.SearchText);
        Assert.Equal(Pap("0101", "emote/dance16_loop"), table.Resolve(
            AnimationPathPlan.RewriteRace(loop.PathsByRace["0101"][0], "1801")));
        Assert.Null(AnimationPathPlan.TryBuildCompatible([Pap("0201", "emote/custom")], "0201", "1801",
            loop.PathsByRace["0101"], out _));
        Assert.Single(AnimationPathPlan.Build([Pap("0201", "emote/custom")], "0201", "0101", loop.PathsByRace["0101"]));
    }

    [Fact]
    public void WildcardAndRedirectRankRespectGameTableBounds()
    {
        var table = PapLoadTable.Read(Table());
        Assert.Equal(Pap("0101", "emote_sp/special_new"), table.Resolve(Pap("1801", "emote_sp/special_new")));
        Assert.Throws<InvalidDataException>(() => PapLoadTable.Read(Table()[..40]));
        var corrupt = Table();
        BinaryPrimitives.WriteUInt16LittleEndian(corrupt.AsSpan(16 + 5 * 12 + 6), ushort.MaxValue);
        Assert.Throws<InvalidDataException>(() => PapLoadTable.Read(corrupt));
    }

    private static byte[] Table()
    {
        var names = new[] { "emote/dance16_loop", "emote/dance16_start", "emote/no", "emote/no2", "emote_sp/*" };
        var nameBytes = Encoding.ASCII.GetBytes(string.Join('\0', names) + "\0");
        var dirBytes = Encoding.ASCII.GetBytes("bt_common\0");
        const int bodyStart = 16 + 5 * 12;
        const int redirectStart = bodyStart + 168;
        const int dirStart = redirectStart + 8 * 8;
        var bytes = new byte[dirStart + dirBytes.Length + nameBytes.Length];
        void U16(int offset, ushort value) => BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(offset), value);
        void U32(int offset, uint value) => BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(offset), value);
        U16(0, 5); U16(2, 1); U32(8, dirStart); U32(12, (uint)(dirStart + dirBytes.Length));
        var offset = 0;
        for (var i = 0; i < names.Length; i++)
        {
            U32(16 + i * 12, i == 4 ? 0x400u : 0);
            U32(16 + i * 12 + 8, (uint)offset);
            offset += names[i].Length + 1;
        }
        U32(bodyStart, 1801); U16(bodyStart + 4, 1);
        // First two groups of four pack entries redirected. Last group wildcard.
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(bodyStart + 8), 3);
        for (var i = 0; i < 8; i++)
        {
            U32(redirectStart + i * 8, 101); U16(redirectStart + i * 8 + 4, 1);
        }
        dirBytes.CopyTo(bytes, dirStart);
        nameBytes.CopyTo(bytes, dirStart + dirBytes.Length);
        return bytes;
    }
}
