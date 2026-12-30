using System.Buffers.Binary;
using System.Text;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class PlayerEmoteCatalogueTests
{
    private static string Pap(string race, string key, string root = "bt_common")
        => $"chara/human/c{race}/animation/a0001/{root}/{key}.pap";
    private static PlayerEmoteTimeline Timeline(string key, int loadType = 2, int mode = 1) => new(key, loadType, mode);

    [Theory]
    [InlineData(101, "Step Dance", "emote/dance_male")]
    [InlineData(102, "Harvest Dance", "emote/dance_female")]
    [InlineData(119, "Gold Dance", "emote/dance04")]
    [InlineData(126, "Moogle Dance", "emote/dance05")]
    [InlineData(114, "Most Gentlemanly", "emote_sp/sp01")]
    public void NamedDanceAndSpecialEmotesExposeAllPhasesAndExactSelectableLoop(uint row, string name, string key)
    {
        // Real Emote/ActionTimeline row keys; synthetic archive existence, never bundled game data.
        var paths = new[] { "0201", "1801" }.SelectMany(race =>
            new[] { Pap(race, key + "_start"), Pap(race, key + "_loop") }).ToHashSet();
        var resolver = NewResolver(paths);
        var selections = resolver.Resolve(new PlayerEmoteDefinition(row, name, "/test",
            [Timeline(key + "_loop"), Timeline(key + "_start", mode: 0)]));
        var whole = Assert.Single(selections, item => item.Name == name);
        Assert.Equal(new[] { "0201", "1801" }, whole.PathsByRace.Keys);
        Assert.Equal(new[] { Pap("0201", key + "_start"), Pap("0201", key + "_loop") }, whole.PathsByRace["0201"]);
        var loop = Assert.Single(selections, item => item.Name.Contains("Loop only"));
        Assert.Equal(new[] { Pap("1801", key + "_loop") }, loop.PathsByRace["1801"]);
        Assert.Null(AnimationPathPlan.TryBuildCompatible([Pap("0201", "emote/custom")], "0201", "1801",
            whole.PathsByRace["1801"], out _));
        var selectedLoop = AnimationPathPlan.Build([Pap("0201", "emote/custom")], "0201", "1801", loop.PathsByRace["1801"], paths.Contains);
        Assert.Equal(Pap("1801", key + "_loop"), Assert.Single(selectedLoop).Value);
        var same = AnimationPathPlan.Build(whole.PathsByRace["0201"], "0201", "1801", whole.PathsByRace["1801"], paths.Contains);
        Assert.Equal(2, same.Count);
    }

    [Fact]
    public void UnphasedNamedEmoteDoesNotAccidentallyReplaceDifferentPhasedEmote()
    {
        // These are separate named emotes with the same basename in game data.
        var sip = Pap("0201", "emote_sp/sp72");
        var gulpStart = Pap("0201", "emote_sp/sp72_start");
        var gulpLoop = Pap("0201", "emote_sp/sp72_loop");
        var resolver = NewResolver([sip, gulpStart, gulpLoop]);
        var sipResult = Assert.Single(resolver.Resolve(new(298, "Gridanian Sip", "/sip", [Timeline("emote_sp/sp72")])));
        Assert.Equal(new[] { sip }, sipResult.PathsByRace["0201"]);
        var gulp = resolver.Resolve(new(301, "Gridanian Gulp", "/gulp", [Timeline("emote_sp/sp72_loop"), Timeline("emote_sp/sp72_start")])).First();
        Assert.Equal(new[] { gulpStart, gulpLoop }, gulp.PathsByRace["0201"]);
    }

    [Fact]
    public void GroundChairUpperAndAdjustmentRolesAreIndependentlySelectableAndMatchExactly()
    {
        var first = new[] { "emote/clap", "emote/j_clap", "emote/s_clap", "emote/u_clap", "emote/add_clap", "emote_ajust/u_clap" };
        var second = first.Select(key => key.Replace("clap", "wave")).ToArray();
        var paths = first.Select(key => Pap("0201", key)).Concat(second.Select(key => Pap("1801", key))).ToHashSet();
        var resolver = NewResolver(paths);
        var clap = resolver.Resolve(new(7, "Clap", "/clap", first.Select(key => Timeline(key)).ToArray()));
        var wave = resolver.Resolve(new(16, "Wave", "/wave", second.Select(key => Timeline(key)).ToArray()));
        Assert.Contains(clap, item => item.Name.Contains("Ground sit"));
        Assert.Contains(clap, item => item.Name.Contains("Chair sit"));
        Assert.Contains(clap, item => item.Name.Contains("Upper body"));
        Assert.Contains(clap, item => item.Name.Contains("Additive"));
        Assert.Contains(clap, item => item.Name.Contains("Adjustment"));
        var mapping = AnimationPathPlan.Build(clap[0].PathsByRace["0201"], "0201", "1801", wave[0].PathsByRace["1801"], paths.Contains);
        Assert.Equal(first.Length, mapping.Count);
        foreach (var key in first)
            Assert.Equal(Pap("1801", key.Replace("clap", "wave")), mapping[Pap("0201", key)]);
    }

    [Fact]
    public void PerJobTimelineModeDiscoversActualInstalledJobRootsWithoutFixedJobList()
    {
        var newJobRoot = "bt_new_abc";
        var oldJobRoot = "bt_swd_sld";
        var known = new[]
        {
            Pap("1801", "emote/battle02", newJobRoot),
            Pap("0201", "emote/battle02", oldJobRoot),
        }.ToHashSet();
        var resolver = NewResolver(known, jobKeys: [$"ws/{newJobRoot}/ws01", $"ws/{oldJobRoot}/ws01"]);
        var selection = resolver.Resolve(new(121, "Battle Stance", "/bstance", [Timeline("emote/battle02", mode: 2)]));
        Assert.Equal(known.Order(), selection[0].PathsByRace.Values.SelectMany(paths => paths).Order());
        Assert.Contains(selection, item => item.Name.Contains(newJobRoot) && item.PathsByRace.ContainsKey("1801"));
        Assert.Contains(selection, item => item.Name.Contains(oldJobRoot) && item.PathsByRace.ContainsKey("0201"));
    }

    [Fact]
    public void TimelineReferencesResolveSpecialEmoteActualPapsAndIgnoreUnusedOrUnsupportedTracks()
    {
        var timelinePath = "chara/action/emote_sp/alias.tmb";
        var nestedPath = "chara/action/emote_sp/nested.tmb";
        var nested = Pap("1801", "emote_sp/actual_nested");
        var alternate = Pap("0201", "emote_sp/actual");
        var unused = Pap("0201", "emote_sp/unused");
        var unsupported = "chara/human/c0201/animation/f0001/nonresident/face.pap";
        var malformed = "chara/action/emote_sp/bad.tmb";
        var files = new Dictionary<string, byte[]>
        {
            [timelinePath] = Tmb([
                ("C009", "bt_common/emote_sp/actual.pap", true),
                ("C002", "chara/action/emote_sp/nested.tmb", true),
                ("C010", unsupported, true),
                ("C009", unused, false),
            ]),
            [nestedPath] = Tmb([("C010", "chara/human/c1801/animation/a0001/bt_common/emote_sp/actual_nested.pap", true),
                ("C002", timelinePath, true)]), // recursive cycle must terminate
            [malformed] = [0x54, 0x4d],
        };
        var existing = new HashSet<string> { alternate, nested, unused, unsupported };
        var resolver = NewResolver(existing, files);
        var selections = resolver.Resolve(new(900, "Alias Special", "/alias",
            [Timeline("emote_sp/alias"), Timeline("emote_sp/bad")]));
        Assert.Equal(new[] { alternate }, selections[0].PathsByRace["0201"]);
        Assert.Equal(new[] { nested }, selections[0].PathsByRace["1801"]);
        Assert.DoesNotContain(selections.SelectMany(item => item.PathsByRace.Values.SelectMany(paths => paths)), path => path == unused || path == unsupported);
        Assert.DoesNotContain("0101", selections[0].PathsByRace.Keys);
    }

    [Fact]
    public void FaceOnlyAndMissingExactRacePathsAreNotInvented()
    {
        var unsupported = "chara/human/c0201/animation/f0003/nonresident/smile.pap";
        var shared = Pap("0101", "emote/wave");
        var resolver = NewResolver([unsupported, shared]);
        Assert.Empty(resolver.Resolve(new(69, "Smile", "/smile", [Timeline("facial/pose/smile", 0, 0)])));
        var result = Assert.Single(resolver.Resolve(new(1, "Wave", "/wave", [Timeline("emote/wave")])));
        Assert.Equal(new[] { "0101" }, result.PathsByRace.Keys);
        Assert.Equal(new[] { shared }, result.PathsByRace["0101"]);
    }

    private static PlayerEmoteCatalogue NewResolver(IEnumerable<string> existing,
        IReadOnlyDictionary<string, byte[]>? timelines = null, IEnumerable<string>? jobKeys = null)
    {
        var paths = existing.ToHashSet(StringComparer.OrdinalIgnoreCase);
        return new PlayerEmoteCatalogue(path => paths.Contains(path) || timelines?.ContainsKey(path) == true,
            path => timelines?.GetValueOrDefault(path), jobKeys ?? []);
    }

    // Synthetic TMLB chunk stream with actual actor/track/entry links and offset strings.
    private static byte[] Tmb((string Type, string Path, bool Referenced)[] commands)
    {
        var bytes = new List<byte>(new byte[12]);
        var root = AddChunk("TMAL", 16, null);
        var actor = AddChunk("TMAC", 28, 1);
        var track = AddChunk("TMTR", 24, 2);
        var commandChunks = commands.Select((command, i) => (command, Id: (short)(i + 3),
            Offset: AddChunk(command.Type, command.Type switch { "C002" => 28, "C009" => 24, _ => 40 }, (short)(i + 3)))).ToArray();
        WriteIds(root, 8, [1]);
        WriteIds(actor, 20, [2]);
        WriteIds(track, 12, commandChunks.Where(item => item.command.Referenced).Select(item => item.Id).ToArray());
        foreach (var item in commandChunks)
        {
            var stringOffset = bytes.Count;
            bytes.AddRange(Encoding.UTF8.GetBytes(item.command.Path));
            bytes.Add(0);
            WriteInt(item.Offset + (item.command.Type switch { "C002" => 24, "C009" => 20, _ => 32 }), stringOffset - item.Offset - 8);
        }
        WriteMagic(0, "TMLB");
        WriteInt(4, bytes.Count);
        WriteInt(8, 3 + commands.Length);
        return bytes.ToArray();

        int AddChunk(string magic, int length, short? id)
        {
            var offset = bytes.Count;
            bytes.AddRange(new byte[length]);
            WriteMagic(offset, magic);
            WriteInt(offset + 4, length);
            if (id.HasValue) WriteShort(offset + 8, id.Value);
            return offset;
        }

        void WriteIds(int offset, int field, short[] ids)
        {
            var start = bytes.Count;
            foreach (var id in ids)
            {
                bytes.AddRange(new byte[2]);
                WriteShort(bytes.Count - 2, id);
            }
            WriteInt(offset + field, start - offset - 8);
            WriteInt(offset + field + 4, ids.Length);
        }

        void WriteMagic(int offset, string magic)
        {
            for (var i = 0; i < magic.Length; i++) bytes[offset + i] = (byte)magic[i];
        }

        void WriteInt(int offset, int value)
        {
            Span<byte> encoded = stackalloc byte[4];
            BinaryPrimitives.WriteInt32LittleEndian(encoded, value);
            for (var i = 0; i < 4; i++) bytes[offset + i] = encoded[i];
        }

        void WriteShort(int offset, short value)
        {
            Span<byte> encoded = stackalloc byte[2];
            BinaryPrimitives.WriteInt16LittleEndian(encoded, value);
            for (var i = 0; i < 2; i++) bytes[offset + i] = encoded[i];
        }
    }
}
