using System.Buffers.Binary;
using System.Numerics;
using System.Text;

namespace RavaFit.Core.Animation;

/// <summary>Resolve the installed game's PAP loading routes, not asset existence alone.
/// Layout: https://github.com/WorkingRobot/XIViewer/blob/4674dd3acedab613c18fe9594253d3cfd30419c0/viewer/src/character/stance.rs
/// This never mutates the global PLT, and never guesses a racial fallback.</summary>
public sealed class PapLoadTable
{
    public const string GamePath = "chara/xls/animation/papLoadTable.plt";
    private sealed record Pack(string Directory, string Name, bool Wildcard);
    private sealed record Body(ushort Base, ulong[] Groups);
    private sealed record Redirect(uint Model, ushort Set, string? Directory);
    private readonly Dictionary<(uint, ushort), Body> _bodies;
    private readonly Redirect[] _redirects;
    private readonly Dictionary<string, (int Index, Pack Pack)[]> _byDirectory;

    private PapLoadTable(Pack[] packs, Dictionary<(uint, ushort), Body> bodies, Redirect[] redirects)
    {
        _bodies = bodies;
        _redirects = redirects;
        _byDirectory = packs.Select((pack, index) => (Index: index, Pack: pack))
            .GroupBy(item => item.Pack.Directory, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.ToArray(), StringComparer.Ordinal);
    }

    public static PapLoadTable Read(byte[] data)
    {
        if (data.Length < 16) throw new InvalidDataException("Truncated PAP load table.");
        ushort U16(int p) => BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(p, 2));
        uint U32(int p) => BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(p, 4));
        var packs = U16(0);
        var bodies = U16(2);
        var dirStart = (long)U32(8);
        var nameStart = (long)U32(12);
        var bodyStart = 16 + packs * 12;
        var redirectStart = bodyStart + bodies * 168;
        if (dirStart < redirectStart || nameStart < dirStart || nameStart > data.Length
            || (dirStart - redirectStart) % 8 != 0 || packs > 5120)
            throw new InvalidDataException("Invalid PAP load table boundaries.");

        string ReadName(long start, long end, uint offset)
        {
            var p = start + offset;
            if (p < start || p >= end) throw new InvalidDataException("Invalid PAP load table string offset.");
            var length = data.AsSpan((int)p, (int)(end - p)).IndexOf((byte)0);
            if (length < 0 || length > 1024) throw new InvalidDataException("Invalid PAP load table string.");
            return Encoding.ASCII.GetString(data, (int)p, length).ToLowerInvariant();
        }
        string Dir(uint offset) => ReadName(dirStart, nameStart, offset);

        var packList = new Pack[packs];
        for (var i = 0; i < packs; i++)
        {
            var at = 16 + i * 12;
            packList[i] = new Pack(Dir(U32(at + 4)), ReadName(nameStart, data.Length, U32(at + 8)), (U32(at) & 0x400) != 0);
        }
        var bodyList = new Dictionary<(uint, ushort), Body>();
        for (var i = 0; i < bodies; i++)
        {
            var at = bodyStart + i * 168;
            var groups = new ulong[20];
            for (var j = 0; j < groups.Length; j++)
                groups[j] = BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(at + 8 + j * 8, 8));
            if (!bodyList.TryAdd((U32(at), U16(at + 4)), new Body(U16(at + 6), groups)))
                throw new InvalidDataException("Duplicate PAP load table body/set.");
        }
        var redirectList = new Redirect[(int)((dirStart - redirectStart) / 8)];
        for (var i = 0; i < redirectList.Length; i++)
        {
            var at = redirectStart + i * 8;
            redirectList[i] = new Redirect(U32(at), U16(at + 4), U16(at + 6) < nameStart - dirStart ? Dir(U16(at + 6)) : null);
        }
        foreach (var body in bodyList.Values)
        {
            var count = body.Groups.Sum(BitOperations.PopCount);
            if (count != 0 && 4L * (body.Base + count) > redirectList.Length)
                throw new InvalidDataException("PAP load table body redirects exceed table bounds.");
        }
        return new PapLoadTable(packList, bodyList, redirectList);
    }

    public string Resolve(string requestedPath)
    {
        var path = AnimationPathPlan.Normalize(requestedPath);
        var race = AnimationPathPlan.RaceCode(path);
        if (race is null || !ushort.TryParse(race, out var model)) return path;
        const string marker = "/animation/a0001/";
        var relative = path[(path.IndexOf(marker, StringComparison.Ordinal) + marker.Length)..];
        var slash = relative.IndexOf('/');
        if (slash < 0 || !_bodies.TryGetValue((model, 1), out var body)
            || !_byDirectory.TryGetValue(relative[..slash], out var packs)) return path;
        var file = relative[(slash + 1)..^4];
        foreach (var (index, pack) in packs)
        {
            if (pack.Wildcard)
            {
                var star = pack.Name.IndexOf('*');
                if (star < 0 || !file.StartsWith(pack.Name[..star], StringComparison.Ordinal)) continue;
            }
            else if (file != pack.Name) continue;
            var word = index >> 8;
            var bit = (index >> 2) & 63;
            var held = body.Groups[word];
            if ((held & (1UL << bit)) == 0) return path;
            var rank = body.Groups.Take(word).Sum(BitOperations.PopCount)
                + BitOperations.PopCount(held & ((1UL << bit) - 1));
            var redirect = _redirects[4 * (body.Base + rank) + (index & 3)];
            if (redirect.Model > ushort.MaxValue || redirect.Set != 1)
                throw new InvalidDataException("PAP load table selects an unsupported animation model/set.");
            var routed = $"chara/human/c{redirect.Model:D4}/animation/a0001/{redirect.Directory ?? relative[..slash]}/{file}.pap";
            if (AnimationPathPlan.RaceCode(routed) is null)
                throw new InvalidDataException("PAP load table selects an unsupported actor route.");
            return routed;
        }
        return path;
    }
}
