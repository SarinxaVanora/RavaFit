using System.Buffers.Binary;
using System.Text;

namespace RavaFit.Core.Animation;

/// <summary>Replaces a startup timeline with one immediate, one-frame playback
/// of the selected start lookup. The native HKX payload must separately hold
/// the matching loop's initial pose, with no startup events or root motion.</summary>
public static class PapStartupBypass
{
    public const float DurationSeconds = 1f / 30f;
    public const short DurationFrames = 1;
    private readonly record struct Item(int Offset, int Size, uint Magic);
    private const uint Tmlb = 0x424c4d54, Tmdh = 0x48444d54, Tmal = 0x4c414d54, Tmac = 0x43414d54, Tmtr = 0x52544d54, C009 = 0x39303043;

    public static byte[] ReplaceTimeline(ReadOnlySpan<byte> rebuiltLoopPap, PapTargetHeader loopHeader,
        ReadOnlySpan<byte> startupTemplate, string targetRace)
    {
        var start = PapTargetHeader.Read(startupTemplate);
        if (start.AnimationCount != 1 || loopHeader.AnimationCount != 1)
            throw new InvalidDataException("Startup removal is only supported for an unambiguous single animation.");
        loopHeader.ValidateSelectedTarget(start, targetRace);
        var offset = I32(rebuiltLoopPap, 22);
        if (offset <= 0 || offset > rebuiltLoopPap.Length)
            throw new InvalidDataException("The shortened animation had an invalid timeline.");
        var templateOffset = I32(startupTemplate, 22);
        var footer = BuildTimeline(startupTemplate[templateOffset..], start.Names[0]);
        var result = new byte[checked(offset + footer.Length)];
        rebuiltLoopPap[..offset].CopyTo(result);
        footer.CopyTo(result.AsSpan(offset));
        loopHeader.ApplySelectedTarget(result, start, targetRace);
        var header = PapTargetHeader.Read(result);
        if (!header.Names.SequenceEqual(start.Names, StringComparer.Ordinal)
            || !header.HavokIndices.SequenceEqual(loopHeader.HavokIndices)
            || !PapTimelineBinding.ReadAnimationReferences(footer, 1).SequenceEqual(start.Names, StringComparer.Ordinal))
            throw new InvalidDataException("The shortened startup could not be bound to the game's startup lookup.");
        return result;
    }

    /// <summary>Use the original game's reachable local animation command and actor,
    /// not guessed target/caster flags. Only a validated local C009 is retained;
    /// unrelated original startup events/effects are intentionally omitted.</summary>
    public static byte[] BuildTimeline(ReadOnlySpan<byte> template, string lookup)
    {
        // Copy only the validated template timeline; span is kept out of nested closures.
        var bytes = template.ToArray();
        if (bytes.Length < 12 || U32(bytes, 0) != Tmlb) throw Unsupported();
        var size = I32(bytes, 4);
        var count = I32(bytes, 8);
        if (size < 12 || size > bytes.Length || count < 1 || count > (size - 12) / 8) throw Unsupported();
        var cursor = 12;
        Item? header = null, root = null;
        var byId = new Dictionary<short, Item>();
        for (int i = 0; i < count; i++)
        {
            if (cursor > size - 8) throw Unsupported();
            var magic = U32(bytes, cursor);
            var length = I32(bytes, cursor + 4);
            if (length < 8 || length > size - cursor) throw Unsupported();
            var item = new Item(cursor, length, magic);
            switch (magic)
            {
                case Tmdh when length == 16 && header is null: header = item; break;
                case Tmal when length == 16 && root is null: root = item; break;
                case Tmdh or Tmal: throw Unsupported();
                case Tmac or Tmtr or C009:
                    if (length < 10 || !byId.TryAdd(I16(bytes, cursor + 8), item)) throw Unsupported();
                    break;
            }
            cursor += length;
        }
        if (header is null || root is null) throw Unsupported();
        var matches = new List<(Item Actor, Item Track, Item Command)>();
        foreach (var actorId in Ids(root.Value, 8))
        {
            if (!byId.TryGetValue(actorId, out var actor) || actor.Magic != Tmac || actor.Size != 28) continue;
            foreach (var trackId in Ids(actor, 20))
            {
                if (!byId.TryGetValue(trackId, out var track) || track.Magic != Tmtr || track.Size != 24) continue;
                foreach (var commandId in Ids(track, 12))
                {
                    if (!byId.TryGetValue(commandId, out var cmd) || cmd.Magic != C009 || cmd.Size != 24) continue;
                    var offset = Relative(cmd, 20, 1);
                    var end = Array.IndexOf(bytes, (byte)0, offset, size - offset);
                    if (end <= offset) throw Unsupported();
                    if (Encoding.UTF8.GetString(bytes, offset, end - offset) == lookup)
                        matches.Add((actor, track, cmd));
                }
            }
        }
        if (matches.Count != 1) throw Unsupported();

        var match = matches[0];
        // The native TMB container is header + timeline actor list + local C009.
        const int h = 12, r = h + 16, a = r + 16, t = a + 28, c = t + 24, ids = c + 24, name = ids + 6;
        var text = Encoding.UTF8.GetBytes(lookup + "\0");
        var output = new byte[name + text.Length];
        bytes.AsSpan(0, 12).CopyTo(output);
        Write32(output, 4, output.Length); Write32(output, 8, 5);
        Copy(header.Value, h); Copy(root.Value, r); Copy(match.Actor, a); Copy(match.Track, t); Copy(match.Command, c);
        Write16(output, h + 10, 0); Write16(output, h + 12, DurationFrames); // header start and length
        Write32(output, r + 8, ids - (r + 8)); Write32(output, r + 12, 1);
        Write16(output, ids, I16(output, a + 8));
        Write32(output, a + 12, 0); // actor delay
        Write32(output, a + 20, ids + 2 - (a + 8)); Write32(output, a + 24, 1);
        Write16(output, ids + 2, I16(output, t + 8));
        Write16(output, t + 10, 0);
        Write32(output, t + 12, ids + 4 - (t + 8)); Write32(output, t + 16, 1);
        Write32(output, t + 20, 0); // no startup Lua gate
        Write16(output, ids + 4, I16(output, c + 8));
        Write16(output, c + 10, 0); Write32(output, c + 12, DurationFrames);
        Write32(output, c + 20, name - (c + 8));
        text.CopyTo(output, name);
        if (!PapTimelineBinding.ReadAnimationReferences(output, 1).SequenceEqual(new[] { lookup }, StringComparer.Ordinal))
            throw Unsupported();
        return output;

        void Copy(Item item, int to) => bytes.AsSpan(item.Offset, item.Size).CopyTo(output.AsSpan(to));
        short[] Ids(Item item, int field)
        {
            var entries = I32(bytes, item.Offset + field + 4);
            if (entries == 0) return [];
            if (entries < 0 || entries > size / 2) throw Unsupported();
            var at = Relative(item, field, checked(entries * 2));
            var values = new short[entries];
            for (int i = 0; i < entries; i++) values[i] = I16(bytes, at + i * 2);
            return values;
        }
        int Relative(Item item, int field, int required)
        {
            if (field > item.Size - 4) throw Unsupported();
            var relative = I32(bytes, item.Offset + field);
            var position = (long)item.Offset + 8 + relative;
            if (relative <= 0 || position < cursor || position + required > size) throw Unsupported();
            return (int)position;
        }
    }

    private static InvalidDataException Unsupported()
        => new("This startup has a timeline that cannot be bypassed safely. The original animation was left unchanged.");
    private static short I16(ReadOnlySpan<byte> bytes, int off) => BinaryPrimitives.ReadInt16LittleEndian(bytes[off..]);
    private static int I32(ReadOnlySpan<byte> bytes, int off) => BinaryPrimitives.ReadInt32LittleEndian(bytes[off..]);
    private static uint U32(ReadOnlySpan<byte> bytes, int off) => BinaryPrimitives.ReadUInt32LittleEndian(bytes[off..]);
    private static void Write16(Span<byte> bytes, int off, short value) => BinaryPrimitives.WriteInt16LittleEndian(bytes[off..], value);
    private static void Write32(Span<byte> bytes, int off, int value) => BinaryPrimitives.WriteInt32LittleEndian(bytes[off..], value);
}
