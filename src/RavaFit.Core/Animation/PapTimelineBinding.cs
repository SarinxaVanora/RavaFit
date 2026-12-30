using System.Buffers.Binary;
using System.Text;

namespace RavaFit.Core.Animation;

/// <summary>Remap only native PAP timeline animation-name references when
/// replacing an animation lookup. TMB commands retain their authored timing,
/// facial motion, effects, sound paths and unknown fields.</summary>
public static class PapTimelineBinding
{
    private const uint Tmlb = 0x424c4d54;
    private const uint C009 = 0x39303043; // PAP-local animation
    private const uint C010 = 0x30313043; // Animation (may reference an external path)
    private const int HeaderSize = 12;
    private readonly record struct AnimationReference(int FieldOffset, int BaseOffset, string Name);

    internal static byte[] RewriteFooter(ReadOnlySpan<byte> footer, IReadOnlyList<string> sourceNames, IReadOnlyList<string> targetNames)
    {
        if (sourceNames.Count != targetNames.Count || sourceNames.Count == 0)
            throw new InvalidDataException("PAP timeline lookup lists do not have matching animation entries.");
        var replacements = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var i = 0; i < sourceNames.Count; i++)
            if (!string.Equals(sourceNames[i], targetNames[i], StringComparison.Ordinal))
                replacements.Add(sourceNames[i], targetNames[i]);
        // Same-identity conversions should never rewrite authored timeline bytes.
        if (replacements.Count == 0) return footer.ToArray();

        using var output = new MemoryStream(footer.Length);
        var position = 0;
        for (var i = 0; i < sourceNames.Count; i++)
        {
            var length = GetTimelineSize(footer[position..]);
            var timeline = footer.Slice(position, length);
            var rewritten = RewriteTimeline(timeline, replacements);
            output.Write(rewritten);
            position += length;
            if (i == sourceNames.Count - 1) continue;

            // PAP TMBs are individually aligned to the start of the footer,
            // not necessarily a globally aligned absolute file offset.
            var oldPadding = (4 - (position & 3)) & 3;
            var newPadding = (4 - ((int)output.Length & 3)) & 3;
            if (oldPadding > footer.Length - position)
                throw new InvalidDataException("PAP timeline padding is truncated.");
            var preserve = Math.Min(oldPadding, newPadding);
            output.Write(footer.Slice(position, preserve));
            for (var pad = preserve; pad < newPadding; pad++) output.WriteByte(0);
            position += oldPadding;
        }
        // Preserve any trailing authored bytes beyond the indexed timelines.
        output.Write(footer[position..]);
        return output.ToArray();
    }

    /// <summary>Read local C009 and C010 animation references without scanning
    /// arbitrary strings or unrelated chunks. Useful for emitted-file checks.</summary>
    public static IReadOnlyList<string> ReadAnimationReferences(ReadOnlySpan<byte> footer, int expectedTimelines)
    {
        if (expectedTimelines <= 0) throw new ArgumentOutOfRangeException(nameof(expectedTimelines));
        var result = new List<string>();
        var position = 0;
        for (var i = 0; i < expectedTimelines; i++)
        {
            var length = GetTimelineSize(footer[position..]);
            result.AddRange(ReadReferences(footer.Slice(position, length)).Select(reference => reference.Name));
            position += length;
            if (i != expectedTimelines - 1)
            {
                var pad = (4 - (position & 3)) & 3;
                if (pad > footer.Length - position) throw new InvalidDataException("PAP timeline padding is truncated.");
                position += pad;
            }
        }
        return result;
    }

    private static int GetTimelineSize(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < HeaderSize || BinaryPrimitives.ReadUInt32LittleEndian(bytes) != Tmlb)
            throw new InvalidDataException("PAP contains an unrecognized or truncated embedded TMB timeline.");
        var size = BinaryPrimitives.ReadInt32LittleEndian(bytes[4..]);
        if (size < HeaderSize || size > bytes.Length)
            throw new InvalidDataException("PAP embedded TMB has an invalid size.");
        return size;
    }

    private static IReadOnlyList<AnimationReference> ReadReferences(ReadOnlySpan<byte> timeline)
    {
        var size = GetTimelineSize(timeline);
        var count = BinaryPrimitives.ReadInt32LittleEndian(timeline[8..]);
        if (count < 0 || count > (size - HeaderSize) / 8)
            throw new InvalidDataException("PAP embedded TMB has an invalid entry count.");
        var fields = new List<(int FieldOffset, int BaseOffset)>();
        var position = HeaderSize;
        for (var i = 0; i < count; i++)
        {
            if (position > size - 8) throw new InvalidDataException("PAP embedded TMB entry is truncated.");
            var magic = BinaryPrimitives.ReadUInt32LittleEndian(timeline[position..]);
            var length = BinaryPrimitives.ReadInt32LittleEndian(timeline[(position + 4)..]);
            if (length < 8 || length > size - position)
                throw new InvalidDataException("PAP embedded TMB entry has an invalid size.");
            var field = magic switch { C009 => 20, C010 => 32, _ => -1 };
            if (field >= 0)
            {
                if (field > length - 4) throw new InvalidDataException("PAP embedded animation command is truncated.");
                fields.Add((position + field, position + 8));
            }
            position += length;
        }

        var references = new List<AnimationReference>();
        foreach (var (fieldOffset, baseOffset) in fields)
        {
            var relative = BinaryPrimitives.ReadInt32LittleEndian(timeline[fieldOffset..]);
            if (relative == 0) continue;
            var absolute = (long)baseOffset + relative;
            if (relative < 0 || absolute < position || absolute >= size)
                throw new InvalidDataException("PAP embedded animation command has an invalid name offset.");
            var bytes = timeline.Slice((int)absolute, size - (int)absolute);
            var end = bytes.IndexOf((byte)0);
            if (end < 0)
                throw new InvalidDataException("PAP embedded animation command names an unterminated string.");
            references.Add(new(fieldOffset, baseOffset, Encoding.UTF8.GetString(bytes[..end])));
        }
        return references;
    }

    private static byte[] RewriteTimeline(ReadOnlySpan<byte> timeline, IReadOnlyDictionary<string, string> replacements)
    {
        var references = ReadReferences(timeline);
        var changed = references.Where(reference => replacements.ContainsKey(reference.Name)).ToArray();
        if (changed.Length == 0) return timeline.ToArray();

        // Append strings instead of shifting the original string table:
        // unrelated commands can share a pointer with the old name, and
        // their relocations (including unknown commands) must remain intact.
        var output = new List<byte>(timeline.ToArray());
        var added = new Dictionary<string, int>(StringComparer.Ordinal);
        var relocations = new List<(int Field, int Relative)>();
        foreach (var reference in changed)
        {
            var target = replacements[reference.Name];
            if (!added.TryGetValue(target, out var absolute))
            {
                absolute = output.Count;
                output.AddRange(Encoding.UTF8.GetBytes(target));
                output.Add(0);
                added.Add(target, absolute);
            }
            relocations.Add((reference.FieldOffset, checked(absolute - reference.BaseOffset)));
        }
        var result = output.ToArray();
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(4, 4), result.Length);
        foreach (var (field, relative) in relocations)
            BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(field, 4), relative);
        // Verify every actual reference after rebasing; unrelated facial or
        // external animations must still resolve to their original names.
        var expected = references.Select(reference => replacements.TryGetValue(reference.Name, out var target) ? target : reference.Name);
        if (!ReadReferences(result).Select(reference => reference.Name).SequenceEqual(expected, StringComparer.Ordinal))
            throw new InvalidDataException("Rewritten PAP embedded timeline no longer resolves its expected animation names.");
        return result;
    }
}
