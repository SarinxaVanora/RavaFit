using System.Buffers.Binary;
using System.Text;
using RavaFit.Core.Models;

namespace RavaFit.Core.Animation;

/// <summary>Validated human PAP metadata. The model ID names the source/target skeleton,
/// and the info records name what the game looks up, independently from the HKX track data.</summary>
public sealed class PapTargetHeader
{
    private const uint Magic = 0x20706170;
    private const int RecordSize = 40;
    private const int MinimumHeader = 26;
    private readonly byte[] _header;
    private readonly int _infoOffset;
    public string RaceCode { get; }
    public int AnimationCount { get; }
    public byte Variant => _header[13];
    public IReadOnlyList<string> Names { get; }
    public IReadOnlyList<short> HavokIndices { get; }

    private PapTargetHeader(byte[] header, int infoOffset, int count, string raceCode)
    {
        _header = header;
        _infoOffset = infoOffset;
        AnimationCount = count;
        RaceCode = raceCode;
        var names = new List<string>(count);
        var indices = new List<short>(count);
        for (var i = 0; i < count; i++)
        {
            var row = header.AsSpan(infoOffset + i * RecordSize, RecordSize);
            var end = row[..32].IndexOf((byte)0);
            var name = Encoding.UTF8.GetString(end < 0 ? row[..32] : row[..end]);
            if (string.IsNullOrWhiteSpace(name)) throw new InvalidDataException("PAP has an empty animation lookup name.");
            names.Add(name);
            var havokIndex = BinaryPrimitives.ReadInt16LittleEndian(row[34..36]);
            if (havokIndex < 0) throw new InvalidDataException("PAP has a negative Havok animation index.");
            indices.Add(havokIndex);
        }
        if (names.Distinct(StringComparer.Ordinal).Count() != names.Count)
            throw new InvalidDataException("PAP contains duplicate animation lookup names.");
        Names = names;
        HavokIndices = indices;
    }

    public static PapTargetHeader Read(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < MinimumHeader || BinaryPrimitives.ReadUInt32LittleEndian(bytes) != Magic || bytes[12] != 0)
            throw new InvalidDataException("Expected a human PAP with a valid magic and skeleton type.");
        var count = BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..]);
        var raceCode = BinaryPrimitives.ReadUInt16LittleEndian(bytes[10..]).ToString("D4");
        var info = BinaryPrimitives.ReadInt32LittleEndian(bytes[14..]);
        var hkx = BinaryPrimitives.ReadInt32LittleEndian(bytes[18..]);
        var footer = BinaryPrimitives.ReadInt32LittleEndian(bytes[22..]);
        if (CharacterRaceCatalog.FromCode(raceCode) is null || count == 0 || count > 256
            || info < MinimumHeader || hkx < info || (long)info + count * RecordSize > hkx
            || hkx >= bytes.Length || footer <= hkx || footer > bytes.Length)
            throw new InvalidDataException("PAP has an unsupported player skeleton, invalid info table, or invalid payload offsets.");
        return new PapTargetHeader(bytes[..hkx].ToArray(), info, count, raceCode);
    }

    /// <summary>
    /// Keep source HKX indices and authored TMB sequence. Stamp target actor and the exact lookup
    /// names/types/face flags from the destination game's PAP. A multi-entry replacement must
    /// be demonstrably one-to-one in its existing sequence; never guess which motion replaces which.
    /// </summary>
    public void ValidateSelectedTarget(PapTargetHeader destination, string selectedRace)
    {
        if (destination.RaceCode != selectedRace)
            throw new InvalidDataException($"Target PAP uses skeleton c{destination.RaceCode}, not the selected c{selectedRace}. A shared-race animation cannot be safely overwritten for only the selected character.");
        if (AnimationCount != destination.AnimationCount)
            throw new InvalidDataException($"Source PAP has {AnimationCount} entries but the exact target PAP has {destination.AnimationCount}. Matching animation entries are required.");
        if (AnimationCount > 1 && !Names.SequenceEqual(destination.Names, StringComparer.Ordinal))
            throw new InvalidDataException("Multi-entry source and target PAPs have different lookup names/order. RavaFit will not guess which animation each target entry should replace.");
    }

    /// <summary>Apply the target lookup and rebase the embedded timeline's
    /// matching local animation-name references as one operation. Rewriting
    /// just the info table makes the original C009 command unplayable.</summary>
    public byte[] ApplySelectedTargetAndTimeline(ReadOnlySpan<byte> pap, PapTargetHeader destination, string selectedRace)
    {
        ValidateSelectedTarget(destination, selectedRace);
        if (pap.Length < MinimumHeader)
            throw new InvalidDataException("Source PAP buffer is truncated.");
        var hkxOffset = BinaryPrimitives.ReadInt32LittleEndian(pap[18..]);
        var footerOffset = BinaryPrimitives.ReadInt32LittleEndian(pap[22..]);
        if (hkxOffset != _header.Length || footerOffset <= hkxOffset || footerOffset > pap.Length)
            throw new InvalidDataException("Rebuilt PAP has invalid Havok/timeline offsets.");

        var footer = PapTimelineBinding.RewriteFooter(pap[footerOffset..], Names, destination.Names);
        var result = new byte[checked(footerOffset + footer.Length)];
        pap[..footerOffset].CopyTo(result);
        footer.CopyTo(result.AsSpan(footerOffset));
        ApplySelectedTarget(result.AsSpan(0, hkxOffset), destination, selectedRace);
        return result;
    }

    public void ApplySelectedTarget(Span<byte> sourceHeader, PapTargetHeader destination, string selectedRace)
    {
        ValidateSelectedTarget(destination, selectedRace);
        if (sourceHeader.Length < _header.Length)
            throw new InvalidDataException("Source PAP header buffer is truncated.");
        destination._header.AsSpan(10, 4).CopyTo(sourceHeader[10..14]);
        for (var i = 0; i < AnimationCount; i++)
        {
            var targetRow = destination._header.AsSpan(destination._infoOffset + i * RecordSize, RecordSize);
            var sourceRow = sourceHeader.Slice(_infoOffset + i * RecordSize, RecordSize);
            targetRow[..34].CopyTo(sourceRow[..34]);       // name and motion type
            targetRow[36..].CopyTo(sourceRow[36..]);       // face flag
            // 34..36 is intentionally the original source HKX animation index.
        }
    }
}
