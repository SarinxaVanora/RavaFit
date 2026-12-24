using RavaFit.Core.Models;

namespace RavaFit.Core.Customise;

public sealed record AccessorySplitPart(int PartIndex, bool AuthoredSubmesh, string Material);

/// <summary>Rules shared by the accessory picker and the split transaction.</summary>
public static class AccessorySplitPlan
{
    public static string? TargetPath(string sourceGamePath, ushort setId, string targetSlot)
    {
        var source = Normalize(sourceGamePath);
        var race = RaceCode(source);
        if (race is null || setId == 0 || !AccessoryModelSlots.All.Contains(targetSlot)) return null;
        var target = $"chara/accessory/a{setId:D4}/model/c{race}a{setId:D4}_{AccessoryModelSlots.Suffix(targetSlot)}.mdl";
        return IsDistinctTarget(source, target) ? target : null;
    }

    public static bool IsDistinctTarget(string sourceGamePath, string targetGamePath)
    {
        var source = Normalize(sourceGamePath);
        var target = Normalize(targetGamePath);
        var slot = AccessoryModelSlots.FromGamePath(target);
        var race = RaceCode(source);
        return slot is not null && race is not null && RaceCode(target) == race
            && !string.Equals(source, target, StringComparison.OrdinalIgnoreCase)
            && AccessoryModelSlots.FromGamePath(source) != slot;
    }

    public static bool CanPartition(IReadOnlyCollection<AccessorySplitPart> parts)
        => parts.Count >= 2 && parts.All(part => part.AuthoredSubmesh)
            && parts.Select(part => part.PartIndex).Distinct().Count() == parts.Count
            && parts.Any(CanMove);

    public static bool CanMove(AccessorySplitPart part)
        => part.AuthoredSubmesh && !string.IsNullOrWhiteSpace(part.Material)
            && part.Material.Trim().EndsWith(".mtrl", StringComparison.OrdinalIgnoreCase);

    public static bool CanSplit(IReadOnlyCollection<AccessorySplitPart> parts, IReadOnlyCollection<int> selected)
        => CanPartition(parts) && selected.Count > 0 && selected.Count < parts.Count
            && selected.Distinct().Count() == selected.Count
            && selected.All(index => parts.Any(part => part.PartIndex == index && CanMove(part)));

    public static string Normalize(string path) => path.Replace('\\', '/').TrimStart('/').ToLowerInvariant();

    private static string? RaceCode(string path)
    {
        var name = Path.GetFileName(path);
        return name.Length >= 5 && name[0] == 'c' && CharacterRaceCatalog.FromCode(name.Substring(1, 4)) is { } race
            ? race.Code : null;
    }
}
