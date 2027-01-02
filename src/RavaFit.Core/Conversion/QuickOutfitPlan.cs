using System.Text.RegularExpressions;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;

namespace RavaFit.Core.Conversion;

public sealed record WornModelSource(PenumbraModInfo Mod, string GroupKey, string OptionKey, string GroupName,
    string OptionName, ModelRedirect Model, string PhysicalPath, string Slot);

/// <summary>Only use resolved, active, on-disk model redirects; never guess from mod names.</summary>
public static partial class QuickOutfitPlan
{
    [GeneratedRegex(@"^chara/(?:equipment/e[0-9]{4}|accessory/a[0-9]{4})/model/c[0-9]{4}[ea][0-9]{4}_(?<slot>top|dwn|glv|sho|met|ear|nek|wrs|rir|ril)\.mdl$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex ModelPath();

    public static string? WornSlot(string path)
    {
        var match = ModelPath().Match(PenumbraV4Writer.NormalizeGamePath(path));
        if (!match.Success) return null;
        return match.Groups["slot"].Value.ToLowerInvariant() switch
        {
            "top" => BodySlots.Chest, "dwn" => BodySlots.Legs, "glv" => BodySlots.Hands, "sho" => BodySlots.Feet,
            "met" => "Head", "ear" => AccessoryModelSlots.Earrings, "nek" => AccessoryModelSlots.Necklace,
            "wrs" => AccessoryModelSlots.Wrists, "rir" => AccessoryModelSlots.RightRing, "ril" => AccessoryModelSlots.LeftRing,
            _ => null,
        };
    }

    public static bool IsBaseBody(string path)
        => PenumbraV4Writer.NormalizeGamePath(path).StartsWith("chara/equipment/e0000/", StringComparison.OrdinalIgnoreCase);

    public static WornModelSource? Resolve(PenumbraModInfo mod, PenumbraV4Document document,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>> activeSettings, string gamePath, string physicalPath)
    {
        var slot = WornSlot(gamePath);
        if (slot is null || IsBaseBody(gamePath) || !Path.IsPathRooted(physicalPath)) return null;
        var full = Path.GetFullPath(physicalPath);
        string ResolvePath(ModelRedirect redirect) => document.ResolvePhysicalPath(redirect);
        bool Matches(ModelRedirect redirect) => string.Equals(PenumbraV4Writer.NormalizeGamePath(redirect.GamePath),
            PenumbraV4Writer.NormalizeGamePath(gamePath), StringComparison.OrdinalIgnoreCase)
            && string.Equals(ResolvePath(redirect), full, StringComparison.OrdinalIgnoreCase);
        var matches = new List<(WornModelSource Source, int Priority)>();
        foreach (var group in document.Groups.Where(g => g.SupportsAppend))
        {
            var choices = activeSettings.FirstOrDefault(p => string.Equals(p.Key, group.StableKey, StringComparison.OrdinalIgnoreCase)
                || string.Equals(p.Key, group.Name, StringComparison.OrdinalIgnoreCase)).Value;
            if (choices is null) continue;
            foreach (var option in group.Options.Where(o => choices.Any(choice =>
                string.Equals(choice, o.StableKey, StringComparison.OrdinalIgnoreCase) || string.Equals(choice, o.Name, StringComparison.OrdinalIgnoreCase))))
            foreach (var redirect in document.GetOptionModelRedirects(group.StableKey, option.StableKey).Where(Matches))
                matches.Add((new WornModelSource(mod, group.StableKey, option.StableKey, group.Name,
                    option.Name, redirect, full, slot), PenumbraV4Document.ReadInt(group.Node, "Priority") ?? 0));
        }
        if (matches.Count > 0)
        {
            var best = matches.Where(x => x.Priority == matches.Max(x => x.Priority)).ToArray();
            return best.Length == 1 ? best[0].Source : null;
        }
        // DefaultData stays active regardless of selected body options.
        var defaults = document.GetDefaultModelRedirects().Where(Matches).ToArray();
        return defaults.Length == 1 ? new WornModelSource(mod, PenumbraV4Document.DefaultSourceGroupKey,
            PenumbraV4Document.DefaultSourceOptionKey, "Default outfit", "Original files", defaults[0], full, slot) : null;
    }

    public static BodyVariantInfo? Counterpart(BodyVariantInfo source, string targetBodyId,
        string raceCode, IEnumerable<BodyVariantInfo> choices)
    {
        if (source.BodyId is not ("rue" or "yab") || targetBodyId is not ("rue" or "yab")
            || source.BodyId == targetBodyId) return null;
        static string Key(BodyVariantInfo body) => string.Join("|", body.VariantId.Split('.').Last()
            .ToLowerInvariant().Split('-', StringSplitOptions.RemoveEmptyEntries)
            .Where(x => x is not ("rue" or "yab")).Order(StringComparer.Ordinal));
        var candidates = choices.Where(v => v.BodyId == targetBodyId &&
            v.Slot == source.Slot && CharacterRaceCatalog.BodySupports(v, raceCode) &&
            Key(v) == Key(source)).DistinctBy(v => (v.RBodyPath, v.VariantId)).ToArray();
        return candidates.Length == 1 ? candidates[0] : null;
    }
}
