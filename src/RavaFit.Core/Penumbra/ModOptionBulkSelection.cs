using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

/// <summary>Selection operates on the exact filtered rows, never on a hidden list.</summary>
public static class ModOptionBulkSelection
{
    public static string Key(string group, string option) => $"{group}\u001f{option}";
    public static string Key(ModOptionCleanupCandidate candidate) => Key(candidate.GroupKey, candidate.OptionKey);

    public static IReadOnlyList<ModOptionCleanupCandidate> Filter(
        IEnumerable<ModOptionCleanupCandidate> candidates, Func<ModOptionCleanupCandidate, bool> eligibility,
        string search, string family = "")
    {
        search = search.Trim();
        family = family.Trim();
        // Whole words/phrases: "Small" does not match "Smaller"; "Rue" does not match "RueXB".
        var match = family.Length == 0 ? null : new Regex(
            @"(?<![\p{L}\p{N}])" + Regex.Escape(family) + @"(?![\p{L}\p{N}])",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        return candidates.Where(c => eligibility(c)
            && (search.Length == 0 || c.GroupName.Contains(search, StringComparison.OrdinalIgnoreCase)
                                   || c.OptionName.Contains(search, StringComparison.OrdinalIgnoreCase))
            && (match is null || match.IsMatch(c.GroupName) || match.IsMatch(c.OptionName)))
            .ToArray();
    }

    public static void RestrictToVisible(HashSet<string> selected, IEnumerable<ModOptionCleanupCandidate> visible)
        => selected.IntersectWith(visible.Select(Key));

    public static void SelectAllVisible(HashSet<string> selected, IEnumerable<ModOptionCleanupCandidate> visible)
    {
        var keys = visible.Select(Key).ToArray();
        selected.IntersectWith(keys);
        selected.UnionWith(keys);
    }
}
