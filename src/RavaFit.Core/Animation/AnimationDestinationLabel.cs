namespace RavaFit.Core.Animation;

/// <summary>The destination's identity is distinct from the source mod's old name and description.</summary>
public static class AnimationDestinationLabel
{
    public static string? ExplicitName(string? selectedName, IEnumerable<string>? paths)
    {
        if (!string.IsNullOrWhiteSpace(selectedName))
            return string.Join(" ", selectedName.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        if (paths is null) return null;
        var names = paths.Select(AnimationPathPlan.Normalize).Select(Path.GetFileNameWithoutExtension)
            .Where(name => !string.IsNullOrWhiteSpace(name)).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        return names.Length == 0 ? null : names.Length <= 3 ? string.Join(", ", names)
            : string.Join(", ", names.Take(3)) + $" + {names.Length - 3} more";
    }

    public static string Suffix(string? name)
        => string.IsNullOrWhiteSpace(name) ? string.Empty : $" - Replaces {name.Trim()}";

    public static string Describe(string? name, IEnumerable<string> destinations)
    {
        var paths = destinations.Select(AnimationPathPlan.Normalize).Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase).ToArray();
        var target = string.IsNullOrWhiteSpace(name) ? "Original animation (resolved game destinations)" : name.Trim();
        return $"Actual replacement: {target}.\nGame animation paths:\n" + string.Join("\n", paths);
    }

    public static string WithOriginalDescription(string? original, string provenance, string destination)
        => string.IsNullOrWhiteSpace(original)
            ? $"{destination}\n\n{provenance}"
            : $"{destination}\n\n{provenance}\n\nOriginal mod description (its previous replacement may differ):\n{original.Trim()}";
}
