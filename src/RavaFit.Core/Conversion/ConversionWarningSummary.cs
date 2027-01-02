using System.Text.Json;
using System.Text.RegularExpressions;

namespace RavaFit.Core.Conversion;

/// <summary>Keep diagnostic measurements in the log; communicate only what a player can act on.</summary>
public static class ConversionWarningSummary
{
    public static IReadOnlyList<string> Describe(JsonElement result)
    {
        var raw = result.TryGetProperty("warnings", out var warnings) && warnings.ValueKind == JsonValueKind.Array
            ? warnings.EnumerateArray().Where(w => w.ValueKind == JsonValueKind.String)
                .Select(w => w.GetString()!).Where(w => !string.IsNullOrWhiteSpace(w)).ToArray()
            : Array.Empty<string>();
        var slot = result.TryGetProperty("model_slot", out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() : null;
        var label = slot switch
        {
            "Chest" => "top", "Legs" => "legwear", "Hands" => "gloves", "Feet" => "footwear",
            "Head" => "headwear", _ => "outfit",
        };
        var messages = new List<string>();
        if (result.TryGetProperty("quality_qualified", out var quality) && quality.ValueKind == JsonValueKind.False)
            messages.Add($"The {label} is a preview and did not pass all fit checks. Check it carefully in game.");
        static bool IsContact(string warning) => warning.Contains("clearance contacts", StringComparison.OrdinalIgnoreCase)
            || warning.Contains("clearance warning", StringComparison.OrdinalIgnoreCase);
        // Both geometric and serialized-native checks describe the same potential issue.
        // Suppress purely rounded-zero reports in the player UI, not the diagnostics.
        var contact = raw.Any(w => IsContact(w) && !Regex.IsMatch(w,
            @"0\.00% exterior affected area, 0\.00 mm p95 / 0\.00 mm maximum", RegexOptions.IgnoreCase));
        if (contact) messages.Add($"Minor potential clipping in the {label}. Check the fit in game.");
        if (raw.Any(w => !IsContact(w)))
            messages.Add("Some conversion details need review. See the Dalamud log for details.");
        return messages;
    }
}
