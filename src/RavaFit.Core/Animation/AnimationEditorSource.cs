using System.Text.Json.Nodes;

namespace RavaFit.Core.Animation;

/// <summary>Editing is not porting. An installed mod can map one authored
/// skeleton's PAP into several race-specific or shared game paths, which may
/// not have corresponding standalone game files. Preserve its authored header
/// and exact mod mapping; resolve the actual rig from the header/bindings.</summary>
public static class AnimationEditorSource
{
    public sealed record Identity(string GamePath, string MappedRaceCode, PapTargetHeader AuthoredHeader);

    public static Identity Read(string gamePath, ReadOnlySpan<byte> pap)
    {
        var normalized = AnimationPathPlan.Normalize(gamePath);
        var mappedRaceCode = AnimationPathPlan.RaceCode(normalized)
            ?? throw new InvalidDataException("This file is not a supported player animation.");
        return new(normalized, mappedRaceCode, PapTargetHeader.Read(pap));
    }

    /// <summary>Only actual player PAP redirections qualify a mod as an
    /// animation mod; arbitrary file names or SFX/gear-only assets do not.</summary>
    public static IReadOnlyList<string> MappedPlayerAnimations(JsonNode root, bool localFilesOnly = false)
    {
        var result = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        Visit(root);
        return result.Order(StringComparer.OrdinalIgnoreCase).ToArray();

        void Visit(JsonNode node)
        {
            if (node is JsonArray array)
            {
                foreach (var child in array)
                    if (child is not null) Visit(child);
                return;
            }
            if (node is not JsonObject obj) return;
            foreach (var (key, value) in obj)
            {
                bool files=key.Equals("Files", StringComparison.OrdinalIgnoreCase);
                bool swaps=key.Equals("FileSwaps", StringComparison.OrdinalIgnoreCase);
                if ((files || swaps) && value is JsonObject mappings)

                {
                    if (swaps && localFilesOnly) continue;
                    foreach (var (path, target) in mappings)
                        if (AnimationPathPlan.RaceCode(path) is not null && target is JsonValue text
                            && text.TryGetValue<string>(out var reference) && !string.IsNullOrWhiteSpace(reference))
                            result.Add(AnimationPathPlan.Normalize(path));
                }
                else if (value is not null)
                    Visit(value);
            }
        }
    }
}
