using System.Text.Json.Nodes;

namespace RavaFit.Core.Animation;

/// <summary>Keep an edited animation's redirects in exactly the same mod option as its original clip.
/// Startup always uses the corresponding loop pose, never an entire second copy of the loop.</summary>
public sealed class AnimationEditPlan
{
    public sealed record Family(string Id, string FallbackName, IReadOnlyList<string> GamePaths);
    public sealed record Mapping(string GamePath, string SourceReference, bool GameFile);
    public sealed record Edit(int ContainerIndex, JsonObject Container, string TargetPath, Mapping Source,
        int? SourceContainerIndex, bool Startup);

    private sealed record Container(int Index, JsonObject Node, IReadOnlyDictionary<string, Mapping> Mappings);

    private static string Stem(string path)
    {
        var normalized = AnimationPathPlan.RewriteRace(path, "0101");
        foreach (var phase in new[] { "_start.pap", "_loop.pap", "_end.pap", "_stop.pap" })
            if (normalized.EndsWith(phase, StringComparison.Ordinal)) return normalized[..^phase.Length];
        return normalized[..^4];
    }

    public static IReadOnlyList<Family> Families(IEnumerable<string> paths)
        => paths.Select(AnimationPathPlan.Normalize).Where(path => AnimationPathPlan.RaceCode(path) is not null)
            .Distinct(StringComparer.OrdinalIgnoreCase).GroupBy(Stem, StringComparer.OrdinalIgnoreCase)
            .Select(group => new Family(group.Key, FriendlyFallback(group.Key), group.Order(StringComparer.Ordinal).ToArray()))
            .OrderBy(family => family.FallbackName, StringComparer.CurrentCultureIgnoreCase).ToArray();

    private static string FriendlyFallback(string stem)
    {
        var title = Path.GetFileName(stem).Replace('_', ' ');
        return System.Globalization.CultureInfo.CurrentCulture.TextInfo.ToTitleCase(title);
    }

    public static bool IsLoop(string path) => AnimationPathPlan.Normalize(path).EndsWith("_loop.pap", StringComparison.Ordinal);
    public static bool IsStartup(string path) => AnimationPathPlan.Normalize(path).EndsWith("_start.pap", StringComparison.Ordinal);
    public static string? StartupOf(string path)
    {
        path = AnimationPathPlan.Normalize(path);
        return IsLoop(path) ? path[..^"_loop.pap".Length] + "_start.pap" : null;
    }

    private static string LoopOf(string path) => path[..^"_start.pap".Length] + "_loop.pap";

    public static IReadOnlyList<Edit> Build(JsonObject root, IReadOnlyCollection<string> gamePaths, bool removeStartup, bool physics,
        Func<string, bool> exists, bool seamlessLoop = false)
    {
        var selected = gamePaths.Select(AnimationPathPlan.Normalize).ToHashSet(StringComparer.OrdinalIgnoreCase);
        if (selected.Count == 0 || selected.Any(path => AnimationPathPlan.RaceCode(path) is null))
            throw new InvalidDataException("Choose an animation from the selected mod.");
        var containers = Enumerate(root);
        var known = containers.SelectMany(c => c.Mappings.Keys).ToHashSet(StringComparer.OrdinalIgnoreCase);
        if (!selected.IsSubsetOf(known)) throw new InvalidDataException("The selected animation has changed. Please select it again.");
        var defaultNode = Find(root, "DefaultData") as JsonObject;
        var defaults = containers.FirstOrDefault(c => ReferenceEquals(c.Node, defaultNode));
        var edits = new List<Edit>();

        foreach (var container in containers)
        {
            foreach (var mapping in container.Mappings.Values.Where(m => selected.Contains(m.GamePath)))
            {
                if ((physics && !(removeStartup && IsStartup(mapping.GamePath))
                    && AnimationPathPlan.PathRole(mapping.GamePath) != "upper")
                    || (seamlessLoop && IsLoop(mapping.GamePath)))
                    edits.Add(new(container.Index, container.Node, mapping.GamePath, mapping, container.Index, false));

                if (!removeStartup || !IsStartup(mapping.GamePath)) continue;
                // A start can be in Default Data while the selected loop is in an option.
                // If neither this option nor Default Data provides the loop, the actual
                // game loop is the fallback while no loop option is active.
                var loopPath = LoopOf(mapping.GamePath);
                if (FindLocal(loopPath, out var loop, out var sourceContainer))
                    AddStartup(mapping.GamePath, loop, sourceContainer);
                else if (exists(loopPath))
                    AddStartup(mapping.GamePath, new(loopPath, loopPath, true), null);
                else
                    throw new InvalidDataException("This animation's matching repeating motion could not be found. Startup was not removed.");
            }
            if (!removeStartup) continue;
            // Add a short intro override alongside every selected loop variant, including
            // loop-only mods for games where the original startup is still being played.
            foreach (var mapping in container.Mappings.Values.Where(m => selected.Contains(m.GamePath) && IsLoop(m.GamePath)))
            {
                var start = StartupOf(mapping.GamePath)!;
                if (exists(start)) AddStartup(start, mapping, container.Index);
            }

            bool FindLocal(string path, out Mapping mapping, out int? sourceIndex)
            {
                if (container.Mappings.TryGetValue(path, out var own))
                {
                    mapping = own; sourceIndex = container.Index; return true;
                }
                if (defaults is not null && !ReferenceEquals(defaults, container)
                    && defaults.Mappings.TryGetValue(path, out var fallback))
                {
                    mapping = fallback; sourceIndex = defaults.Index; return true;
                }
                mapping = null!; sourceIndex = null; return false;
            }

            void AddStartup(string path, Mapping loop, int? sourceIndex)
            {
                if (!exists(path))
                    throw new InvalidDataException("The original startup is not available for this animation.");
                var previous = edits.FirstOrDefault(edit => edit.Startup && edit.ContainerIndex == container.Index && edit.TargetPath == path);
                if (previous is not null)
                {
                    if (previous.Source != loop || previous.SourceContainerIndex != sourceIndex)
                        throw new InvalidDataException("The selected animation has competing startup replacements.");
                    return;
                }
                edits.Add(new(container.Index, container.Node, path, loop, sourceIndex, true));
            }
        }
        if (removeStartup && !edits.Any(edit => edit.Startup))
            throw new InvalidDataException("This animation does not have a startup to remove.");
        if (seamlessLoop && !edits.Any(edit => !edit.Startup && IsLoop(edit.TargetPath)))
            throw new InvalidDataException("Port this animation to a repeating emote first, then smooth its loop.");
        if (edits.Count == 0) throw new InvalidDataException("There are no editable animation files in this selection.");
        return edits.OrderBy(edit => edit.Startup).ThenBy(edit => edit.ContainerIndex).ThenBy(edit => edit.TargetPath, StringComparer.Ordinal).ToArray();
    }

    /// <summary>Failures are independent between unrelated option/race variants.
    /// A chosen startup and its actual corresponding loop in the same or
    /// default option are a dependency pair; a blocked half leaves both
    /// original. Return the transitive blocked set, never mutate redirects.</summary>
    public static HashSet<Edit> FailedDependencies(IReadOnlyList<Edit> plan, IEnumerable<Edit> failures)
    {
        var blocked = failures.ToHashSet();
        bool changed;
        do
        {
            changed = false;
            foreach (var startup in plan.Where(edit => edit.Startup && edit.SourceContainerIndex is not null))
            {
                var loop = plan.FirstOrDefault(edit => !edit.Startup
                    && edit.ContainerIndex == startup.SourceContainerIndex
                    && string.Equals(edit.TargetPath, startup.Source.GamePath, StringComparison.OrdinalIgnoreCase));
                if (loop is null) continue;
                if (blocked.Contains(loop)) changed |= blocked.Add(startup);
                if (blocked.Contains(startup)) changed |= blocked.Add(loop);
            }
        } while (changed);
        return blocked;
    }

    /// <summary>Exact local mod variants, independent of arbitrary active-option ordering.</summary>
    public static IReadOnlyList<Edit> EditableVariants(JsonObject root, string gamePath)
    {
        string path = AnimationPathPlan.Normalize(gamePath);
        return Enumerate(root).Where(c => c.Mappings.ContainsKey(path))
            .Select(c => new Edit(c.Index,c.Node,path,c.Mappings[path],c.Index,false))
            .Where(e => !e.Source.GameFile).ToArray();
    }

    /// <summary>Change only the intended redirect in its own option. Original file payloads remain untouched.</summary>
    public static void SetGenerated(Edit edit, string relative)
    {
        if (string.IsNullOrWhiteSpace(relative)) throw new ArgumentException("Generated animation path was empty.", nameof(relative));
        var filesProperty = edit.Container.FirstOrDefault(pair => pair.Key.Equals("Files", StringComparison.OrdinalIgnoreCase));
        var files = filesProperty.Value as JsonObject;
        if (files is null)
        {
            files = new JsonObject();
            edit.Container[string.IsNullOrWhiteSpace(filesProperty.Key) ? "Files" : filesProperty.Key] = files;
        }
        if (Find(edit.Container, "FileSwaps") is JsonObject swaps)
            foreach (var key in swaps.Select(pair => pair.Key).Where(key => AnimationPathPlan.Normalize(key) == edit.TargetPath).ToArray())
                swaps.Remove(key);
        foreach (var key in files.Select(pair => pair.Key).Where(key => AnimationPathPlan.Normalize(key) == edit.TargetPath).ToArray())
            files.Remove(key);
        files[edit.TargetPath] = relative;
    }

    private static List<Container> Enumerate(JsonObject root)
    {
        var result = new List<Container>();
        Visit(root);
        return result;

        void Visit(JsonNode node)
        {
            if (node is JsonArray array)
            {
                foreach (var child in array) if (child is not null) Visit(child);
                return;
            }
            if (node is not JsonObject obj) return;
            var mappings = new Dictionary<string, Mapping>(StringComparer.OrdinalIgnoreCase);
            foreach (var pair in obj)
            {
                var files = pair.Key.Equals("Files", StringComparison.OrdinalIgnoreCase);
                var swaps = pair.Key.Equals("FileSwaps", StringComparison.OrdinalIgnoreCase);
                if (!files && !swaps)
                {
                    if (pair.Value is not null) Visit(pair.Value);
                    continue;
                }
                if (pair.Value is not JsonObject map)
                    throw new InvalidDataException("The selected mod has invalid animation mappings.");
                foreach (var entry in map)
                {
                    var normalized = AnimationPathPlan.Normalize(entry.Key);
                    if (AnimationPathPlan.RaceCode(normalized) is null) continue;
                    if (entry.Value is not JsonValue val || !val.TryGetValue<string>(out var source) || string.IsNullOrWhiteSpace(source)
                        || !mappings.TryAdd(normalized, new Mapping(normalized, source, swaps)))
                        throw new InvalidDataException("The selected mod has conflicting animation mappings in one option.");
                }
            }
            if (mappings.Count > 0) result.Add(new(result.Count, obj, mappings));
        }
    }

    private static JsonNode? Find(JsonObject obj, string property)
        => obj.FirstOrDefault(pair => pair.Key.Equals(property, StringComparison.OrdinalIgnoreCase)).Value;
}
