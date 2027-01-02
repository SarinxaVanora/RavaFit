using System.Text.Json.Nodes;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;

namespace RavaFit.Core.Preview;

/// <summary>Resource overlay for the model explicitly chosen in Customise, not whatever option is currently worn.</summary>
public sealed class PreviewResourceContext
{
    private readonly PenumbraV4Document? _document;
    private readonly Dictionary<string, string> _live = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, (string Target, bool Swap)> _resources = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _allModPaths = new(StringComparer.OrdinalIgnoreCase);
    private PreviewResourceContext(PenumbraV4Document? document) => _document = document;

    public static PreviewResourceContext Create(PenumbraV4Document document, string groupKey, string optionKey,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? active)
    {
        var result = new PreviewResourceContext(document);
        var group = document.GetGroup(groupKey);
        var selected = document.GetOption(group, optionKey);
        if (PenumbraV4Document.FindProperty(document.Root, "DefaultData") is JsonObject defaults) result.Add(defaults, true);
        foreach (var other in document.Groups)
        {
            foreach (var option in other.Options) result.Add(option.Node, false);
            // A selected single option replaces that group's live choice; selected multi
            // keeps the other checked options. Required one-option groups always have
            // their authored resources available to a standalone model.
            if (ReferenceEquals(other, group) && other.Type.Equals("Single", StringComparison.OrdinalIgnoreCase)) continue;
            var options = ChosenOptions(other, active);
            foreach (var option in options)
                if (!ReferenceEquals(option, selected)) result.Add(option.Node, true);
        }
        result.Add(selected.Node, true);
        return result;
    }

    public static PreviewResourceContext FromActorResources(IReadOnlyDictionary<string, HashSet<string>> resources)
    {
        var result = new PreviewResourceContext(null);
        foreach (var (actual, aliases) in resources)
            foreach (var alias in aliases)
                result._live.TryAdd(Normalize(alias), actual);
        return result;
    }

    private static IEnumerable<V4OptionInfo> ChosenOptions(V4GroupInfo group,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? active)
    {
        if (!group.Type.Equals("Single", StringComparison.OrdinalIgnoreCase) &&
            !group.Type.Equals("Multi", StringComparison.OrdinalIgnoreCase)) yield break;
        if (group.Options.Count == 1 && group.Type.Equals("Single", StringComparison.OrdinalIgnoreCase))
        {
            yield return group.Options[0]; yield break;
        }
        var found = active is not null && active.TryGetValue(group.Name, out _);
        if (found)
        {
            foreach (var option in group.Options)
                if (active![group.Name].Any(name => name.Equals(option.Name, StringComparison.OrdinalIgnoreCase) ||
                                                   name.Equals(option.StableKey, StringComparison.OrdinalIgnoreCase)))
                    yield return option;
            yield break;
        }
        // Previewing an inactive mod: use its declared defaults, not another
        // arbitrarily selected option with a coincidentally identical basename.
        var setting = PenumbraV4Document.FindProperty(group.Node, "DefaultSettings");
        long mask = 0;
        if (setting is JsonValue raw)
        {
            if (!raw.TryGetValue<long>(out mask) && raw.TryGetValue<string>(out var value)) long.TryParse(value, out mask);
        }
        for (var i = 0; i < group.Options.Count; i++)
            if (group.Type.Equals("Single", StringComparison.OrdinalIgnoreCase) ? i == mask : i < 64 && (mask & (1L << i)) != 0)
                yield return group.Options[i];
    }

    private void Add(JsonObject node, bool active)
    {
        foreach (var (property, swap) in new[] { ("Files", false), ("FileSwaps", true) })
        {
            if (PenumbraV4Document.FindProperty(node, property) is not JsonObject files) continue;
            foreach (var (path, targetNode) in files)
            {
                if (targetNode is not JsonValue value || !value.TryGetValue<string>(out var target) || string.IsNullOrWhiteSpace(target)) continue;
                var normalized = Normalize(path);
                _allModPaths.Add(normalized);
                if (active) _resources[normalized] = (target, swap);
            }
        }
    }

    public bool IsActorSnapshot => _document is null;
    public bool IsMapped(string gamePath) => _resources.ContainsKey(Normalize(gamePath)) || _live.ContainsKey(Normalize(gamePath));
    public bool IsMentionedByMod(string gamePath) => _allModPaths.Contains(Normalize(gamePath));
    public IReadOnlyList<string> FindMapped(string filename) =>
        _resources.Keys.Concat(_live.Keys).Where(path => Path.GetFileName(path).Equals(filename, StringComparison.OrdinalIgnoreCase)).ToArray();

    public (string GamePath, string? Physical, bool Swapped) Resolve(string gamePath)
    {
        var current = Normalize(gamePath);
        if (_live.TryGetValue(current, out var actual))
            return Path.IsPathRooted(actual) ? (current, actual, false) : (Normalize(actual), null, true);
        var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        while (_resources.TryGetValue(current, out var redirect))
        {
            if (!visited.Add(current)) throw new InvalidDataException("Circular preview resource swap: " + current);
            if (!redirect.Swap)
                return (current, _document!.ResolvePhysicalPath(new ModelRedirect(current, redirect.Target, false)), visited.Count > 1);
            current = Normalize(redirect.Target);
        }
        return (current, null, visited.Count > 0);
    }

    public static string Normalize(string path) => path.Trim().Trim('\0').Replace('\\', '/').TrimStart('/').ToLowerInvariant();
}
