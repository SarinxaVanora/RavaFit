using System.Text.Json.Nodes;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

public sealed record ModOptionRemovalRow(string Group, string Option, bool Dependent);
public sealed record ModOptionRemovalPreview(string MetadataHash, IReadOnlyList<ModOptionRemovalRow> Rows, int RemovedGroups);

/// <summary>Builds the exact removal plan on a private document. Keeps surviving OR alternatives.</summary>
public static class ModOptionRemovalPlan
{
    public static ModOptionRemovalPreview Apply(PenumbraV4Document document, IReadOnlyList<ModOptionCleanupSelection> selections, string metadataHash)
    {
        var requested = selections.Select(s => ModOptionBulkSelection.Key(s.GroupKey,s.OptionKey)).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var rows = new List<ModOptionRemovalRow>();
        var removedIds = new HashSet<Guid>();
        var removedGroups = 0;
        var groupArray = PenumbraV4Document.FindProperty(document.Root, "Groups") as JsonArray
            ?? throw new InvalidDataException("Penumbra V4 metadata has no Groups array.");
        var alive = document.Groups.ToDictionary(g => g.Node, g => g.Options.ToList());
        var matched = document.Groups.SelectMany(g => g.Options.Select(o => ModOptionBulkSelection.Key(g.StableKey,o.StableKey)))
            .Where(requested.Contains).ToArray();
        if (matched.Length != requested.Count || matched.Distinct(StringComparer.OrdinalIgnoreCase).Count() != requested.Count || requested.Count == 0)
            throw new InvalidOperationException("The selected options have changed or are ambiguous. Refresh the mod and try again.");

        void Remove(V4GroupInfo group, V4OptionInfo option, bool dependent)
        {
            alive[group.Node].Remove(option);
            rows.Add(new(group.Name, option.Name, dependent));
            if (option.Id is { } id) removedIds.Add(id);
        }

        foreach (var group in document.Groups)
            foreach (var option in group.Options)
                if (requested.Contains(ModOptionBulkSelection.Key(group.StableKey,option.StableKey)))
                    Remove(group,option,false);

        bool changed;
        do
        {
            changed = false;
            foreach (var group in document.Groups)
            {
                var remaining = alive[group.Node];
                if (remaining.Count == 0) continue;
                if (RewriteCondition(group.Node, removedIds))
                {
                    foreach (var option in remaining.ToArray()) Remove(group,option,true);
                    changed = true;
                    continue;
                }
                foreach (var option in remaining.ToArray())
                    if (RewriteCondition(option.Node, removedIds))
                    {
                        Remove(group,option,true);
                        changed = true;
                    }
            }
        } while (changed);
        foreach (var group in document.Groups)
        {
            var remaining = alive[group.Node];
            if (remaining.Count == group.Options.Count) continue;
            if (remaining.Count == 0)
            {
                groupArray.Remove(group.Node);
                removedGroups++;
                continue;
            }
            var optionArray = PenumbraV4Document.FindProperty(group.Node,"Options") as JsonArray
                ?? throw new InvalidDataException("Option group has no options array.");
            // Use original indices for both default selection and data removal.
            var survivingIndices = Enumerable.Range(0,group.Options.Count).Where(i => remaining.Contains(group.Options[i])).ToArray();
            var defaultName = PenumbraV4Document.FindPropertyName(group.Node,"DefaultSettings");
            if (defaultName is not null)
            {
                var old = group.Node[defaultName];
                if (string.Equals(group.Type,"Multi",StringComparison.OrdinalIgnoreCase))
                {
                    if (group.Options.Count > 64) throw new InvalidDataException("Cannot safely remap more than 64 multi-choice options.");
                    ulong.TryParse(old?.ToString(),out var bits);
                    ulong mapped = 0;
                    for (var i=0;i<survivingIndices.Length;i++) if ((bits & (1UL << survivingIndices[i])) != 0) mapped |= 1UL << i;
                    group.Node[defaultName] = JsonValue.Create(mapped);
                }
                else
                {
                    int.TryParse(old?.ToString(),out var index);
                    var mapped = Array.IndexOf(survivingIndices,index);
                    if (mapped < 0) mapped = Math.Clamp(survivingIndices.Count(i=>i<index),0,survivingIndices.Length-1);
                    group.Node[defaultName] = JsonValue.Create(mapped);
                }
            }
            foreach (var option in group.Options.Where(o=>!remaining.Contains(o))) optionArray.Remove(option.Node);
        }
        return new(metadataHash,rows,removedGroups);
    }

    private static bool RewriteCondition(JsonObject owner, IReadOnlySet<Guid> removed)
    {
        var key = PenumbraV4Document.FindPropertyName(owner,"Condition");
        if (key is null || owner[key] is not JsonObject condition || !ReferencesRemoved(condition,removed)) return false;
        var rewritten = Prune(condition,removed);
        if (rewritten is null) return true;
        owner[key] = rewritten;
        return false;
    }

    // Null means impossible; unknown operators with removed references are rejected, not guessed.
    private static JsonObject? Prune(JsonObject node,IReadOnlySet<Guid> removed)
    {
        if (!ReferencesRemoved(node,removed)) return (JsonObject)node.DeepClone();
        var type = PenumbraV4Document.FindProperty(node,"Type")?.ToString();
        if (string.Equals(type,"Setting",StringComparison.OrdinalIgnoreCase) &&
            Guid.TryParse(PenumbraV4Document.FindProperty(node,"Setting")?.ToString(),out var id) && removed.Contains(id))
            return null;
        if ((type == "And" || type == "Or") && PenumbraV4Document.FindProperty(node,"Conditions") is JsonArray children &&
            children.All(c=>c is JsonObject))
        {
            var next = children.Cast<JsonObject>().Select(c=>Prune(c,removed)).ToArray();
            if ((type == "And" && next.Any(c=>c is null)) || next.All(c=>c is null)) return null;
            var clone = (JsonObject)node.DeepClone();
            clone[PenumbraV4Document.FindPropertyName(clone,"Conditions")!] = new JsonArray(next.Where(c=>c is not null).ToArray());
            return clone;
        }
        throw new InvalidDataException("This mod has an unsupported dependency on a selected option. No changes were made.");
    }

    private static bool ReferencesRemoved(JsonNode? node,IReadOnlySet<Guid> removed)
        => node switch
        {
            JsonObject obj => obj.Any(p => (p.Key.Equals("Setting",StringComparison.OrdinalIgnoreCase)
                && Guid.TryParse(p.Value?.ToString(),out var id) && removed.Contains(id)) || ReferencesRemoved(p.Value,removed)),
            JsonArray arr => arr.Any(c=>ReferencesRemoved(c,removed)),
            _ => false
        };
}
