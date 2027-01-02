using System.Text.Json.Nodes;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

public sealed record WeightCorrectionRedirect(string GroupKey, string OptionKey, string GamePath,
    string OriginalRelativePath, string CorrectedRelativePath);
public sealed record WeightCorrectionOption(string GroupName, string OptionName, Guid OptionId, string BackupPath);

public sealed partial class PenumbraV4Writer
{
    public async Task<WeightCorrectionOption> AppendWeightCorrectionAsync(string metaPath,
        IReadOnlyList<WeightCorrectionRedirect> redirects, CancellationToken token = default, bool contactCorrected = false)
    {
        if (redirects.Count == 0) throw new InvalidOperationException("No corrected models to save.");
        metaPath = Path.GetFullPath(metaPath);
        var original = await File.ReadAllBytesAsync(metaPath, token).ConfigureAwait(false);
        var document = PenumbraV4Document.Load(metaPath);
        var groups = document.Root["Groups"] as JsonArray;
        if (groups is null) { groups = new JsonArray(); document.Root["Groups"] = groups; }
        var files = new JsonObject();
        var conditions = new List<JsonNode?>();
        foreach (var redirect in redirects)
        {
            var source = document.GetGroup(redirect.GroupKey);
            var option = document.GetOption(source, redirect.OptionKey);
            var path = NormalizeGamePath(redirect.GamePath);
            if (!path.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase) || files.ContainsKey(path))
                throw new InvalidDataException("The corrected model selection is ambiguous.");
            var originalMapping = document.GetOptionModelRedirects(source.StableKey, redirect.OptionKey)
                .SingleOrDefault(m => string.Equals(NormalizeGamePath(m.GamePath), path, StringComparison.OrdinalIgnoreCase)
                    && string.Equals(NormalizeGamePath(m.RelativePath), NormalizeGamePath(redirect.OriginalRelativePath), StringComparison.OrdinalIgnoreCase));
            if (originalMapping is null) throw new InvalidOperationException("The original outfit option changed during weight correction. Try again.");
            // An overlay is safe only while its exact source variant is selected.
            // Default files have no option selection condition.
            if (redirect.OptionKey != PenumbraV4Document.DefaultSourceOptionKey)
            {
                var sourceId = option.Id ?? throw new InvalidOperationException("The source option has no stable identity.");
                conditions.Add(SettingCondition(sourceId));
                conditions.Add(source.Node["Condition"]);
                conditions.Add(option.Node["Condition"]);
            }
            else
            {
                // A default-data model is live only while a competing option
                // has not replaced that game path.
                foreach (var competingGroup in document.Groups)
                foreach (var competing in competingGroup.Options)
                {
                    var overrides = document.GetOptionModelRedirects(competingGroup.StableKey, competing.StableKey)
                        .Any(m => string.Equals(NormalizeGamePath(m.GamePath), path, StringComparison.OrdinalIgnoreCase));
                    if (!overrides) continue;
                    if (competing.Id is not Guid competingId)
                        throw new InvalidOperationException("Cannot scope a default-model correction against an unidentified option.");
                    conditions.Add(new JsonObject { ["Type"] = "Not", ["Condition"] = SettingCondition(competingId) });
                }
            }
            files[path] = NormalizeRelativePath(redirect.CorrectedRelativePath);
        }
        var page = GetOrCreateRacePage(document, groups, "Quick Outfit Tools");
        var groupName = UniqueGroupName(groups, contactCorrected ? "Corrected outfit fit" : "Corrected outfit weights");
        var max = groups.OfType<JsonObject>().Select(g => ReadInt(g, "Priority") ?? 0).DefaultIfEmpty(0).Max();
        var id = Guid.NewGuid();
        var on = new JsonObject
        {
            ["Id"] = id.ToString("D"), ["Name"] = "On",
            ["Description"] = contactCorrected ? "Use the locally corrected fit and weights with the original outfit." : "Use the corrected weights with the original outfit.",
            ["Files"] = files, ["FileSwaps"] = new JsonObject(), ["Manipulations"] = new JsonArray(),
        };
        var condition = CombineConditions("And", conditions.ToArray());
        if (condition is not null) on["Condition"] = condition;
        groups.Add(new JsonObject
        {
            ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = groupName, ["Type"] = "Single",
            ["Description"] = contactCorrected ? "Improve local skin contact and movement while preserving the outfit design. Switch off to restore the original." : "Improve movement without changing the original outfit shape. Switch off to restore the original.",
            ["RavaFitMarker"] = "RavaFit weight correction", ["Page"] = page,
            ["Priority"] = max == int.MaxValue ? max : max + 1,
            ["DefaultSettings"] = 0, ["Options"] = new JsonArray(new JsonObject
            {
                ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Off", ["Files"] = new JsonObject(),
                ["FileSwaps"] = new JsonObject(), ["Manipulations"] = new JsonArray(),
            }, on),
        });
        document.Root["LastWrite"] = DateTimeOffset.UtcNow.ToString("O");
        var backup = await CommitCustomisationAsync(metaPath, original, document, token).ConfigureAwait(false);
        return new WeightCorrectionOption(groupName, "On", id, backup);
    }
}
