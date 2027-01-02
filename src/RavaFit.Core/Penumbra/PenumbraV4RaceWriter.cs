using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

public sealed partial class PenumbraV4Writer
{
    private const string RacialGroupMarker = "RavaFit racial model: ";
    private const string RacialOptionMarker = "RavaFit racial source: ";
    private const string SharedImcMarker = "RavaFit shared racial IMC";
    private const string SharedSupportMarker = "RavaFit shared racial support: ";
    private static string RaceModelKey(string path) => NormalizeGamePath(path).ToLowerInvariant();
    private static string SourceMarker(Guid source, string name) => $"{RacialOptionMarker}{source:D}|{name}";

    private static bool IsRacialGroup(JsonObject group)
        => ReadInternalMarker(group)?.StartsWith(RacialGroupMarker, StringComparison.Ordinal) == true || RacialGroupPath(group) is not null;

    public static bool HasRacialOption(PenumbraV4Document document, string groupKey, string sourceOptionKey,
        string targetGamePath, string outputName)
    {
        var source = document.GetOption(document.GetGroup(groupKey), sourceOptionKey);
        if (source.Id is not Guid sourceId) return false;
        var path = RaceModelKey(targetGamePath);
        return document.Groups.Any(group => IsRaceSelector(group.Node, path)
            && group.Options.Any(option => string.Equals(ReadInternalMarker(option.Node), SourceMarker(sourceId, outputName), StringComparison.OrdinalIgnoreCase)
                || option.Id == StableRacialOptionId(path, sourceId, outputName)));
    }

    internal static string? ReadInternalMarker(JsonObject node)
        => ReadString(node, "RavaFitMarker") ?? ReadString(node, "Description");

    private static void SetInternalMarker(JsonObject node, string marker, string description)
    {
        SetProperty(node, "RavaFitMarker", JsonValue.Create(marker));
        SetProperty(node, "Description", JsonValue.Create(description));
    }

    private static Guid StableRacialOptionId(string path, Guid source, string name)
        => new(SHA256.HashData(Encoding.UTF8.GetBytes($"RavaFit/racial/v1|{path}|{source:D}|{name.ToLowerInvariant()}")).AsSpan(0, 16));

    // Penumbra can drop unknown JSON fields when saving. Identify a generated
    // selector by its exact structural contract rather than its visible description.
    private static string? RacialGroupPath(JsonObject group)
    {
        if (ReadString(group, "Type") != "Single"
            || PenumbraV4Document.FindProperty(group, "Options") is not JsonArray options
            || options.Count < 2 || options[0] is not JsonObject off
            || ReadString(off, "Name") != "Original / Off"
            || (off["Files"] as JsonObject)?.Count > 0
            || (off["FileSwaps"] as JsonObject)?.Count > 0
            || (off["Manipulations"] as JsonArray)?.Count > 0) return null;
        var paths = options.Skip(1).OfType<JsonObject>().SelectMany(option =>
            (option["Files"] as JsonObject ?? []).Where(pair => pair.Key.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase))
                .Select(pair => RaceModelKey(pair.Key))).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (paths.Length != 1) return null;
        var raceMatch = Regex.Match(paths[0], @"/model/c([0-9]{4})");
        var race = raceMatch.Success ? CharacterRaceCatalog.FromCode(raceMatch.Groups[1].Value) : null;
        return race is not null && ReadString(group, "Name")?.StartsWith(race.DisplayName + " · ", StringComparison.OrdinalIgnoreCase) == true
            ? paths[0] : null;
    }

    internal static bool IsRaceSelector(JsonObject group, string path)
        => string.Equals(ReadInternalMarker(group), RacialGroupMarker + RaceModelKey(path), StringComparison.OrdinalIgnoreCase)
            || string.Equals(RacialGroupPath(group), RaceModelKey(path), StringComparison.OrdinalIgnoreCase);

    // Copy the source's shared resource effects only if no alternative can
    // disagree. Never copy source model redirects or unscoped foreign metadata.
    private static bool CopyIndependentSourceEffects(PenumbraV4Document document,
        V4OptionInfo sourceOption, JsonObject generated, string race)
    {
        var source = sourceOption.Node;
        var otherContainers = document.Groups.SelectMany(g => g.Options.Select(o => o.Node)
                .Concat((g.Node["Containers"] as JsonArray ?? []).OfType<JsonObject>()))
            .Where(node => !ReferenceEquals(node, source)).ToList();
        if (document.Root["DefaultData"] is JsonObject defaults) otherContainers.Add(defaults);
        var maps = new List<(string Property, string Key, JsonNode? Value)>();
        foreach (var property in new[] { "Files", "FileSwaps" })
        foreach (var pair in (source[property] as JsonObject ?? []))
        {
            if (pair.Key.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase)) continue;
            if (otherContainers.Any(node => new[] { "Files", "FileSwaps" }.Any(otherProperty =>
                (node[otherProperty] as JsonObject)?.Any(other => RaceModelKey(other.Key) == RaceModelKey(pair.Key)
                    && (property != otherProperty || !EquivalentMapValue(pair.Value, other.Value))) == true)))
                return false;
            maps.Add((property, pair.Key, pair.Value));
        }
        var attributes = new List<JsonObject>();
        foreach (var manipulation in (source["Manipulations"] as JsonArray ?? []).OfType<JsonObject>())
        {
            // The exact new EQDP is created separately; the original race's EQDP stays with it.
            if (ReadString(manipulation, "Type") == "Eqdp") continue;
            if (ReadString(manipulation, "Type") != "Atr" || manipulation["Manipulation"] is not JsonObject payload
                || ReadString(payload, "Attribute")?.StartsWith("atrx_ravafit_", StringComparison.OrdinalIgnoreCase) != true)
                return false;
            var clone = manipulation.DeepClone().AsObject();
            clone["Manipulation"]!["GenderRaceCondition"] = int.Parse(race, CultureInfo.InvariantCulture);
            attributes.Add(clone);
        }
        foreach (var (property, key, value) in maps)
            generated[property]!.AsObject()[key] = value?.DeepClone();
        foreach (var attribute in attributes) generated["Manipulations"]!.AsArray().Add(attribute);
        return true;
    }

    private sealed record RacialAddition(V4AppendRequest Request, JsonObject Group, JsonObject Option, string TargetPath,
        Guid GroupId, Guid OptionId, List<string> Warnings);

    /// <summary>
    /// Race ports are opt-in overlays, not replacements for the source option. One Single group owns
    /// each exact target game model path: different races and different equipment slots can coexist;
    /// mutually exclusive variants for the same game path never contend for Penumbra priority.
    /// </summary>
    public async Task<IReadOnlyList<V4AppendResult>> AppendRaceSwapOptionsAsync(
        IReadOnlyList<V4AppendRequest> requests, string targetRaceCode,
        IReadOnlyList<V4TargetBodyGroupRequest> targetBodyGroups, CancellationToken cancellationToken = default,
        IReadOnlyDictionary<string, ushort?>? targetEqdpDefaults = null,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? activeSettings = null)
    {
        if (requests.Count == 0) throw new InvalidOperationException("No model redirects were supplied for the race port.");
        var race = CharacterRaceCatalog.FromCode(targetRaceCode)
            ?? throw new ArgumentException($"Unknown race code c{targetRaceCode}.", nameof(targetRaceCode));
        var metaPath = Path.GetFullPath(requests[0].MetaPath);
        if (requests.Any(request => !string.Equals(Path.GetFullPath(request.MetaPath), metaPath, StringComparison.OrdinalIgnoreCase)))
            throw new InvalidOperationException("All race ports must belong to the same mod transaction.");

        var originalBytes = await File.ReadAllBytesAsync(metaPath, cancellationToken).ConfigureAwait(false);
        var document = PenumbraV4Document.Load(metaPath);
        var groups = PenumbraV4Document.FindProperty(document.Root, "Groups") as JsonArray
            ?? throw new InvalidDataException("Penumbra V4 meta.json has no Groups array.");
        var additions = new List<RacialAddition>();
        var protectedGroups = document.Groups.Where(group => !IsRacialGroup(group.Node)
                && ReadInternalMarker(group.Node) != SharedImcMarker
                && ReadInternalMarker(group.Node)?.StartsWith(SharedSupportMarker, StringComparison.Ordinal) != true)
            .Select(group => (group.Node, Json: group.Node.ToJsonString())).ToArray();

        var racePage = GetOrCreateRacePage(document, groups, "Race / Gender Ports");
        foreach (var request in requests)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var sourceGroup = document.GetGroup(request.GroupKey);
            if (!sourceGroup.SupportsAppend)
                throw new InvalidOperationException($"Source group '{sourceGroup.Name}' is not a Single or Multi group.");
            var sourceOption = document.GetOption(sourceGroup, request.SourceOptionKey);
            var sourceId = sourceOption.Id ?? throw new InvalidDataException($"Source option '{sourceOption.Name}' has no Id; its supporting redirects cannot be safely scoped.");
            if (string.IsNullOrWhiteSpace(request.NewOptionName) || request.ModelRedirections.Count == 0)
                throw new InvalidDataException("A race port must have a name and at least one model redirect.");
            if (request.AdditionalFileRedirections is { Count: > 0 } && request.ModelRedirections.Count != 1)
                throw new InvalidDataException("Generated material redirections must identify a single destination model.");

            foreach (var model in request.ModelRedirections)
            {
                var gamePath = RaceModelKey(model.Key);
                var pathInfo = ParseRacialModelPath(gamePath, race.Code);
                var group = GetOrCreateRacialGroup(groups, gamePath, race, pathInfo, racePage);
                if (targetEqdpDefaults is not null)
                {
                    var competingPriority = groups.OfType<JsonObject>().Where(other => !ReferenceEquals(other, group))
                        .Select(other => ReadInt(other, "Priority") ?? 0).DefaultIfEmpty(0).Max();
                    if ((ReadInt(group, "Priority") ?? 0) <= competingPriority && competingPriority < int.MaxValue)
                        SetProperty(group, "Priority", JsonValue.Create(competingPriority + 1));
                }
                var groupId = ReadGuid(group, "Id") ?? throw new InvalidDataException("Generated race group has no ID.");
                var options = PenumbraV4Document.FindProperty(group, "Options") as JsonArray
                    ?? throw new InvalidDataException("Generated race group has no Options array.");
                var marker = SourceMarker(sourceId, request.NewOptionName);
                var optionId = StableRacialOptionId(gamePath, sourceId, request.NewOptionName);
                if (options.OfType<JsonObject>().Any(option => string.Equals(ReadInternalMarker(option), marker, StringComparison.OrdinalIgnoreCase) || ReadGuid(option, "Id") == optionId))
                    throw new InvalidOperationException($"'{request.NewOptionName}' already exists for this source and target model.");

                var displayName = request.NewOptionName.EndsWith($" - {race.DisplayName}", StringComparison.OrdinalIgnoreCase)
                    ? request.NewOptionName[..^(race.DisplayName.Length + 3)] : request.NewOptionName;
                var words = displayName.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (words.Length > 1)
                    displayName = string.Join(" ", words.Where((word, i) => i == 0 || !word.Equals(words[0], StringComparison.OrdinalIgnoreCase)));
                var optionName = UniqueOptionName(options, displayName, sourceOption.Name);
                var option = new JsonObject
                {
                    ["Id"] = optionId.ToString("D"),
                    ["Name"] = optionName,
                    ["RavaFitMarker"] = marker,
                    ["Description"] = "Use this fitted model for the selected race.",
                    ["Files"] = new JsonObject(),
                    ["FileSwaps"] = new JsonObject(),
                    ["Manipulations"] = new JsonArray(),
                };
                // Model choices must be independent across races. Only retain a source
                // dependency if real shared resources/metadata cannot safely be copied.
                // Explicit creator-authored conditions remain authoritative.
                var independent = CopyIndependentSourceEffects(document, sourceOption, option, race.Code);
                if (!independent && ReferenceEquals(sourceGroup.Node, group))
                    throw new InvalidDataException("This variant requires shared resources from an exclusive option. Choose the original model option instead.");
                var sourceCondition = CombineConditions("And",
                    independent ? null : SettingCondition(sourceId),
                    PenumbraV4Document.FindProperty(sourceGroup.Node, "Condition"),
                    PenumbraV4Document.FindProperty(sourceOption.Node, "Condition"));
                if (sourceCondition is not null) option["Condition"] = sourceCondition;
                if (!independent)
                    option["Description"] = $"Requires {sourceGroup.Name} / {sourceOption.Name} for shared materials or settings.";

                ApplyGeneratedRedirections((JsonObject)option["Files"]!, new V4AppendRequest(metaPath,
                    request.GroupKey, request.SourceOptionKey, request.NewOptionName,
                    new Dictionary<string, string> { [gamePath] = model.Value }, request.AdditionalFileRedirections));
                if (targetEqdpDefaults is not null)
                {
                    var targetEqdp = EquipmentRaceActivation.ParseTarget(gamePath);
                    if (targetEqdp.NeedsActivation && !targetEqdpDefaults.ContainsKey(targetEqdp.GamePath))
                        throw new InvalidDataException($"Missing exact EQDP input for '{gamePath}'.");
                    if (EquipmentRaceActivation.BuildManipulation(document, request.GroupKey, request.SourceOptionKey,
                            targetEqdp, targetEqdpDefaults.GetValueOrDefault(targetEqdp.GamePath), activeSettings) is { } eqdp)
                        option["Manipulations"]!.AsArray().Add(eqdp);
                }
                options.Add(option);
                if (independent && sourceId != optionId && option["Manipulations"]!.AsArray().OfType<JsonObject>()
                    .Any(m => ReadString(m, "Type") == "Atr"))
                {
                    foreach (var cloned in CloneAttributeVisibilityGroupsForGeneratedOption(document, sourceId, optionId, optionName))
                    {
                        var clone = groups.OfType<JsonObject>().Single(g => ReadGuid(g, "Id") == cloned.Id);
                        foreach (var control in clone["Options"]!.AsArray().OfType<JsonObject>())
                        foreach (var manipulation in (control["Manipulations"] as JsonArray ?? []).OfType<JsonObject>())
                            if (ReadString(manipulation, "Type") == "Atr" && manipulation["Manipulation"] is JsonObject payload)
                                payload["GenderRaceCondition"] = int.Parse(race.Code, CultureInfo.InvariantCulture);
                    }
                }
                var warnings = new List<string>();
                if (!independent) warnings.Add($"Select {sourceGroup.Name} / {sourceOption.Name} to use this port: it controls shared resources.");
                additions.Add(new RacialAddition(request, group, option, gamePath, groupId, optionId, warnings));
            }
        }

        var bodyPage = targetBodyGroups.Count == 0 ? -1 : GetOrCreateRacePage(document, groups, "Body Options");
        // Within one target model the highest priority captured IMC group owns any given identifier.
        // Across different races Penumbra IMC is shared, so identical controls can be shared but
        // an incompatible global authority is never silently introduced.
        var seenBodyOptions = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var resolvedBody = new List<(V4TargetBodyGroupRequest Request, RacialAddition Parent, JsonObject Body, int Order)>();
        foreach (var bodyRequest in targetBodyGroups)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var sourceGroup = document.GetGroup(bodyRequest.ParentGroupKey);
            var parent = additions.SingleOrDefault(item =>
                string.Equals(document.GetGroup(item.Request.GroupKey).StableKey, sourceGroup.StableKey, StringComparison.OrdinalIgnoreCase)
                && string.Equals(item.Request.NewOptionName, bodyRequest.ParentOutputOptionName, StringComparison.OrdinalIgnoreCase)
                && string.Equals(item.TargetPath, RaceModelKey(bodyRequest.TargetGamePath), StringComparison.OrdinalIgnoreCase))
                ?? throw new InvalidDataException($"Target body group '{bodyRequest.SourceKey}' has no generated parent model option.");
            if (!seenBodyOptions.Add($"{parent.OptionId:D}|{bodyRequest.SourceKey}")) continue;
            var body = bodyRequest.Group.DeepClone().AsObject();
            if (PenumbraV4Document.FindProperty(body, "Condition") is not null
                || (PenumbraV4Document.FindProperty(body, "Options") as JsonArray)?.OfType<JsonObject>()
                    .Any(option => PenumbraV4Document.FindProperty(option, "Condition") is not null) == true)
            {
                parent.Warnings.Add($"Target-body control '{ReadString(body, "Name")}' has an unsupported source-package condition.");
                continue;
            }
            RetargetTargetBodyGroup(body, parent.TargetPath);
            resolvedBody.Add((bodyRequest, parent, body, resolvedBody.Count));
        }

        var effectiveBody = resolvedBody.Where(item => !IsImc(item.Body)).ToList();
        effectiveBody.AddRange(resolvedBody.Where(item => IsImc(item.Body))
            .GroupBy(item => $"{item.Parent.OptionId:D}|{BuildImcAuthorityKey(item.Body)}", StringComparer.OrdinalIgnoreCase)
            .Select(group => group.OrderByDescending(item => ReadInt(item.Body, "Priority") ?? 0)
                .ThenByDescending(item => item.Order).First()));
        foreach (var (request, parent, body, _) in effectiveBody.OrderBy(item => GetTargetGroupSortOrder(item.Body)).ThenBy(item => item.Order))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var condition = CombineConditions("And", SettingCondition(parent.OptionId), parent.Option["Condition"])!;
            if (IsImc(body))
            {
                AddSharedRacialImc(groups, document.Root, body, request, parent, condition, bodyPage);
                continue;
            }

            // Preserve supporting redirects unless they would overwrite an active source or a
            // different race's resources. A selected racial model is the only intentional override.
            var supportMarker = SharedSupportMarker + BodySupportSignature(body);
            var reusable = groups.OfType<JsonObject>().FirstOrDefault(group =>
                ReadInternalMarker(group)?.Split('\n', 2)[0] == supportMarker);
            if (reusable is not null)
            {
                // Sharing a control only makes sense when every new parent can use its already
                // verified resource effects without clobbering its own source option's resources.
                var probe = reusable.DeepClone().AsObject();
                var probeParent = parent with { Warnings = [] };
                FilterTargetBodyEffects(groups, document.Root, probe, probeParent, condition, race.Code, reusable);
                if (probeParent.Warnings.Count == 0)
                {
                    SetProperty(reusable, "Condition", CombineConditions("Or", reusable["Condition"], condition));
                    continue;
                }
            }
            FilterTargetBodyEffects(groups, document.Root, body, parent, condition, race.Code);
            if (TryFoldAlwaysOnTargetGroup(parent.Option, body)) continue;

            var pathInfo = ParseRacialModelPath(parent.TargetPath, race.Code);
            var name = $"{BuildTargetGroupDisplayName(request.BodyName, ReadString(body, "Name") ?? "Options", body)} · {race.DisplayName} · {pathInfo.Slot}";
            SetProperty(body, "Id", JsonValue.Create(Guid.NewGuid().ToString("D")));
            SetProperty(body, "Name", JsonValue.Create(UniqueGroupName(groups, name)));
            var originalDescription = ReadString(body, "Description");
            SetInternalMarker(body, supportMarker, string.IsNullOrWhiteSpace(originalDescription)
                ? "Choose the details for this fitted body." : originalDescription);
            SetProperty(body, "Page", JsonValue.Create(bodyPage));
            SetProperty(body, "Condition", condition);
            if (PenumbraV4Document.FindProperty(body, "Options") is JsonArray options)
                foreach (var option in options.OfType<JsonObject>())
                {
                    SetProperty(option, "Id", JsonValue.Create(Guid.NewGuid().ToString("D")));
                    if (ReadString(option, "Name") is { } optionName)
                        SetProperty(option, "Name", JsonValue.Create(CleanTargetOptionName(optionName)));
                }
            groups.Add(body);
        }

        foreach (var (node, json) in protectedGroups)
            if (!string.Equals(node.ToJsonString(), json, StringComparison.Ordinal))
                throw new InvalidDataException("An existing source group changed during the race-port transaction.");

        // Verify each generated option still redirects its one exact target model. Existing
        // DefaultData, source options, unrelated groups and their IDs/defaults are untouched.
        foreach (var addition in additions)
        {
            var modelKeys = (addition.Option["Files"] as JsonObject ?? [])
                .Where(pair => pair.Key.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase))
                .Select(pair => RaceModelKey(pair.Key)).ToArray();
            if (modelKeys.Length != 1 || modelKeys[0] != addition.TargetPath)
                throw new InvalidDataException("A race port contains an unrelated model redirect.");
        }
        SetProperty(document.Root, "LastWrite", JsonValue.Create(DateTimeOffset.UtcNow.ToString("O")));
        // Prepare all result metadata before the atomic commit so the caller will not
        // mistake a post-commit validation failure for an uncommitted transaction.
        var results = additions.Select(item => (item.OptionId,
            Count: ((JsonArray)PenumbraV4Document.FindProperty(item.Group, "Options")!).Count,
            Warning: item.Warnings.Count == 0 ? null : string.Join(" ", item.Warnings.Distinct(StringComparer.Ordinal)))).ToArray();
        var backup = await CommitCustomisationAsync(metaPath, originalBytes, document, cancellationToken).ConfigureAwait(false);
        return results.Select(item => new V4AppendResult(item.OptionId, backup, metaPath, item.Count, item.Warning)).ToArray();
    }

    private static (string Slot, int SetId, string SetCode) ParseRacialModelPath(string path, string targetRace)
    {
        var match = Regex.Match(path, @"^chara/(?<kind>equipment|accessory)/(?<set>[ea][0-9]{4})/model/c(?<race>[0-9]{4})(?<modelset>[ea][0-9]{4})_(?<slot>top|dwn|glv|sho|met|ear|nek|wrs|rir|ril)\.mdl$", RegexOptions.IgnoreCase);
        if (!match.Success || match.Groups["race"].Value != targetRace
            || !string.Equals(match.Groups["set"].Value, match.Groups["modelset"].Value, StringComparison.OrdinalIgnoreCase)
            || (match.Groups["kind"].Value == "equipment") != match.Groups["set"].Value.StartsWith("e", StringComparison.Ordinal))
            throw new InvalidDataException($"Race port '{path}' is not an exact c{targetRace} equipment/accessory model path.");
        var slot = match.Groups["slot"].Value.ToLowerInvariant() switch
        {
            "top" => "Chest", "dwn" => "Legs", "glv" => "Hands", "sho" => "Feet", "met" => "Head",
            "ear" => "Earrings", "nek" => "Necklace", "wrs" => "Bracelets", "rir" => "Right Ring", "ril" => "Left Ring",
            _ => throw new InvalidDataException($"Unsupported model slot in '{path}'."),
        };
        var set = match.Groups["set"].Value;
        return (slot, int.Parse(set[1..], CultureInfo.InvariantCulture), set);
    }

    private static int GetOrCreateRacePage(PenumbraV4Document document, JsonArray groups, string pageName)
    {
        var pages = PenumbraV4Document.FindProperty(document.Root, "PageNames") as JsonObject;
        if (pages is null)
        {
            pages = new JsonObject();
            SetProperty(document.Root, "PageNames", pages);
        }
        var existing = pages.FirstOrDefault(pair => pair.Value is JsonValue value
            && value.TryGetValue<string>(out var text) && (string.Equals(text, pageName, StringComparison.OrdinalIgnoreCase)
                || (pageName == "Body Options" && string.Equals(text, "Target Body Options", StringComparison.OrdinalIgnoreCase))));
        if (int.TryParse(existing.Key, CultureInfo.InvariantCulture, out var page) && page >= 0) return page;
        page = Math.Max(0, groups.OfType<JsonObject>().Select(group => ReadInt(group, "Page") ?? -1)
            .Concat(pages.Select(pair => int.TryParse(pair.Key, out var index) ? index : -1)).DefaultIfEmpty(-1).Max() + 1);
        pages[page.ToString(CultureInfo.InvariantCulture)] = pageName;
        return page;
    }

    private static JsonObject GetOrCreateRacialGroup(JsonArray groups, string targetPath, CharacterRaceIdentity race,
        (string Slot, int SetId, string SetCode) pathInfo, int page)
    {
        var marker = RacialGroupMarker + targetPath;
        var existing = groups.OfType<JsonObject>().Where(group => IsRaceSelector(group, targetPath)).ToArray();
        if (existing.Length != 0)
        {
            if (existing.Length != 1 || ReadString(existing[0], "Type") != "Single"
                || PenumbraV4Document.FindProperty(existing[0], "Options") is not JsonArray options
                || options.Count == 0 || options[0] is not JsonObject off
                || ReadString(off, "Name") != "Original / Off"
                || (PenumbraV4Document.FindProperty(off, "Files") as JsonObject)?.Count > 0
                || (PenumbraV4Document.FindProperty(off, "FileSwaps") as JsonObject)?.Count > 0
                || (PenumbraV4Document.FindProperty(off, "Manipulations") as JsonArray)?.Count > 0)
                throw new InvalidDataException($"Existing race group for '{targetPath}' is not a safe independent selector.");
            SetInternalMarker(existing[0], marker, "Choose the fitted model for this race and equipment slot.");
            return existing[0];
        }
        var maxPriority = groups.OfType<JsonObject>().Select(group => ReadInt(group, "Priority") ?? 0).DefaultIfEmpty(0).Max();
        var groupNode = new JsonObject
        {
            ["Type"] = "Single",
            ["Id"] = Guid.NewGuid().ToString("D"),
            ["Name"] = UniqueGroupName(groups, $"{race.DisplayName} · {pathInfo.Slot}"),
            ["RavaFitMarker"] = marker,
            ["Description"] = "Choose the fitted model for this race and equipment slot.",
            ["Page"] = page,
            ["Priority"] = maxPriority == int.MaxValue ? int.MaxValue : maxPriority + 1,
            ["DefaultSettings"] = 0,
            ["Options"] = new JsonArray(new JsonObject
            {
                ["Id"] = Guid.NewGuid().ToString("D"),
                ["Name"] = "Original / Off",
                ["Description"] = "Use the original mod and game redirects.",
                ["Files"] = new JsonObject(), ["FileSwaps"] = new JsonObject(), ["Manipulations"] = new JsonArray(),
            }),
        };
        groups.Add(groupNode);
        return groupNode;
    }

    private static string UniqueOptionName(JsonArray options, string name, string source)
    {
        var names = options.OfType<JsonObject>().Select(option => ReadString(option, "Name") ?? "").ToHashSet(StringComparer.OrdinalIgnoreCase);
        if (!names.Contains(name)) return name;
        var candidate = $"{name} · {source}";
        if (!names.Contains(candidate)) return candidate;
        for (var i = 2; ; i++)
            if (!names.Contains($"{candidate} ({i})")) return $"{candidate} ({i})";
    }

    private static JsonObject SettingCondition(Guid optionId)
        => new() { ["Type"] = "Setting", ["Setting"] = optionId.ToString("D") };

    private static JsonObject? CombineConditions(string type, params JsonNode?[] input)
    {
        var nodes = new List<JsonNode>();
        foreach (var node in input.OfType<JsonObject>())
        {
            if (ReadString(node, "Type") == type && PenumbraV4Document.FindProperty(node, "Conditions") is JsonArray children)
                nodes.AddRange(children.OfType<JsonObject>());
            else nodes.Add(node);
        }
        var distinct = nodes.DistinctBy(node => node.ToJsonString()).Select(node => node.DeepClone()).ToArray();
        return distinct.Length switch
        {
            0 => null,
            1 => distinct[0].AsObject(),
            _ => new JsonObject { ["Type"] = type, ["Conditions"] = new JsonArray(distinct) },
        };
    }

    private static string UniqueGroupName(JsonArray groups, string name)
    {
        var names = groups.OfType<JsonObject>().Select(group => ReadString(group, "Name") ?? "").ToHashSet(StringComparer.OrdinalIgnoreCase);
        if (!names.Contains(name)) return name;
        for (var i = 2; ; i++)
            if (!names.Contains($"{name} ({i})")) return $"{name} ({i})";
    }

    private static string BodySupportSignature(JsonObject body)
    {
        var clone = body.DeepClone().AsObject();
        foreach (var property in new[] { "Id", "Page", "Condition" })
            if (PenumbraV4Document.FindPropertyName(clone, property) is { } actual) clone.Remove(actual);
        foreach (var option in (PenumbraV4Document.FindProperty(clone, "Options") as JsonArray ?? []).OfType<JsonObject>())
            if (PenumbraV4Document.FindPropertyName(option, "Id") is { } actual) option.Remove(actual);
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(clone.ToJsonString()))).ToLowerInvariant();
    }

    private static bool IsImc(JsonObject group) => string.Equals(ReadString(group, "Type"), "Imc", StringComparison.OrdinalIgnoreCase);

    private static bool IsSameImcDomain(JsonObject left, JsonObject right)
    {
        if (PenumbraV4Document.FindProperty(left, "Identifier") is not JsonObject a
            || PenumbraV4Document.FindProperty(right, "Identifier") is not JsonObject b) return false;
        // Equipment IMC does not use SecondaryId/BodySlot; their absent and default
        // representations must not accidentally hide an existing authority.
        return new[] { "PrimaryId", "ObjectType", "EquipSlot" }
            .All(name => CanonicalJsonProperty(a, name) == CanonicalJsonProperty(b, name))
            && (ReadBool(left, "AllVariants") || ReadBool(right, "AllVariants")
                || CanonicalJsonProperty(a, "Variant") == CanonicalJsonProperty(b, "Variant"));
    }

    private static bool ReadBool(JsonObject node, string property)
        => PenumbraV4Document.FindProperty(node, property) is JsonValue value && value.TryGetValue<bool>(out var output) && output;

    private static string ImcControlSignature(JsonObject group)
    {
        var defaults = ReadUInt64(group, "DefaultSettings");
        var options = (PenumbraV4Document.FindProperty(group, "Options") as JsonArray ?? []).OfType<JsonObject>()
            .Select((option, index) => (option, index)).Where(pair => !ReadBool(pair.option, "IsDisableSubMod"))
            .Select(pair => $"{CleanTargetOptionName(ReadString(pair.option, "Name") ?? "")}|{ReadUInt64(pair.option, "AttributeMask")}|{(defaults & (1UL << pair.index)) != 0}");
        return $"{BuildImcAuthorityKey(group)}|{ReadBool(group, "AllVariants")}|{ReadBool(group, "OnlyAttributes")}|{PenumbraV4Document.FindProperty(group, "DefaultEntry")?.ToJsonString()}|{string.Join(";", options)}";
    }

    private static void AddSharedRacialImc(JsonArray groups, JsonObject root, JsonObject body, V4TargetBodyGroupRequest request,
        RacialAddition parent, JsonObject condition, int page)
    {
        // IMC can also be defined directly inside a regular option or DefaultData,
        // not just an Imc group. Do not make a second authority for the same item.
        static IEnumerable<JsonObject> Containers(JsonArray groups, JsonObject root)
        {
            if (PenumbraV4Document.FindProperty(root, "DefaultData") is JsonObject defaults) yield return defaults;
            foreach (var group in groups.OfType<JsonObject>())
            foreach (var property in new[] { "Options", "Containers" })
            foreach (var container in (PenumbraV4Document.FindProperty(group, property) as JsonArray ?? []).OfType<JsonObject>())
                yield return container;
        }
        var existingDirect = Containers(groups, root)
            .SelectMany(container => (PenumbraV4Document.FindProperty(container, "Manipulations") as JsonArray ?? []).OfType<JsonObject>())
            .Where(manipulation => string.Equals(ReadString(manipulation, "Type"), "Imc", StringComparison.OrdinalIgnoreCase))
            .Any(manipulation => PenumbraV4Document.FindProperty(manipulation, "Manipulation") is JsonObject identifier
                && IsSameImcDomain(body, new JsonObject { ["Identifier"] = identifier.DeepClone() }));
        if (existingDirect)
        {
            parent.Warnings.Add($"Existing equipment-wide IMC metadata for {parent.TargetPath} was preserved; no competing target-body override was added.");
            return;
        }

        var existing = groups.OfType<JsonObject>().Where(group => IsImc(group) && IsSameImcDomain(group, body)).ToArray();
        var shared = existing.FirstOrDefault(group => ReadInternalMarker(group) == SharedImcMarker
            && ImcControlSignature(group) == ImcControlSignature(body));
        if (shared is not null && existing.All(group => ReferenceEquals(group, shared)))
        {
            SetProperty(shared, "Condition", CombineConditions("Or", shared["Condition"], condition));
            parent.Warnings.Add("Identical equipment-wide IMC controls are shared between compatible race ports.");
            return;
        }
        if (existing.Length != 0)
        {
            parent.Warnings.Add($"Target-body IMC for {parent.TargetPath} is shared across races; an existing or incompatible control was preserved instead of adding a competing override.");
            return;
        }
        // Native IMC is equipment-wide (not race-specific). Preserve the authored control as an
        // explicit opt-in, default disabled, so enabling a racial model alone does not change the
        // source model's IMC. Identical future ports can share the same setting via an OR dependency.
        if (PenumbraV4Document.FindProperty(body, "DefaultEntry") is not JsonObject defaultEntry || ReadUInt64(defaultEntry, "MaterialId") == 0)
        {
            parent.Warnings.Add("Target-body IMC has no valid default material; no equipment-wide override was added.");
            return;
        }
        var options = PenumbraV4Document.FindProperty(body, "Options") as JsonArray
            ?? throw new InvalidDataException("Target body IMC has no options array.");
        var disableIndex = options.OfType<JsonObject>().ToList().FindIndex(option => ReadBool(option, "IsDisableSubMod"));
        if (disableIndex < 0)
        {
            disableIndex = options.Count;
            if (disableIndex >= 64) throw new InvalidDataException("Too many target body IMC options.");
            options.Add(new JsonObject { ["Name"] = "Use original equipment IMC", ["IsDisableSubMod"] = true });
        }
        if (disableIndex >= 64) throw new InvalidDataException("Too many target body IMC options.");
        var defaults = ReadUInt64(body, "DefaultSettings");
        SetProperty(body, "DefaultSettings", JsonValue.Create(defaults | (1UL << disableIndex)));
        SetProperty(body, "Id", JsonValue.Create(Guid.NewGuid().ToString("D")));
        SetProperty(body, "Name", JsonValue.Create(UniqueGroupName(groups, $"{BuildTargetGroupDisplayName(request.BodyName, ReadString(body, "Name") ?? "Options", body)} · Shared IMC")));
        SetInternalMarker(body, SharedImcMarker, "These equipment settings apply to all races. Enable only if needed.");
        SetProperty(body, "Page", JsonValue.Create(page));
        SetProperty(body, "Condition", condition);
        foreach (var option in options.OfType<JsonObject>())
        {
            SetProperty(option, "Id", JsonValue.Create(Guid.NewGuid().ToString("D")));
            if (ReadString(option, "Name") is { } name) SetProperty(option, "Name", JsonValue.Create(CleanTargetOptionName(name)));
        }
        groups.Add(body);
        parent.Warnings.Add("Equipment IMC applies to every race. The shared target-body IMC control is disabled by default to preserve the original mod.");
    }

    private static HashSet<Guid> RequiredSettings(JsonNode? condition)
    {
        if (condition is not JsonObject node) return [];
        if (ReadString(node, "Type") == "Setting" && ReadGuid(node, "Setting") is Guid id) return [id];
        if (ReadString(node, "Type") == "And" && PenumbraV4Document.FindProperty(node, "Conditions") is JsonArray conditions)
            return conditions.SelectMany(RequiredSettings).ToHashSet();
        return [];
    }

    private static bool EquivalentMapValue(JsonNode? left, JsonNode? right)
        => left is JsonValue l && right is JsonValue r
            && l.TryGetValue<string>(out var a) && r.TryGetValue<string>(out var b)
            ? string.Equals(NormalizeGamePath(a), NormalizeGamePath(b), StringComparison.OrdinalIgnoreCase)
            : JsonNode.DeepEquals(left, right);

    private static void FilterTargetBodyEffects(JsonArray groups, JsonObject root, JsonObject body, RacialAddition parent,
        JsonObject condition, string targetRace, JsonObject? ignoredGroup = null)
    {
        var singleGroupByOption = groups.OfType<JsonObject>()
            .Where(group => ReadString(group, "Type") == "Single" && ReadGuid(group, "Id") is not null)
            .SelectMany(group => (PenumbraV4Document.FindProperty(group, "Options") as JsonArray ?? []).OfType<JsonObject>()
                .Select(option => (Option: ReadGuid(option, "Id"), Group: ReadGuid(group, "Id")!.Value)))
            .Where(pair => pair.Option is not null)
            .GroupBy(pair => pair.Option!.Value).ToDictionary(group => group.Key, group => group.First().Group);
        var required = RequiredSettings(condition);
        bool MutuallyExclusive(HashSet<Guid> other)
            => other.Any(id => singleGroupByOption.TryGetValue(id, out var group)
                && required.Any(own => own != id && singleGroupByOption.TryGetValue(own, out var ownGroup) && ownGroup == group));

        var active = new List<JsonObject>();
        if (PenumbraV4Document.FindProperty(root, "DefaultData") is JsonObject defaults) active.Add(defaults);
        foreach (var group in groups.OfType<JsonObject>().Where(group => !ReferenceEquals(group, ignoredGroup)))
        foreach (var property in new[] { "Options", "Containers" })
        foreach (var option in (PenumbraV4Document.FindProperty(group, property) as JsonArray ?? []).OfType<JsonObject>())
        {
            var requirements = RequiredSettings(PenumbraV4Document.FindProperty(group, "Condition"));
            requirements.UnionWith(RequiredSettings(PenumbraV4Document.FindProperty(option, "Condition")));
            if (ReadGuid(option, "Id") is Guid id) requirements.Add(id);
            if (!MutuallyExclusive(requirements)) active.Add(option);
        }

        foreach (var option in (PenumbraV4Document.FindProperty(body, "Options") as JsonArray ?? []).OfType<JsonObject>())
        {
            foreach (var property in new[] { "Files", "FileSwaps" })
            {
                if (PenumbraV4Document.FindProperty(option, property) is not JsonObject map) continue;
                foreach (var pair in map.ToArray())
                {
                    var key = RaceModelKey(pair.Key);
                    // Never let a body option redirect another model, even if it has no overlap.
                    var conflicts = key.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase)
                        || active.Any(container => new[] { "Files", "FileSwaps" }.Any(otherProperty =>
                            (PenumbraV4Document.FindProperty(container, otherProperty) as JsonObject)?.Any(other =>
                                RaceModelKey(other.Key) == key && (!string.Equals(property, otherProperty, StringComparison.Ordinal)
                                    || !EquivalentMapValue(other.Value, pair.Value))) == true));
                    if (!conflicts) continue;
                    map.Remove(pair.Key);
                    parent.Warnings.Add($"Preserved existing redirects; conflicting target-body support '{key}' was not added.");
                }
            }
            // Race-independent metadata can affect the original outfit. Preserve exact scoped
            // ATR/SHP/EST/EQDP controls only; leave other global metadata to the original mod.
            if (PenumbraV4Document.FindProperty(option, "Manipulations") is JsonArray manipulations)
                foreach (var manipulation in manipulations.OfType<JsonObject>().ToArray())
                {
                    var type = ReadString(manipulation, "Type");
                    var payload = manipulation["Manipulation"] as JsonObject;
                    var identity = CharacterRaceCatalog.FromCode(targetRace)!;
                    var explicitRace = payload is not null && (type is "Atr" or "Shp")
                        && ReadInt(payload, "GenderRaceCondition") == int.Parse(targetRace, CultureInfo.InvariantCulture);
                    var typedRace = payload is not null && (type is "Est" or "Eqdp")
                        && string.Equals(ReadString(payload, "Gender"), identity.Gender, StringComparison.OrdinalIgnoreCase)
                        && string.Equals((ReadString(payload, "Race") ?? "").Replace(" ", "").Replace("'", ""),
                            identity.Race.Replace(" ", "").Replace("'", ""), StringComparison.OrdinalIgnoreCase);
                    var targetsGeneratedEqdp = type == "Eqdp" && payload is not null
                        && EquipmentRaceActivation.MatchesTarget(payload, EquipmentRaceActivation.ParseTarget(parent.TargetPath))
                        && parent.Option["Manipulations"]!.AsArray().OfType<JsonObject>().Any(entry =>
                            string.Equals(ReadString(entry, "Type"), "Eqdp", StringComparison.OrdinalIgnoreCase));
                    if ((explicitRace || typedRace) && !targetsGeneratedEqdp) continue;
                    manipulations.Remove(manipulation);
                    parent.Warnings.Add(targetsGeneratedEqdp
                        ? "The generated model’s exact-race EQDP activation was preserved over target-body EQDP metadata."
                        : "Unscoped target-body metadata was not copied over the original mod.");
                }
        }
    }
}
