using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

/// <summary>A player equipment/accessory EQDP identifier. The first bit of a slot is its
/// independent material flag and the second is its model flag.</summary>
public sealed record EquipmentRaceActivationTarget(string GamePath, CharacterRaceIdentity Race,
    ushort SetId, string Slot, bool Accessory, int SlotBitOffset)
{
    public string EqdpGamePath => $"chara/xls/charadb/{(Accessory ? "accessory" : "equipment")}deformerparameter/c{Race.Code}.eqdp";
    // c0101 is XIV's ultimate model fallback and does not need an EQDP model override.
    public bool NeedsActivation => Race.Code != "0101";
    public ushort MaterialBit => checked((ushort)(1 << SlotBitOffset));
    public ushort ModelBit => checked((ushort)(2 << SlotBitOffset));
    public string MetaRace => Race.Race.Replace(" ", "").Replace("'", "");
}

public static partial class EquipmentRaceActivation
{
    [GeneratedRegex(@"^chara/(?<kind>equipment|accessory)/(?<set>[ea][0-9]{4})/model/c(?<race>[0-9]{4})(?<modelset>[ea][0-9]{4})_(?<slot>top|dwn|glv|sho|met|ear|nek|wrs|rir|ril)\.mdl$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex ModelPathRegex();

    public static EquipmentRaceActivationTarget ParseTarget(string gamePath)
    {
        var normalized = PenumbraV4Writer.NormalizeGamePath(gamePath).ToLowerInvariant();
        var match = ModelPathRegex().Match(normalized);
        var race = CharacterRaceCatalog.FromCode(match.Groups["race"].Value);
        if (!match.Success || race is null || match.Groups["set"].Value != match.Groups["modelset"].Value)
            throw new InvalidDataException($"'{gamePath}' is not an exact player equipment/accessory model path.");
        var accessory = match.Groups["kind"].Value == "accessory";
        var setCode = match.Groups["set"].Value;
        if (accessory != (setCode[0] == 'a'))
            throw new InvalidDataException($"'{gamePath}' has mismatched equipment/accessory identifiers.");
        var slot = match.Groups["slot"].Value;
        var (slotName, bitOffset, slotAccessory) = slot switch
        {
            "met" => ("Head", 0, false), "top" => ("Body", 2, false),
            "glv" => ("Hands", 4, false), "dwn" => ("Legs", 6, false),
            "sho" => ("Feet", 8, false), "ear" => ("Ears", 0, true),
            "nek" => ("Neck", 2, true), "wrs" => ("Wrists", 4, true),
            "rir" => ("RFinger", 6, true), "ril" => ("LFinger", 8, true),
            _ => throw new InvalidDataException($"Unsupported EQDP slot '{slot}'."),
        };
        if (accessory != slotAccessory)
            throw new InvalidDataException($"'{gamePath}' uses a slot that belongs to a different EQDP table.");
        return new EquipmentRaceActivationTarget(normalized, race,
            ushort.Parse(setCode.AsSpan(1), CultureInfo.InvariantCulture), slotName, accessory, bitOffset);
    }

    /// <summary>Read the unmodified SqPack EQDP table. Header: identifier, entries per
    /// block, block count, ushort offsets in entry units. Omitted blocks are all zeros.
    /// This is deliberately a read-only, bounds-checked parser.</summary>
    public static ushort ReadGameEntry(ReadOnlySpan<byte> table, ushort setId)
    {
        if (table.Length < 6) throw new InvalidDataException("The game EQDP table header is truncated.");
        var blockSize = BinaryPrimitives.ReadUInt16LittleEndian(table[2..]);
        var blockCount = BinaryPrimitives.ReadUInt16LittleEndian(table[4..]);
        var dataStart = 6 + 2 * blockCount;
        if (blockSize == 0 || blockCount == 0 || dataStart > table.Length)
            throw new InvalidDataException("The game EQDP table has an invalid block table.");
        var blockIndex = setId / blockSize;
        if (blockIndex >= blockCount) return 0; // same as game's default expanded table
        var blockOffset = BinaryPrimitives.ReadUInt16LittleEndian(table[(6 + 2 * blockIndex)..]);
        if (blockOffset == ushort.MaxValue) return 0; // omitted/collapsed block
        var start = dataStart + 2 * blockOffset;
        if (start + 2 * blockSize > table.Length)
            throw new InvalidDataException("The game EQDP table references a truncated data block.");
        return BinaryPrimitives.ReadUInt16LittleEndian(table[(start + 2 * (setId % blockSize))..]);
    }

    /// <summary>Keep the actual effective target material bit and set only that exact
    /// race/slot model bit. Penumbra applies EQDP entries per identifier/slot; unrelated slots and
    /// races are never written. Unknown competing settings fail closed instead of guessing.</summary>
    public static JsonObject? BuildManipulation(PenumbraV4Document document, string sourceGroupKey,
        string sourceOptionKey, EquipmentRaceActivationTarget target, ushort? gameDefault,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? activeSettings)
    {
        if (!target.NeedsActivation) return null;
        var sourceGroup = document.GetGroup(sourceGroupKey);
        var sourceOption = document.GetOption(sourceGroup, sourceOptionKey);

        var selected = BuildSelectedStates(document, sourceGroup, sourceOption, target, activeSettings);
        bool? IsSelected(V4OptionInfo option) => selected.TryGetValue(option.Node, out var enabled) ? enabled : null;
        var settingIds = document.Groups.SelectMany(group => group.Options)
            .Where(option => option.Id.HasValue).GroupBy(option => option.Id!.Value)
            .ToDictionary(group => group.Key, group => group.Count() == 1 ? IsSelected(group.Single()) : null);

        bool? Evaluate(JsonNode? condition)
        {
            if (condition is null) return true;
            if (condition is not JsonObject node) return null;
            var type = PenumbraV4Document.ReadString(node, "Type");
            switch (type)
            {
                case "True": return true;
                case "False": return false;
                case "Setting":
                    return PenumbraV4Document.ReadGuid(node, "Setting") is Guid id && settingIds.TryGetValue(id, out var state) ? state : null;
                case "Not": return Evaluate(PenumbraV4Document.FindProperty(node, "Condition")) is bool result ? !result : null;
                case "And":
                case "Or":
                {
                    if (PenumbraV4Document.FindProperty(node, "Conditions") is not JsonArray conditions) return null;
                    var states = conditions.Select(Evaluate).ToArray();
                    var and = type == "And";
                    if (states.Contains(and ? false : true)) return !and;
                    return states.Any(state => !state.HasValue) ? null : and;
                }
                case "AnySetting":
                {
                    if (PenumbraV4Document.FindProperty(node, "Options") is not JsonArray options) return null;
                    var states = options.Select(option => option is JsonValue value && value.TryGetValue<string>(out var text)
                        && Guid.TryParse(text, out var id) && settingIds.TryGetValue(id, out var enabled) ? enabled : null).ToArray();
                    if (states.Contains(true)) return true;
                    return states.Any(state => !state.HasValue) ? null : false;
                }
                default: return null;
            }
        }

        var unresolved = new List<(bool Material, string Source)>();
        bool? ResolveContainer(JsonObject container, bool? isActive, string description)
        {
            if (isActive == false) return null;
            var material = ReadMaterial(container, target);
            if (!material.HasValue) return null;
            if (!isActive.HasValue) { unresolved.Add((material.Value, description)); return null; }
            return material;
        }

        bool Confirm(bool material)
        {
            if (unresolved.Any(item => item.Material != material))
                throw new InvalidDataException($"Cannot preserve the c{target.Race.Code} {target.Slot} material flag for set {target.SetId:D4}: competing EQDP settings could not be resolved ({string.Join(", ", unresolved.Select(item => item.Source).Distinct())}). Enable or choose the intended Penumbra option settings and retry.");
            return material;
        }

        // Penumbra applies groups by descending priority, later group first on a tie.
        // Within a Multi group option priority wins; Single uses one selected option.
        foreach (var (group, _) in document.Groups.Select((group, index) => (group, index))
                     .OrderByDescending(pair => PenumbraV4Document.ReadInt(pair.group.Node, "Priority") ?? 0)
                     .ThenByDescending(pair => pair.index))
        {
            var isSource = ReferenceEquals(group.Node, sourceGroup.Node);
            if (!isSource && IsCurrentTargetSelector(group, target)) continue; // new variant replaces this selector
            var groupActive = isSource ? true : Evaluate(PenumbraV4Document.FindProperty(group.Node, "Condition"));
            if (groupActive == false) continue;
            if (string.Equals(group.Type, "Combining", StringComparison.OrdinalIgnoreCase))
            {
                if (PenumbraV4Document.FindProperty(group.Node, "Containers") is not JsonArray containers) continue;
                var canResolve = groupActive == true && group.Options.Count < 31;
                var mask = 0;
                for (var i = 0; i < group.Options.Count; i++)
                {
                    var option = group.Options[i];
                    var enabled = And(IsSelected(option), Evaluate(PenumbraV4Document.FindProperty(option.Node, "Condition")));
                    if (!enabled.HasValue) canResolve = false;
                    else if (enabled.Value && i < 31) mask |= 1 << i;
                }
                if (canResolve && mask < containers.Count && containers[mask] is JsonObject resolved)
                {
                    if (ResolveContainer(resolved, true, group.Name) is bool material)
                        return CreateManipulation(target, Confirm(material));
                }
                else foreach (var possible in containers.OfType<JsonObject>())
                    ResolveContainer(possible, null, group.Name);
                continue;
            }
            if (string.Equals(group.Type, "Imc", StringComparison.OrdinalIgnoreCase)) continue;
            foreach (var option in group.Options.OrderByDescending(option => PenumbraV4Document.ReadInt(option.Node, "Priority") ?? 0))
            {
                var chosenSource = isSource && ReferenceEquals(option.Node, sourceOption.Node);
                var current = chosenSource ? true : And(groupActive, And(IsSelected(option), Evaluate(PenumbraV4Document.FindProperty(option.Node, "Condition"))));
                if (ResolveContainer(option.Node, current, $"{group.Name} / {option.Name}") is bool material)
                    return CreateManipulation(target, Confirm(material));
            }
        }

        if (PenumbraV4Document.FindProperty(document.Root, "DefaultData") is JsonObject defaults
            && ReadMaterial(defaults, target) is bool defaultMaterial)
            return CreateManipulation(target, Confirm(defaultMaterial));
        if (!gameDefault.HasValue)
            throw new InvalidDataException($"The original game EQDP entry for c{target.Race.Code} {target.Slot} set {target.SetId:D4} was unavailable; RavaFit will not guess its material flag.");
        return CreateManipulation(target, Confirm((gameDefault.Value & target.MaterialBit) != 0));
    }

    private static bool? And(bool? a, bool? b) => a == false || b == false ? false : a == true && b == true ? true : null;

    private static bool IsCurrentTargetSelector(V4GroupInfo group, EquipmentRaceActivationTarget target)
        => string.Equals(PenumbraV4Document.ReadString(group.Node, "Description"), $"RavaFit racial model: {target.GamePath}", StringComparison.OrdinalIgnoreCase);

    private static Dictionary<JsonObject, bool?> BuildSelectedStates(PenumbraV4Document document,
        V4GroupInfo sourceGroup, V4OptionInfo sourceOption, EquipmentRaceActivationTarget target,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? activeSettings)
    {
        var selected = new Dictionary<JsonObject, bool?>(ReferenceEqualityComparer.Instance);
        foreach (var group in document.Groups)
        {
            var isSource = ReferenceEquals(group.Node, sourceGroup.Node);
            var single = string.Equals(group.Type, "Single", StringComparison.OrdinalIgnoreCase);
            var activeNames = activeSettings?.FirstOrDefault(pair => string.Equals(pair.Key, group.Name, StringComparison.OrdinalIgnoreCase)
                || string.Equals(pair.Key, group.StableKey, StringComparison.OrdinalIgnoreCase)).Value;
            var ambiguousNames = group.Options.GroupBy(option => option.Name, StringComparer.OrdinalIgnoreCase).Any(options => options.Count() > 1)
                || document.Groups.Count(other => string.Equals(other.Name, group.Name, StringComparison.OrdinalIgnoreCase)) > 1;
            foreach (var option in group.Options)
            {
                bool? state = activeNames is null || ambiguousNames ? null
                    : activeNames.Any(name => string.Equals(name, option.Name, StringComparison.OrdinalIgnoreCase) || string.Equals(name, option.StableKey, StringComparison.OrdinalIgnoreCase));
                if (single && group.Options.Count == 1) state = true;
                if (isSource && (single || ReferenceEquals(option.Node, sourceOption.Node)))
                    state = ReferenceEquals(option.Node, sourceOption.Node);
                if (!isSource && IsCurrentTargetSelector(group, target))
                    state = false;
                selected[option.Node] = state;
            }
        }
        return selected;
    }

    private static bool? ReadMaterial(JsonObject container, EquipmentRaceActivationTarget target)
    {
        if (PenumbraV4Document.FindProperty(container, "Manipulations") is not JsonArray entries) return null;
        bool? result = null;
        foreach (var entry in entries.OfType<JsonObject>())
        {
            if (!string.Equals(PenumbraV4Document.ReadString(entry, "Type"), "Eqdp", StringComparison.OrdinalIgnoreCase)
                || PenumbraV4Document.FindProperty(entry, "Manipulation") is not JsonObject payload
                || !MatchesTarget(payload, target)) continue;
            if (ReadUInt16(PenumbraV4Document.FindProperty(payload, "Entry")) is not ushort flags || flags > 1023)
                throw new InvalidDataException($"The EQDP entry for c{target.Race.Code} {target.Slot} set {target.SetId:D4} is invalid.");
            var material = (flags & target.MaterialBit) != 0;
            if (result.HasValue && result.Value != material)
                throw new InvalidDataException("One Penumbra option contains conflicting EQDP material flags.");
            result = material;
        }
        return result;
    }

    public static bool MatchesTarget(JsonObject payload, EquipmentRaceActivationTarget target)
        => ReadUInt16(PenumbraV4Document.FindProperty(payload, "SetId")) == target.SetId
           && string.Equals(PenumbraV4Document.ReadString(payload, "Gender"), target.Race.Gender, StringComparison.OrdinalIgnoreCase)
           && string.Equals((PenumbraV4Document.ReadString(payload, "Race") ?? "").Replace(" ", "").Replace("'", ""), target.MetaRace, StringComparison.OrdinalIgnoreCase)
           && string.Equals(PenumbraV4Document.ReadString(payload, "Slot"), target.Slot, StringComparison.OrdinalIgnoreCase);

    private static ushort? ReadUInt16(JsonNode? node)
    {
        if (node is not JsonValue value) return null;
        if (value.TryGetValue<ushort>(out var number)) return number;
        if (value.TryGetValue<int>(out var signed) && signed is >= 0 and <= ushort.MaxValue) return (ushort)signed;
        if (value.TryGetValue<uint>(out var unsigned) && unsigned <= ushort.MaxValue) return (ushort)unsigned;
        return value.TryGetValue<string>(out var raw)
            && ushort.TryParse(raw, NumberStyles.None, CultureInfo.InvariantCulture, out var parsed) ? parsed : null;
    }

    private static JsonObject CreateManipulation(EquipmentRaceActivationTarget target, bool material)
        => new()
        {
            ["Type"] = "Eqdp",
            ["Manipulation"] = new JsonObject
            {
                ["Gender"] = target.Race.Gender,
                ["Race"] = target.MetaRace,
                ["SetId"] = (int)target.SetId,
                ["Slot"] = target.Slot,
                ["Entry"] = (int)(target.ModelBit | (material ? target.MaterialBit : 0)),
            },
        };
}
