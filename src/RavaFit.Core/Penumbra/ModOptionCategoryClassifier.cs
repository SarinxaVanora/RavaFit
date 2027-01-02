using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Penumbra;

/// <summary>Classifies actual option payloads for browsing only. Never changes eligibility for removal.</summary>
public static partial class ModOptionCategoryClassifier
{
    [GeneratedRegex("[^a-z0-9]+", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex Separators();

    private sealed class Evidence
    {
        public bool Model, Material, Animation, SoundVfx, Rig, Attribute, OtherManipulation, OtherFiles;
        public bool Any => Model || Material || Animation || SoundVfx || Rig || Attribute || OtherManipulation || OtherFiles;
        public bool OnlyMaterials => Material && !(Model || Rig || Attribute || OtherFiles);
        public bool OnlyAttributes => Attribute && !(Model || Material || Rig || OtherFiles);
    }

    public static IReadOnlyList<ModOptionCategory> ClassifyGroup(V4GroupInfo group, string? pageName = null)
    {
        var evidence = group.Options.Select(option => ReadEvidence(group, option)).ToArray();
        var categories = group.Options.Select((option, index) => Classify(group, option, evidence[index], pageName)).ToArray();
        // Empty Default/Off options still belong to their actual group, but never guess when
        // sibling payloads clearly belong to different categories or have no recognizable category.
        var known = categories.Where(category => category != ModOptionCategory.Other).Distinct().ToArray();
        if (known.Length == 1 && !categories.Where((category, index) => category == ModOptionCategory.Other && evidence[index].Any).Any())
            for (var i = 0; i < categories.Length; i++)
                if (categories[i] == ModOptionCategory.Other && !evidence[i].Any)
                    categories[i] = known[0];
        return categories;
    }

    private static ModOptionCategory Classify(V4GroupInfo group, V4OptionInfo option, Evidence facts, string? pageName)
    {
        var groupName = Tokens(group.Name);
        var page = Tokens(pageName);
        var optionName = Tokens(option.Name);
        var groupDescription = PenumbraV4Writer.ReadInternalMarker(group.Node) ?? string.Empty;
        var optionDescription = ReadString(option.Node, "Description") ?? string.Empty;
        var explicitVisibility = groupDescription.StartsWith("RavaFit visibility control:", StringComparison.OrdinalIgnoreCase)
            || groupDescription.StartsWith("RavaFit attribute visibility:", StringComparison.OrdinalIgnoreCase)
            || HasWord(groupName, "visibility", "hide", "show", "hidden")
            || HasWord(page, "visibility")
            || (HasWord(groupName, "toggle", "toggles") && group.Options.Count >= 2
                && group.Options.All(candidate => Tokens(candidate.Name).Trim() is "on" or "off" or "enabled" or "disabled" or "show" or "hide"));
        var textureGroup = HasWord(groupName, "texture", "textures", "material", "materials", "color", "colors", "colour", "colours", "dye", "dyes", "pattern", "patterns")
            || HasWord(page, "textures", "materials", "colors", "colours");
        var raceGroup = HasWord(groupName, "race", "races", "racial", "gender", "genders", "sex", "sexes")
            || HasWord(page, "race", "races", "racial", "gender", "genders");
        var bodyGroup = HasWord(groupName, "size", "sizes", "bust", "boob", "boobs", "breast", "breasts", "butt", "hips")
            || HasPhrase(groupName, "body type", "body shape", "body variant", "body variants", "body size", "body sizes", "body choice", "body preset")
            || HasWord(page, "sizes") || HasPhrase(page, "body sizes", "body variants", "body shape");
        var bodyVariantName = HasWord(optionName, "yab", "bibo", "tbse", "neolithe", "neobelly", "rue", "otopop", "xqb", "chonk", "doll", "ubimbo")
            || HasPhrase(optionName, "watermelon crusher", "small butt", "large butt")
            || LooksLikeSize(optionName);
        var namedRace = HasWord(optionName, "midlander", "highlander", "elezen", "miqote", "lalafell", "roegadyn", "hrothgar", "viera", "hyur", "male", "female")
            || HasPhrase(optionName, "au ra", "miqo te");
        var namedVisibility = HasWord(optionName, "hide", "show", "hidden", "visible")
            || HasPhrase(Tokens(optionDescription), "show or hide");
        var mediaWords = Tokens(group.Name + " " + option.Name);

        if (facts.Animation) return ModOptionCategory.Animation; // An animation with its own sound/VFX is still an animation.
        if (facts.SoundVfx && !facts.Model && !facts.Material) return ModOptionCategory.SoundVfx;
        if (explicitVisibility) return ModOptionCategory.Visibility;
        // Mixed IMC material/attribute entries cannot be classified from their type alone.
        if (facts.OnlyAttributes || (namedVisibility && !facts.OnlyMaterials)) return ModOptionCategory.Visibility;
        if (facts.Model && raceGroup) return ModOptionCategory.RaceGender;
        if (facts.Model && (bodyGroup || bodyVariantName)) return ModOptionCategory.BodyVariants;
        if (facts.OnlyMaterials || (textureGroup && !facts.Attribute && (facts.Any || !bodyGroup && !raceGroup))) return ModOptionCategory.TexturesMaterials;
        if (facts.Model && namedRace) return ModOptionCategory.RaceGender;
        if (facts.Rig && !facts.Model && !facts.Material && !facts.Attribute) return ModOptionCategory.RaceGender;
        if (!facts.Any)
        {
            if (raceGroup) return ModOptionCategory.RaceGender;
            if (bodyGroup) return ModOptionCategory.BodyVariants;
            if (textureGroup) return ModOptionCategory.TexturesMaterials;
            if (HasWord(mediaWords, "animation", "animations", "emote", "emotes")) return ModOptionCategory.Animation;
            if (HasWord(mediaWords, "sound", "sounds", "sfx", "audio", "vfx")) return ModOptionCategory.SoundVfx;
        }
        return ModOptionCategory.Other;
    }

    private static Evidence ReadEvidence(V4GroupInfo group, V4OptionInfo option)
    {
        var result = new Evidence();
        VisitPayload(option.Node, result);
        if (string.Equals(group.Type, "Imc", StringComparison.OrdinalIgnoreCase))
        {
            var entry = PenumbraV4Document.FindProperty(option.Node, "Entry") as JsonObject ?? option.Node;
            var defaults = PenumbraV4Document.FindProperty(group.Node, "DefaultEntry") as JsonObject;
            ReadImcEntry(entry, defaults, result);
            if (ReadBool(group.Node, "OnlyAttributes"))
            {
                result.Attribute = true;
                result.Material = false;
            }
        }
        return result;
    }

    private static void VisitPayload(JsonNode? node, Evidence facts)
    {
        if (node is JsonArray array)
        {
            foreach (var item in array) VisitPayload(item, facts);
            return;
        }
        if (node is not JsonObject obj) return;
        foreach (var pair in obj)
        {
            if ((pair.Key.Equals("Files", StringComparison.OrdinalIgnoreCase) || pair.Key.Equals("FileSwaps", StringComparison.OrdinalIgnoreCase))
                && pair.Value is JsonObject mappings)
            {
                foreach (var mapping in mappings)
                {
                    var gamePath = mapping.Key;
                    // The redirect's destination game path defines its resource type, not arbitrary text or filename aliases.
                    if (Ends(gamePath, ".mdl")) facts.Model = true;
                    else if (Ends(gamePath, ".tex", ".mtrl")) facts.Material = true;
                    else if (Ends(gamePath, ".pap", ".tmb")) facts.Animation = true;
                    else if (Ends(gamePath, ".scd", ".avfx", ".atex")) facts.SoundVfx = true;
                    else if (Ends(gamePath, ".sklb", ".skp")) facts.Rig = true;
                    else facts.OtherFiles = true;
                }
            }
            else if (pair.Key.Equals("Manipulations", StringComparison.OrdinalIgnoreCase) && pair.Value is JsonArray manipulations)
            {
                foreach (var manipulation in manipulations.OfType<JsonObject>())
                {
                    var type = ReadString(manipulation, "Type")?.ToLowerInvariant();
                    var entry = PenumbraV4Document.FindProperty(manipulation, "Manipulation") as JsonObject;
                    switch (type)
                    {
                        case "atr":
                            facts.Attribute = true;
                            break;
                        case "imc":
                            if (entry is not null)
                                ReadImcEntry(PenumbraV4Document.FindProperty(entry, "Entry") as JsonObject ?? entry, null, facts);
                            break;
                        case "est": case "eqdp":
                            facts.Rig = true;
                            break;
                        default:
                            facts.OtherManipulation = true;
                            break;
                    }
                }
            }
            else VisitPayload(pair.Value, facts);
        }
    }

    private static void ReadImcEntry(JsonObject entry, JsonObject? baseline, Evidence facts)
    {
        var mask = PenumbraV4Document.FindProperty(entry, "AttributeMask");
        var material = PenumbraV4Document.FindProperty(entry, "MaterialId");
        var baseMask = baseline is null ? null : PenumbraV4Document.FindProperty(baseline, "AttributeMask");
        var baseMaterial = baseline is null ? null : PenumbraV4Document.FindProperty(baseline, "MaterialId");
        if (mask is not null && (baseMask is null || !JsonNode.DeepEquals(mask, baseMask))) facts.Attribute = true;
        if (material is not null && (baseMaterial is null || !JsonNode.DeepEquals(material, baseMaterial))) facts.Material = true;
        if (mask is null && material is null) facts.OtherManipulation = true;
    }

    private static string Tokens(string? text)
        => " " + Separators().Replace(text ?? string.Empty, " ").Trim().ToLowerInvariant() + " ";

    private static bool HasWord(string tokens, params string[] words) => words.Any(word => tokens.Contains($" {word} ", StringComparison.Ordinal));
    private static bool HasPhrase(string tokens, params string[] phrases) => HasWord(tokens, phrases);

    private static bool LooksLikeSize(string tokens)
        => tokens.Trim() is "xs" or "s" or "m" or "l" or "xl" or "xxl" or "small" or "medium" or "large" or "extra small" or "extra large";

    private static bool Ends(string path, params string[] suffixes)
        => suffixes.Any(suffix => path.EndsWith(suffix, StringComparison.OrdinalIgnoreCase));

    private static string? ReadString(JsonObject node, string key)
        => PenumbraV4Document.FindProperty(node, key) is JsonValue value && value.TryGetValue<string>(out var text) ? text : null;
    private static bool ReadBool(JsonObject node, string key)
        => PenumbraV4Document.FindProperty(node, key) is JsonValue value && value.TryGetValue<bool>(out var flag) && flag;
}
