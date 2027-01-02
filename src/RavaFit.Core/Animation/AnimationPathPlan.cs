using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Animation;

/// <summary>Plan exact, race-specific PAP redirects without guessing a fallback actor or animation.</summary>
public static partial class AnimationPathPlan
{
    [GeneratedRegex(@"^chara/human/c(?<race>\d{4})/animation/a0001/(?<relative>.+\.pap)$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex PlayerPapRegex();

    public static string Normalize(string path) => path.Trim().Replace('\\', '/').TrimStart('/').ToLowerInvariant();

    public static string? RaceCode(string path)
    {
        var normalized = Normalize(path);
        var match = PlayerPapRegex().Match(normalized);
        return match.Success && !normalized.Contains("/mt_", StringComparison.Ordinal)
            && !match.Groups["relative"].Value.Split('/').Any(segment => segment is "." or ".." or "")
            && CharacterRaceCatalog.FromCode(match.Groups["race"].Value) is not null
            ? match.Groups["race"].Value : null;
    }

    public static string RewriteRace(string source, string targetRace)
    {
        if (RaceCode(source) is null || CharacterRaceCatalog.FromCode(targetRace) is null)
            throw new InvalidDataException($"Cannot rewrite unsupported player animation '{source}' to c{targetRace}.");
        var normalized = Normalize(source);
        var match = PlayerPapRegex().Match(normalized);
        return normalized[..match.Groups["race"].Index] + targetRace + normalized[(match.Groups["race"].Index + 4)..];
    }

    /// <summary>Default to the same PAP family on the exact target race. Explicit alternatives must have one
    /// unambiguous corresponding phase per source; never silently replace a different path or race.</summary>
    public static IReadOnlyDictionary<string, string> Build(
        IEnumerable<string> sourcePaths, string sourceRace, string targetRace,
        IEnumerable<string>? explicitTargetPaths = null, Func<string, bool>? exists = null)
    {
        if (CharacterRaceCatalog.FromCode(sourceRace) is null || CharacterRaceCatalog.FromCode(targetRace) is null)
            throw new InvalidDataException("The source or target player race is unsupported.");
        var sources = sourcePaths.Select(Normalize).Distinct(StringComparer.Ordinal).ToArray();
        if (sources.Length == 0 || sources.Any(path => RaceCode(path) != sourceRace))
            throw new InvalidDataException("The selected source animations do not all belong to the selected source race.");
        var result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (explicitTargetPaths is null)
        {
            foreach (var path in sources) result.Add(path, RewriteRace(path, targetRace));
        }
        else
        {
            var targets = explicitTargetPaths.Select(Normalize).Distinct(StringComparer.Ordinal).ToArray();
            if (targets.Length == 0 || targets.Any(path => RaceCode(path) != targetRace))
                throw new InvalidDataException("The chosen target animation family has no exact variant for the selected target race.");
            // Selecting the same family may contain multiple PAPs per phase (e.g. movement families).
            var targetSet = targets.ToHashSet(StringComparer.OrdinalIgnoreCase);
            if (sources.Length == targets.Length && sources.All(source => targetSet.Contains(RewriteRace(source, targetRace))))
            {
                foreach (var path in sources) result.Add(path, RewriteRace(path, targetRace));
            }
            else if (sources.Length == 1 && targets.Length == 1)
            {
                // A mod with one mapped animation can deliberately replace one chosen target animation.
                result.Add(sources[0], targets[0]);
            }
            else
            {
                var byPhase = targets.GroupBy(Phase).ToDictionary(group => group.Key, group => group.ToArray());
                if (sources.Length != targets.Length || sources.GroupBy(Phase).Any(group => group.Count() != 1)
                    || byPhase.Values.Any(group => group.Length != 1) || sources.Any(path => !byPhase.ContainsKey(Phase(path))))
                    throw new InvalidDataException("Source and target animations have different or ambiguous PAP phases. Choose a matching start/loop/end family so each redirect is explicit.");
                foreach (var source in sources) result.Add(source, byPhase[Phase(source)][0]);
            }
        }
        if (result.Values.Distinct(StringComparer.OrdinalIgnoreCase).Count() != result.Count)
            throw new InvalidDataException("More than one source animation would replace the same target PAP.");
        if (exists is not null)
        {
            var missing = result.Values.Where(path => !exists(path)).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
            if (missing.Length != 0)
                throw new FileNotFoundException("The selected target race does not have these exact PAPs in game data. Select a target animation with an available variant; no shared-race fallback will be modified: " + string.Join(", ", missing));
        }
        return result;
    }

    public static bool IsStartup(string path) => Normalize(path).EndsWith("_start.pap", StringComparison.Ordinal);
    public static bool IsLoop(string path) => Normalize(path).EndsWith("_loop.pap", StringComparison.Ordinal);

    /// <summary>Startup can be omitted only when a real continuing animation is present.</summary>
    public static string[] SelectSourcePhases(IEnumerable<string> paths, bool ignoreStartup)
    {
        var source = paths.Select(Normalize).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (!ignoreStartup || !source.Any(IsStartup)) return source;
        var loops = source.Where(IsLoop).ToArray();
        if (loops.Length == 0)
            throw new InvalidDataException("This animation has no continuing movement to port without its startup.");
        return loops;
    }

    /// <summary>Match the selected animation's actual phases against a complete named destination.
    /// Extra destination phases are not overwritten; a source startup can only replace a startup.
    /// A loop-only source may replace a loop even when the destination has its own startup.
    /// Multiple possible matching PAPs are never resolved by arbitrary enumeration order.</summary>
    public static IReadOnlyDictionary<string, string> BuildFamily(
        IEnumerable<string> sourcePaths, string sourceRace, string targetRace,
        IEnumerable<string>? explicitTargetPaths = null, bool ignoreStartup = false,
        Func<string, bool>? exists = null, bool requireLoopDestination = false)
    {
        var sources = SelectSourcePhases(sourcePaths, ignoreStartup);
        if (explicitTargetPaths is null)
        {
            var same = Build(sources, sourceRace, targetRace, null, exists);
            if (requireLoopDestination && !same.Values.Any(IsLoop))
                throw new InvalidDataException("Choose an animation that repeats in the game.");
            return same;
        }
        var targets = explicitTargetPaths.Select(Normalize).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (requireLoopDestination && !sources.Any(IsLoop))
            targets = targets.Where(IsLoop).ToArray();
        if (sources.Length == 0 || sources.Any(path => RaceCode(path) != sourceRace)
            || targets.Length == 0 || targets.Any(path => RaceCode(path) != targetRace))
            throw new InvalidDataException("The selected animation has no compatible source or destination.");
        var available = targets.ToHashSet(StringComparer.OrdinalIgnoreCase);
        var result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var source in sources)
        {
            var exact = RewriteRace(source, targetRace);
            if (available.Remove(exact)) result[source] = exact;
        }
        foreach (var source in sources.Where(path => !result.ContainsKey(path))
            .OrderBy(path => Phase(path).EndsWith(":single", StringComparison.Ordinal) ? 1 : 0))
        {
            var candidates = available.Where(path => MatchFamilyPhase(source, path)).ToArray();
            var exactPhase = candidates.Where(path => Phase(source) == Phase(path)).ToArray();
            if (exactPhase.Length > 0) candidates = exactPhase;
            // Prefer the same resident/job directory when several roles share a phase.
            var sameRoot = candidates.Where(path => FamilyRoot(source) == FamilyRoot(path)).ToArray();
            if (sameRoot.Length > 0) candidates = sameRoot;
            if (candidates.Length != 1)
                throw new InvalidDataException("The destination cannot match every part of the selected animation unambiguously.");
            result[source] = candidates[0];
            available.Remove(candidates[0]);
        }
        if (exists is not null && result.Values.Any(path => !exists(path)))
            throw new FileNotFoundException("A required destination animation is not available.");
        if (requireLoopDestination && !result.Values.Any(IsLoop))
            throw new InvalidDataException("Choose an animation that repeats in the game.");
        return result;
    }

    public static IReadOnlyDictionary<string, string>? TryBuildFamily(
        IEnumerable<string> sourcePaths, string sourceRace, string targetRace,
        IEnumerable<string>? explicitTargetPaths, bool ignoreStartup, out string reason,
        Func<string, bool>? exists = null, Action<string, string>? validatePair = null, bool requireLoopDestination = false)
    {
        try
        {
            var plan = BuildFamily(sourcePaths, sourceRace, targetRace, explicitTargetPaths, ignoreStartup, exists, requireLoopDestination);
            if (validatePair is not null)
                foreach (var pair in plan) validatePair(pair.Key, pair.Value);
            reason = string.Empty;
            return plan;
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException)
        {
            reason = ex.Message;
            return null;
        }
    }

    public static string FamilyKey(string path)
    {
        var name = Normalize(path);
        var relative = PlayerPapRegex().Match(name).Groups["relative"].Value;
        foreach (var phase in new[] { "_start.pap", "_loop.pap", "_end.pap", "_stop.pap" })
            if (relative.EndsWith(phase, StringComparison.Ordinal)) return relative[..^phase.Length];
        return relative;
    }

    private static string FamilyRoot(string path)
        => PlayerPapRegex().Match(Normalize(path)).Groups["relative"].Value.Split('/')[0];

    private static bool MatchFamilyPhase(string source, string target)
    {
        if (PathRole(source) != PathRole(target)) return false;
        var sourcePhase = Phase(source);
        var targetPhase = Phase(target);
        if (sourcePhase == targetPhase) return true;
        // A single authored motion can replace a continuing loop, but cannot
        // be silently installed as only the startup or ending of an emote.
        return sourcePhase.EndsWith(":single", StringComparison.Ordinal)
            && targetPhase.EndsWith(":loop", StringComparison.Ordinal);
    }

    /// <summary>Use the same redirect and optional PAP compatibility rules when presenting choices
    /// and when converting. An incompatible candidate is not an exceptional UI event.</summary>
    public static IReadOnlyDictionary<string, string>? TryBuildCompatible(
        IEnumerable<string> sourcePaths, string sourceRace, string targetRace,
        IEnumerable<string>? explicitTargetPaths, out string reason,
        Func<string, bool>? exists = null, Action<string, string>? validatePair = null)
    {
        try
        {
            var plan = Build(sourcePaths, sourceRace, targetRace, explicitTargetPaths, exists);
            if (validatePair is not null)
                foreach (var pair in plan) validatePair(pair.Key, pair.Value);
            reason = string.Empty;
            return plan;
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException)
        {
            reason = ex.Message;
            return null;
        }
    }

    public static string PathRole(string path)
    {
        var normalized = Normalize(path);
        var file = Path.GetFileName(normalized);
        if (normalized.Contains("/emote_ajust/", StringComparison.Ordinal)) return "adjustment";
        if (file.StartsWith("u_", StringComparison.Ordinal)) return "upper";
        if (file.StartsWith("add_", StringComparison.Ordinal)) return "additive";
        if (file.StartsWith("j_", StringComparison.Ordinal)) return "ground";
        if (file.StartsWith("s_", StringComparison.Ordinal)) return "chair";
        if (file.StartsWith("b_", StringComparison.Ordinal)) return "battle";
        return "full";
    }

    private static string Phase(string path)
    {
        // Preserve standing, upper-body, additive, seated and adjustment roles.
        var role = PathRole(path) + ":";
        foreach (var phase in new[] { "start", "loop", "end", "stop" })
            if (path.EndsWith("_" + phase + ".pap", StringComparison.Ordinal)) return role + phase;
        return role + "single";
    }

    public static void ReplaceMappings(JsonObject mappings, IEnumerable<(string OldKey, string? NewKey, JsonNode? Value)> changes)
    {
        var snapshot = changes.ToArray();
        // Remove ALL selected/obsolete keys before adding any target. Otherwise a pre-existing
        // target-race mapping will collide with or erase the newly converted source mapping.
        foreach (var change in snapshot) mappings.Remove(change.OldKey);
        foreach (var change in snapshot)
            if (change.NewKey is not null && change.Value is not null) SetMapping(mappings, change.NewKey, change.Value);
    }

    public static void ValidateGeneratedMappings(JsonNode metadata, IEnumerable<string> expectedTargets, Func<string, bool> convertedFileExists)
    {
        var expected = expectedTargets.Select(Normalize).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var found = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void Visit(JsonNode node)
        {
            if (node is JsonArray array)
            {
                foreach (var child in array) if (child is not null) Visit(child);
                return;
            }
            if (node is not JsonObject obj) return;
            foreach (var property in obj)
            {
                if (property.Value is JsonObject mappings && (property.Key.Equals("Files", StringComparison.OrdinalIgnoreCase)
                    || property.Key.Equals("FileSwaps", StringComparison.OrdinalIgnoreCase)))
                {
                    foreach (var pair in mappings)
                    {
                        if (RaceCode(pair.Key) is null) continue;
                        var key = Normalize(pair.Key);
                        if (!property.Key.Equals("Files", StringComparison.OrdinalIgnoreCase) || !expected.Contains(key)
                            || pair.Value is not JsonValue value || !value.TryGetValue<string>(out var relative)
                            || !Normalize(relative).StartsWith("ravafit/animationport/" + RaceCode(key) + "/", StringComparison.Ordinal)
                            || !convertedFileExists(relative))
                            throw new InvalidDataException($"Generated animation metadata does not redirect the exact selected target PAP '{key}' to a converted file.");
                        found.Add(key);
                    }
                }
                else if (property.Value is not null) Visit(property.Value);
            }
        }
        Visit(metadata);
        if (!expected.SetEquals(found))
            throw new InvalidDataException("Generated animation metadata is missing one or more selected target PAP redirects.");
    }

    public static void SetMapping(JsonObject mappings, string key, JsonNode value)
    {
        var existingKey = mappings.Select(pair => pair.Key).FirstOrDefault(candidate =>
            string.Equals(Normalize(candidate), Normalize(key), StringComparison.OrdinalIgnoreCase));
        if (existingKey is not null)
        {
            if (mappings[existingKey] is { } existing && !string.Equals(existing.ToJsonString(), value.ToJsonString(), StringComparison.Ordinal))
                throw new InvalidDataException($"Two source animation mappings would both become '{key}'. Choose a different source animation set.");
            mappings.Remove(existingKey);
        }
        mappings[key] = value;
    }
}
