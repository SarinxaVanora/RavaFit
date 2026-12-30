using System.Buffers.Binary;
using System.Text;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Animation;

public sealed record PlayerEmoteTimeline(string Key, int LoadType, int IdMode);
public sealed record PlayerEmoteDefinition(uint RowId, string Name, string Command, IReadOnlyList<PlayerEmoteTimeline> Timelines);
public sealed record PlayerEmoteSelection(string Id, string Name, string SearchText,
    IReadOnlyDictionary<string, IReadOnlyList<string>> PathsByRace);

/// <summary>Resolve named player emotes from actual Emote/ActionTimeline data, rather than from
/// a stale asset manifest. Only existing exact player-body PAPs are returned; no shared-race
/// destination or face/monster/action-set skeleton is guessed.</summary>
public sealed partial class PlayerEmoteCatalogue
{
    private readonly Func<string, bool> _exists;
    private readonly Func<string, byte[]?> _read;
    private readonly string[] _jobRoots;
    private readonly PapLoadTable? _loadTable;
    private readonly Dictionary<string, bool> _presence = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, IReadOnlyList<TimelineReference>> _timelineReferences = new(StringComparer.OrdinalIgnoreCase);

    private sealed record TimelineReference(string Path, bool NestedTimeline);

    public PlayerEmoteCatalogue(Func<string, bool> exists, Func<string, byte[]?> read, IEnumerable<string> actionTimelineKeys, PapLoadTable? loadTable = null)
    {
        _exists = exists;
        _read = read;
        _loadTable = loadTable;
        // Job-specific animation directories are present in ActionTimeline weapon-skill keys.
        // Discover them from the installed sheet, including newly introduced jobs.
        _jobRoots = actionTimelineKeys.SelectMany(key => Normalize(key).Split('/'))
            .Where(segment => JobRoot().IsMatch(segment) && segment != "bt_common")
            .Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    [GeneratedRegex(@"^bt_[a-z0-9]+_[a-z0-9]+$", RegexOptions.CultureInvariant)]
    private static partial Regex JobRoot();

    [GeneratedRegex(@"^chara/human/c(?<race>[0-9]{4})/animation/a0001/(?<relative>.+)\.pap$", RegexOptions.CultureInvariant)]
    private static partial Regex BodyPath();

    [GeneratedRegex(@"(?<=/)c[0-9]{4}(?=/)", RegexOptions.CultureInvariant)]
    private static partial Regex RaceSegment();

    public IReadOnlyList<PlayerEmoteSelection> Resolve(PlayerEmoteDefinition emote)
    {
        var full = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
        var search = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { emote.Name, emote.Command };
        foreach (var timeline in emote.Timelines.Distinct())
        {
            var key = Normalize(timeline.Key);
            if (key.Length == 0 || key.StartsWith("facial/", StringComparison.Ordinal)) continue;
            search.Add(key);
            foreach (var race in CharacterRaceCatalog.All)
            {
                var expandedKey = ExpandRacePlaceholder(key, race.Code);
                // A timeline key is usually its PAP key, but some special emotes are
                // routed through one or more TMB actor-track animation commands.
                foreach (var path in ResolvePapCandidates(expandedKey, race.Code, timeline.LoadType, timeline.IdMode))
                    Add(path, AnimationPathPlan.RaceCode(path)!);
                var tmbPath = TimelinePath(expandedKey);
                if (tmbPath is null) continue;
                foreach (var reference in ReadTimelineTree(tmbPath, race.Code, new HashSet<string>(StringComparer.OrdinalIgnoreCase), 0))
                    foreach (var path in ResolvePapCandidates(reference, race.Code, timeline.LoadType, timeline.IdMode))
                    {
                        // Ordinary resident action/idles and combat PAPs can be nested
                        // timeline setup, not a redirect specific to this emote.
                        if (path.Contains("/resident/", StringComparison.Ordinal)
                            || path.Contains("/ws/", StringComparison.Ordinal)
                            || path.Contains("/ability/", StringComparison.Ordinal)
                            || path.Contains("/magic/", StringComparison.Ordinal)
                            || path.Contains("/limitbreak/", StringComparison.Ordinal))
                            continue;
                        Add(path, AnimationPathPlan.RaceCode(path)!);
                    }
            }
        }
        if (full.Count == 0) return [];

        // Preserve the real complete emote family. Also expose explicit role and phase
        // selections, so a one-PAP mod can deliberately replace a dance loop, or a
        // standing animation without unrelated sitting/additive variants. These are
        // exact subsets, not implied replacements for the entire emote.
        var id = $"emote:{emote.RowId}";
        var selections = new List<PlayerEmoteSelection>();
        var signatures = new HashSet<string>(StringComparer.Ordinal);
        void AddSelection(string selectionId, string name, Dictionary<string, HashSet<string>> paths)
        {
            var ordered = paths.Where(pair => pair.Value.Count > 0).OrderBy(pair => pair.Key, StringComparer.Ordinal)
                .ToDictionary(pair => pair.Key, pair => (IReadOnlyList<string>)pair.Value
                    .OrderBy(PhaseOrder).ThenBy(path => path, StringComparer.Ordinal).ToArray(), StringComparer.OrdinalIgnoreCase);
            var signature = string.Join('|', ordered.Select(pair => $"{pair.Key}:{string.Join(',', pair.Value)}"));
            if (ordered.Count == 0 || !signatures.Add(signature)) return;
            selections.Add(new PlayerEmoteSelection(selectionId, name, string.Join(' ', search), ordered));
        }
        AddSelection(id, emote.Name, full);

        var roles = new Dictionary<string, Dictionary<string, HashSet<string>>>(StringComparer.OrdinalIgnoreCase);
        var logicalPaths = new Dictionary<string, Dictionary<string, HashSet<string>>>(StringComparer.OrdinalIgnoreCase);
        foreach (var (raceCode, paths) in full)
        foreach (var path in paths)
        {
            var relative = BodyPath().Match(path).Groups["relative"].Value;
            var root = relative.Split('/')[0];
            var role = AnimationPathPlan.PathRole(path);
            var roleKey = root == "bt_common" ? role : $"{root}/{role}";
            AddTo(roles, roleKey, raceCode, path);
            var fileKey = RaceSegment().Replace("/" + relative, "{race}").TrimStart('/');
            AddTo(logicalPaths, fileKey, raceCode, path);
        }
        foreach (var (role, paths) in roles.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            AddSelection($"{id}:role:{role}", $"{emote.Name} · {RoleDisplay(role)}", paths);

        foreach (var (logical, paths) in logicalPaths.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            var first = paths.Values.First().First();
            var phase = PhaseName(first);
            var role = AnimationPathPlan.PathRole(first);
            var basename = Path.GetFileNameWithoutExtension(logical);
            var root = logical.Split('/')[0];
            var context = root == "bt_common" ? RoleDisplay(role) : $"{root} · {RoleDisplay(role)}";
            var label = phase is null ? $"{context} · {basename} only" : $"{context} · {phase} only ({basename})";
            AddSelection($"{id}:pap:{logical}", $"{emote.Name} · {label}", paths);
        }
        return selections;

        void Add(string path, string raceCode)
        {
            if (!full.TryGetValue(raceCode, out var paths)) full[raceCode] = paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            paths.Add(path);
        }
    }

    private static void AddTo(Dictionary<string, Dictionary<string, HashSet<string>>> index,
        string key, string race, string path)
    {
        if (!index.TryGetValue(key, out var variants)) index[key] = variants = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
        if (!variants.TryGetValue(race, out var paths)) variants[race] = paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        paths.Add(path);
    }

    private IEnumerable<string> ResolvePapCandidates(string raw, string race, int loadType, int idMode)
    {
        var key = ExpandRacePlaceholder(Normalize(raw), race);
        if (key.Length == 0 || key.StartsWith("facial/", StringComparison.Ordinal) || key.Contains('[')) yield break;
        if (key.StartsWith("human/c", StringComparison.Ordinal)) key = "chara/" + key;
        if (key.EndsWith(".tmb", StringComparison.Ordinal)) key = key[..^4];
        if (key.StartsWith("chara/action/", StringComparison.Ordinal)) key = key["chara/action/".Length..];
        if (!key.EndsWith(".pap", StringComparison.Ordinal)) key += ".pap";

        if (key.StartsWith("chara/", StringComparison.Ordinal))
        {
            if (AnimationPathPlan.RaceCode(key) == race && Exists(key)) yield return key;
            yield break;
        }
        if (key.StartsWith("c", StringComparison.Ordinal) && key.Contains("/animation/", StringComparison.Ordinal))
        {
            var path = "chara/human/" + key;
            if (AnimationPathPlan.RaceCode(path) == race && Exists(path)) yield return path;
            yield break;
        }
        if (key.StartsWith("animation/a0001/", StringComparison.Ordinal)) key = key["animation/a0001/".Length..];
        else if (key.StartsWith("a0001/", StringComparison.Ordinal)) key = key["a0001/".Length..];
        if (key.StartsWith("animation/", StringComparison.Ordinal) || key.StartsWith("facial/", StringComparison.Ordinal)
            || key.StartsWith("mon_sp/", StringComparison.Ordinal) || key.StartsWith("weapon/", StringComparison.Ordinal)
            || !key.Contains('/')) yield break;

        var firstSegment = key.Split('/')[0];
        IEnumerable<string> roots = firstSegment.StartsWith("bt_", StringComparison.Ordinal)
            || firstSegment.StartsWith("ot_", StringComparison.Ordinal)
            ? [string.Empty]
            : loadType == 1 || idMode == 2
                ? _jobRoots
                : loadType is 0 or 2 ? ["bt_common"] : [];
        foreach (var root in roots)
        {
            var relative = root.Length == 0 ? key : root + "/" + key;
            var target = $"chara/human/c{race}/animation/a0001/{relative}";
            // The game can route a nominal actor path to a different physical
            // pack before Penumbra sees it. Catalogue the actual physical PAP.
            string routed;
            try { routed = _loadTable?.Resolve(target) ?? target; }
            catch (InvalidDataException) { continue; }
            if (AnimationPathPlan.RaceCode(routed) is not null && Exists(routed)) yield return routed;
        }
    }

    private IEnumerable<string> ReadTimelineTree(string tmbPath, string race,
        HashSet<string> visited, int depth)
    {
        if (depth >= 6 || !visited.Add(tmbPath)) yield break;
        if (!_timelineReferences.TryGetValue(tmbPath, out var references))
        {
            references = [];
            if (Exists(tmbPath))
            {
                try
                {
                    if (_read(tmbPath) is { } bytes) references = ReadTimelineReferences(bytes);
                }
                catch (Exception ex) when (ex is InvalidDataException or IOException) { }
            }
            _timelineReferences[tmbPath] = references;
        }
        foreach (var reference in references)
        {
            var path = ExpandRacePlaceholder(reference.Path, race);
            if (!reference.NestedTimeline)
            {
                yield return path;
                continue;
            }
            var nested = TimelinePath(path);
            if (nested is not null)
                foreach (var child in ReadTimelineTree(nested, race, visited, depth + 1))
                    yield return child;
        }
    }

    private bool Exists(string path)
    {
        if (!_presence.TryGetValue(path, out var exists)) _presence[path] = exists = _exists(path);
        return exists;
    }

    private static string? TimelinePath(string raw)
    {
        var key = Normalize(raw);
        if (key.Length == 0 || key.Contains('[') || key.StartsWith("chara/human/", StringComparison.Ordinal)
            || key.StartsWith("human/", StringComparison.Ordinal) || key.StartsWith("facial/", StringComparison.Ordinal)) return null;
        if (key.StartsWith("chara/", StringComparison.Ordinal) && !key.StartsWith("chara/action/", StringComparison.Ordinal)) return null;
        if (key.EndsWith(".pap", StringComparison.Ordinal)) return null;
        if (!key.EndsWith(".tmb", StringComparison.Ordinal)) key += ".tmb";
        return key.StartsWith("chara/action/", StringComparison.Ordinal) ? key : "chara/action/" + key;
    }

    private static string ExpandRacePlaceholder(string path, string race)
        => path.Replace("c[skl_id]", "c" + race, StringComparison.Ordinal)
            .Replace("[skl_id]", "c" + race, StringComparison.Ordinal);

    private static string Normalize(string value)
    {
        var path = value.Trim().Trim('\0').Replace('\\', '/').TrimStart('/').ToLowerInvariant();
        if (path.Split('/').Any(part => part is ".." or "." or "")
            || path.Any(c => !(char.IsAsciiLetterOrDigit(c) || c is '/' or '_' or '-' or '.' or '[' or ']'))) return string.Empty;
        return path;
    }

    private static string RoleDisplay(string role)
    {
        var split = role.Split('/');
        var name = split[^1] switch
        {
            "full" => "Standing", "upper" => "Upper body", "additive" => "Additive",
            "ground" => "Ground sit", "chair" => "Chair sit", "adjustment" => "Adjustment",
            "battle" => "Weapon stance", _ => split[^1],
        };
        return split.Length > 1 ? $"{split[0]} · {name}" : name;
    }

    private static string? PhaseName(string path)
    {
        var name = Path.GetFileNameWithoutExtension(path);
        foreach (var phase in new[] { "start", "loop", "end", "stop" })
            if (name.EndsWith("_" + phase, StringComparison.OrdinalIgnoreCase))
                return char.ToUpperInvariant(phase[0]) + phase[1..];
        return null;
    }

    private static int PhaseOrder(string path) => PhaseName(path) switch
    {
        "Start" => 0, "Loop" => 1, "End" => 2, "Stop" => 3, _ => 4,
    };

    // TMLB records are chunked. Traverse TMAL -> TMAC -> TMTR ids to read the
    // reachable animation (C009/C010) and nested timeline (C002) paths. Ignore
    // unused tracks, weapon/VFX entries, and arbitrary embedded strings.
    private readonly record struct TimelineItem(int Offset, int Size, uint Magic);
    private const uint Tmlb = 0x424c4d54, Tmal = 0x4c414d54, Tmac = 0x43414d54, Tmtr = 0x52544d54;
    private const uint C002 = 0x32303043, C009 = 0x39303043, C010 = 0x30313043;

    private static IReadOnlyList<TimelineReference> ReadTimelineReferences(byte[] bytes)
    {
        if (bytes.Length < 12 || U32(bytes, 0) != Tmlb) return [];
        var size = I32(bytes, 4);
        var count = I32(bytes, 8);
        if (size < 12 || size > bytes.Length || count < 0 || count > (size - 12) / 8) return [];
        var items = new Dictionary<short, TimelineItem>();
        TimelineItem? root = null;
        var offset = 12;
        for (var i = 0; i < count; i++)
        {
            if (offset > size - 8) return [];
            var magic = U32(bytes, offset);
            var length = I32(bytes, offset + 4);
            if (length < 8 || length > size - offset) return [];
            var item = new TimelineItem(offset, length, magic);
            if (magic == Tmal) root = item;
            else if (length >= 10 && (magic is Tmac or Tmtr or C002 or C009 or C010))
                if (!items.TryAdd(BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(offset + 8, 2)), item)) return [];
            offset += length;
        }
        if (root is null) return [];

        var output = new List<TimelineReference>();
        foreach (var actorId in ReadIds(root.Value, 8))
        {
            if (!items.TryGetValue(actorId, out var actor) || actor.Magic != Tmac) continue;
            foreach (var trackId in ReadIds(actor, 20))
            {
                if (!items.TryGetValue(trackId, out var track) || track.Magic != Tmtr) continue;
                foreach (var entryId in ReadIds(track, 12))
                {
                    if (!items.TryGetValue(entryId, out var entry)) continue;
                    var field = entry.Magic switch { C002 => 24, C009 => 20, C010 => 32, _ => -1 };
                    if (field < 0 || field > entry.Size - 4) continue;
                    var pathOffset = I32(bytes, entry.Offset + field);
                    var absolute = (long)entry.Offset + 8 + pathOffset;
                    if (pathOffset <= 0 || absolute < offset || absolute >= size) continue;
                    var available = Math.Min(1024, size - (int)absolute);
                    var end = bytes.AsSpan((int)absolute, available).IndexOf((byte)0);
                    if (end <= 0) continue;
                    var path = Normalize(Encoding.UTF8.GetString(bytes, (int)absolute, end));
                    if (path.Length == 0 || !path.Contains('/')) continue;
                    if (entry.Magic == C002)
                    {
                        if (path.EndsWith(".tmb", StringComparison.Ordinal) || !Path.HasExtension(path))
                            output.Add(new(path, true));
                    }
                    else if (path.EndsWith(".pap", StringComparison.Ordinal) || !Path.HasExtension(path))
                        output.Add(new(path, false));
                }
            }
        }
        return output.Distinct().ToArray();

        short[] ReadIds(TimelineItem item, int field)
        {
            if (field > item.Size - 8) return [];
            var relative = I32(bytes, item.Offset + field);
            var entries = I32(bytes, item.Offset + field + 4);
            var absolute = (long)item.Offset + 8 + relative;
            if (relative <= 0 || entries <= 0 || absolute < offset || absolute + 2L * entries > size) return [];
            var ids = new short[entries];
            for (var i = 0; i < entries; i++)
                ids[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan((int)absolute + i * 2, 2));
            return ids;
        }
    }

    private static int I32(byte[] data, int offset) => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset, 4));
    private static uint U32(byte[] data, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(offset, 4));
}
