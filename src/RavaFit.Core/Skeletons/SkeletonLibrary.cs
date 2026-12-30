using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using RavaFit.Core.Models;

namespace RavaFit.Core.Skeletons;

public sealed record SkeletonVariant(string Id, string Name, string Package, string Version,
    IReadOnlyDictionary<string, string> RaceHashes, IReadOnlyDictionary<string,string>? HeaderRaceAliases = null);

/// <summary>Local reference rigs, independent of Penumbra activation. No game files are modified.</summary>
public sealed class SkeletonLibrary
{
    public const string Resolved = "resolved";
    public const string BodyRig = "body-rig";
    public const string Vanilla = "standard";
    public const string VanillaPathPrefix = "vanilla:";
    private const int MaxSkeletonBytes = 16 * 1024 * 1024;
    private const int MaxJsonBytes = 16 * 1024 * 1024;
    private const int MaxSkeletons = 512;
    private const long MaxImportBytes = 256L * 1024 * 1024;
    private readonly string _root;
    private readonly object _gate = new();
    private SkeletonVariant[] _variants = [];
    private SkeletonVariant[] _builtInVariants = [];
    private Dictionary<string,string> _builtInBlobs = new(StringComparer.Ordinal);
    private Dictionary<string,string> _bodyBindings = new(StringComparer.Ordinal);
    private static readonly Regex BasePath = new(
        @"^chara/human/c(?<race>\d{4})/skeleton/base/b0001/skl_c\k<race>b0001\.sklb$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    public SkeletonLibrary(string directory)
    {
        _root = Path.GetFullPath(directory);
        Directory.CreateDirectory(_root);
        Refresh();
        var bindingPath = Path.Combine(_root, "body-rig-bindings.json");
        if (File.Exists(bindingPath))
        {
            try { _bodyBindings = JsonSerializer.Deserialize<Dictionary<string,string>>(File.ReadAllBytes(bindingPath)) ?? _bodyBindings; }
            catch (IOException) { }
            catch (JsonException) { }
        }
    }

    public IReadOnlyList<SkeletonVariant> Variants => Volatile.Read(ref _variants);
    public int BuiltInCount => Volatile.Read(ref _builtInVariants).Length;
    public bool IsBuiltIn(string id) => Volatile.Read(ref _builtInVariants).Any(v => v.Id == id);

    public void SetBuiltInDirectory(string? directory)
    {
        var variants = directory is null ? [] : SkeletonCatalogue.ValidateDirectory(directory).ToArray();
        var paths = directory is null ? new Dictionary<string,string>(StringComparer.Ordinal)
            : variants.SelectMany(v => v.RaceHashes.Values).Distinct(StringComparer.Ordinal)
                .ToDictionary(h => h, h => Path.Combine(directory, h + ".sklb"), StringComparer.Ordinal);
        lock (_gate)
        {
            Volatile.Write(ref _builtInBlobs, paths);
            Volatile.Write(ref _builtInVariants, variants);
            Refresh();
        }
    }

    private static string BodyKey(BodyVariantInfo body, string race)
        => Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(new[] {
            body.Collection, body.BodyId, body.Slot, body.VariantId, race
        })));

    public void RememberBodyRig(IEnumerable<(BodyVariantInfo Body, string Race)> bodies, string id)
    {
        if (id == Resolved || id == BodyRig || string.IsNullOrEmpty(id))
            throw new InvalidOperationException("Choose an exact imported or vanilla rig to remember.");
        var pairs = bodies.ToArray();
        if (pairs.Length == 0 || pairs.Any(pair => CharacterRaceCatalog.FromCode(pair.Race) is null || !Supports(id, [pair.Race])))
            throw new InvalidOperationException("The selected rig does not cover every selected body race.");
        lock (_gate)
        {
            var next = new Dictionary<string,string>(_bodyBindings, StringComparer.Ordinal);
            foreach (var (body, race) in pairs)
                next[BodyKey(body,race)] = id;
            WriteAtomic(Path.Combine(_root, "body-rig-bindings.json"), JsonSerializer.SerializeToUtf8Bytes(next));
            Volatile.Write(ref _bodyBindings, next);
        }
    }

    public IReadOnlyList<string> SavedBodyRigChoices(IEnumerable<(BodyVariantInfo Body, string Race)> bodies)
    {
        var assignments = Volatile.Read(ref _bodyBindings);
        return bodies.Select(pair => assignments.GetValueOrDefault(BodyKey(pair.Body, pair.Race)))
            .OfType<string>().Distinct(StringComparer.Ordinal).ToArray();
    }

    /// <summary>Do not infer a family from body names or silently combine incompatible rigs.</summary>
    public string ResolveBodyRig(IEnumerable<(BodyVariantInfo Body, string Race)> bodies)
    {
        var assignments = Volatile.Read(ref _bodyBindings);
        var pairs = bodies.DistinctBy(p => BodyKey(p.Body,p.Race)).ToArray();
        var matches = pairs.Select(p => assignments.GetValueOrDefault(BodyKey(p.Body,p.Race))).ToArray();
        if (matches.All(m => m is null)) return Resolved;
        if (matches.Any(m => m is null) || matches.Distinct(StringComparer.Ordinal).Count() != 1)
            throw new InvalidOperationException("Selected bodies have incomplete or conflicting saved skeleton associations. Select the exact common target rig.");
        var id = matches[0]!;
        if (!pairs.All(p => Supports(id, [p.Race])))
            throw new InvalidOperationException("A saved reference skeleton is unavailable for this race. Re-import it or choose the correct rig.");
        return id;
    }

    public string DisplayName(string id) => id switch
    {
        Resolved => "Penumbra-resolved game skeleton",
        Vanilla => "Vanilla game skeleton",
        _ => Variants.FirstOrDefault(v => v.Id == id)?.Name ?? "Unavailable skeleton",
    };

    public static string GamePath(string race)
    {
        if (CharacterRaceCatalog.FromCode(race) is null) throw new ArgumentException("Unknown race.", nameof(race));
        return $"chara/human/c{race}/skeleton/base/b0001/skl_c{race}b0001.sklb";
    }

    public bool Supports(string? id, IEnumerable<string> raceCodes)
    {
        if (string.IsNullOrEmpty(id) || id == Resolved || id == Vanilla) return true;
        var variant = Variants.FirstOrDefault(v => v.Id == id);
        return variant is not null && raceCodes.All(variant.RaceHashes.ContainsKey);
    }

    public string ResolveBasePath(string? id, string race, string gamePath)
    {
        if (string.IsNullOrEmpty(id) || id == Resolved) return gamePath;
        if (id == Vanilla) return VanillaPathPrefix + gamePath;
        var variant = Variants.FirstOrDefault(v => v.Id == id)
            ?? throw new InvalidOperationException("The selected reference skeleton is no longer in your library.");
        if (!variant.RaceHashes.TryGetValue(race, out var hash))
            throw new InvalidOperationException($"{variant.Name} does not include c{race}. Select an exact-race reference skeleton.");
        var file = Volatile.Read(ref _builtInBlobs).GetValueOrDefault(hash) ?? BlobPath(hash);
        if (!File.Exists(file)) throw new FileNotFoundException($"Missing local reference skeleton {variant.Name} c{race}. Re-import the archive.", file);
        using var input = File.OpenRead(file);
        if (!string.Equals(Convert.ToHexString(SHA256.HashData(input)), hash, StringComparison.Ordinal))
            throw new InvalidDataException($"Reference skeleton {variant.Name} c{race} has changed. Re-import the original archive.");
        return file;
    }

    public static byte[] ExtractHavok(byte[] data)
    {
        if (data.Length < 16 || data.Length > MaxSkeletonBytes || BinaryPrimitives.ReadUInt32LittleEndian(data) != 0x736B6C62)
            throw new InvalidDataException("Invalid SKLB header or size.");
        var small = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(6)) == 0x3132;
        var offset = small ? BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(10)) : BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(12));
        if (offset < 12 || offset >= data.Length - 8) throw new InvalidDataException("Invalid SKLB Havok offset.");
        var payload = data.AsSpan(offset);
        // Havok packfile or tagfile. Do not hand arbitrary data to the native loader.
        if (!payload[..8].SequenceEqual(new byte[] { 0x1e, 0x0d, 0xb0, 0xca, 0xce, 0xfa, 0x11, 0xd0 })
            && !payload.Slice(4, 4).SequenceEqual("TAG0"u8))
            throw new InvalidDataException("SKLB does not contain a recognized Havok payload.");
        return payload.ToArray();
    }

    public IReadOnlyList<SkeletonVariant> Import(string archivePath)
    {
        if (Directory.Exists(archivePath)) return ImportFolder(archivePath);
        lock (_gate)
        {
            using var archive = ZipFile.OpenRead(archivePath);
            if (archive.Entries.Count > 20000) throw new InvalidDataException("Too many archive entries.");
            var files = new Dictionary<string, ZipArchiveEntry>(StringComparer.OrdinalIgnoreCase);
            foreach (var entry in archive.Entries)
            {
                var relative = Normalize(entry.FullName);
                if (relative.EndsWith('/')) continue;
                if (!files.TryAdd(relative, entry)) throw new InvalidDataException($"Duplicate archive entry: {relative}");
            }
            if (!files.TryGetValue("meta.json", out var metadata))
                throw new InvalidDataException("Choose an extracted Penumbra .pmp (or its ZIP equivalent) containing meta.json.");
            using var meta = Parse(metadata);
            var package = Text(meta.RootElement, "Name", Path.GetFileNameWithoutExtension(archivePath));
            var version = Text(meta.RootElement, "Version", "");
            var embeddedGroups = meta.RootElement.TryGetProperty("Groups", out var groups) && groups.ValueKind == JsonValueKind.Array;
            var defaultMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (meta.RootElement.TryGetProperty("DefaultData", out var defaultData) && defaultData.ValueKind == JsonValueKind.Object)
                defaultMap = ReadMap(defaultData);
            else if (files.TryGetValue("default_mod.json", out var defaultEntry))
            {
                using var doc = Parse(defaultEntry);
                defaultMap = ReadMap(doc.RootElement);
            }
            using var stream = File.OpenRead(archivePath);
            var packageHash = Convert.ToHexString(SHA256.HashData(stream));
            var variants = new List<SkeletonVariant>();
            var blobs = new Dictionary<string, byte[]>(StringComparer.Ordinal);
            var byPhysical = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            long totalBytes = 0;
            void Add(string option, string key, Dictionary<string, string> map)
            {
                if (map.Count == 0) return;
                var hashes = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                var headerAliases = new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
                foreach (var (race, relative) in map)
                {
                    if (!byPhysical.TryGetValue(relative, out var hash))
                    {
                        if (!files.TryGetValue(relative, out var entry))
                            throw new InvalidDataException($"Missing skeleton payload '{relative}'.");
                        if (byPhysical.Count >= MaxSkeletons) throw new InvalidDataException("Too many skeleton payloads.");
                        totalBytes = checked(totalBytes + entry.Length);
                        if (totalBytes > MaxImportBytes) throw new InvalidDataException("Skeleton import exceeds 256 MiB of payloads.");
                        var bytes = ReadEntry(entry, MaxSkeletonBytes);
                        _ = ExtractHavok(bytes);
                        hash = Convert.ToHexString(SHA256.HashData(bytes));
                        byPhysical.Add(relative, hash);
                        blobs.TryAdd(hash, bytes);
                    }
                    hashes.Add(race, hash);
                    // The game-path redirect is authoritative, but record when
                    // the mod deliberately redirects another race's SKLB bytes.
                    var payload = blobs[hash];
                    if (payload.Length >= 24 && payload.AsSpan(0, 8).SequenceEqual("blks0031"u8))
                    {
                        var nativeRace = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(20)).ToString("D4");
                        if (nativeRace != race && CharacterRaceCatalog.FromCode(nativeRace) is not null)
                            headerAliases.Add(race, nativeRace);
                    }
                }
                var id = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(packageHash + "|" + key)));
                variants.Add(new(id, $"{package} · {option}", package, version, hashes, headerAliases));
            }

            Add("Default", "default", defaultMap);
            void AddGroup(JsonElement root, string key)
            {
                if (!root.TryGetProperty("Options", out var options) || options.ValueKind != JsonValueKind.Array) return;
                var groupName = Text(root, "Name", key);
                var index = 0;
                foreach (var option in options.EnumerateArray())
                {
                    var overrides = ReadMap(option);
                    if (overrides.Count != 0)
                    {
                        var combined = new Dictionary<string, string>(defaultMap, StringComparer.OrdinalIgnoreCase);
                        foreach (var (race, relative) in overrides) combined[race] = relative;
                        Add($"{groupName} / {Text(option, "Name", $"Option {index + 1}")}", $"{key}:{index}", combined);
                    }
                    index++;
                }
            }
            if (embeddedGroups)
            {
                var groupIndex = 0;
                foreach (var group in groups.EnumerateArray()) AddGroup(group, $"meta:{groupIndex++}");
            }
            else foreach (var (path, entry) in files.OrderBy(x => x.Key, StringComparer.OrdinalIgnoreCase))
            {
                if (!path.StartsWith("group_", StringComparison.OrdinalIgnoreCase) || path.Contains('/') || !path.EndsWith(".json", StringComparison.OrdinalIgnoreCase)) continue;
                using var group = Parse(entry);
                AddGroup(group.RootElement, path);
            }
            if (variants.Count == 0) throw new InvalidDataException("No playable-race base SKLB redirects in this archive.");
            foreach (var (hash, bytes) in blobs)
                WriteAtomic(BlobPath(hash), bytes);
            WriteAtomic(Path.Combine(_root, $"{packageHash}.json"), JsonSerializer.SerializeToUtf8Bytes(variants));
            Refresh();
            return variants;
        }
    }

    private IReadOnlyList<SkeletonVariant> ImportFolder(string directory)
    {
        var root = Path.GetFullPath(directory);
        var jsonPaths = Directory.EnumerateFiles(root, "*.json")
            .Select(Path.GetFileName).OfType<string>()
            .Where(n => n.Equals("meta.json", StringComparison.OrdinalIgnoreCase)
                || n.Equals("default_mod.json", StringComparison.OrdinalIgnoreCase)
                || n.StartsWith("group_", StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.OrdinalIgnoreCase).ToArray();
        if (!jsonPaths.Contains("meta.json", StringComparer.OrdinalIgnoreCase))
            throw new InvalidDataException("Select the Penumbra skeleton mod's folder, containing meta.json.");
        string LocalPath(string relative)
        {
            relative = Normalize(relative);
            var current = root;
            foreach (var component in relative.Split('/'))
            {
                if (string.IsNullOrWhiteSpace(component)) throw new InvalidDataException("Invalid mod-relative path.");
                current = Path.Combine(current, component);
                if ((File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                    throw new InvalidDataException("Symbolic links are not imported as reference skeleton files.");
            }
            return current;
        }
        var files = new HashSet<string>(jsonPaths, StringComparer.OrdinalIgnoreCase);
        foreach (var path in jsonPaths)
        {
            var physical = LocalPath(path);
            if (new FileInfo(physical).Length > MaxJsonBytes) throw new InvalidDataException("Oversized Penumbra metadata.");
            using var doc = ParseBytes(File.ReadAllBytes(physical));
            void CollectGroup(JsonElement group)
            {
                if (group.TryGetProperty("Options", out var options) && options.ValueKind == JsonValueKind.Array)
                    foreach (var option in options.EnumerateArray()) files.UnionWith(ReadMap(option).Values);
            }
            if (path.Equals("default_mod.json", StringComparison.OrdinalIgnoreCase))
                files.UnionWith(ReadMap(doc.RootElement).Values);
            else if (path.Equals("meta.json", StringComparison.OrdinalIgnoreCase))
            {
                if (doc.RootElement.TryGetProperty("DefaultData", out var data) && data.ValueKind == JsonValueKind.Object)
                    files.UnionWith(ReadMap(data).Values);
                if (doc.RootElement.TryGetProperty("Groups", out var embedded) && embedded.ValueKind == JsonValueKind.Array)
                    foreach (var group in embedded.EnumerateArray()) CollectGroup(group);
            }
            else CollectGroup(doc.RootElement);
        }
        var temp = Path.Combine(_root, Guid.NewGuid().ToString("N") + ".pmp");
        try
        {
            long total = 0;
            using (var zip = ZipFile.Open(temp, ZipArchiveMode.Create))
                foreach (var path in files.Order(StringComparer.OrdinalIgnoreCase))
                {
                    var physical = LocalPath(path);
                    var size = new FileInfo(physical).Length;
                    if (size > MaxSkeletonBytes || (total += size) > MaxImportBytes)
                        throw new InvalidDataException("Skeleton folder exceeds import size limits.");
                    var entry = zip.CreateEntry(path, CompressionLevel.Optimal);
                    entry.LastWriteTime = new DateTimeOffset(1980,1,1,0,0,0,TimeSpan.Zero);
                    using var output = entry.Open();
                    using var input = File.OpenRead(physical);
                    input.CopyTo(output);
                }
            return Import(temp);
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    private static Dictionary<string, string> ReadMap(JsonElement option)
    {
        var result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (!option.TryGetProperty("Files", out var files) || files.ValueKind != JsonValueKind.Object) return result;
        foreach (var pair in files.EnumerateObject())
        {
            var match = BasePath.Match(Normalize(pair.Name));
            if (!match.Success || CharacterRaceCatalog.FromCode(match.Groups["race"].Value) is null) continue;
            var value = pair.Value.GetString() ?? throw new InvalidDataException("Missing skeleton redirect.");
            if (!result.TryAdd(match.Groups["race"].Value, Normalize(value)))
                throw new InvalidDataException($"Multiple base skeleton redirects for c{match.Groups["race"].Value} in one option.");
        }
        return result;
    }

    private static string Normalize(string path)
    {
        var normalized = path.Replace('\\', '/');
        if (normalized.StartsWith('/') || normalized.Contains(':') || normalized.Split('/').Any(x => x is "." or ".."))
            throw new InvalidDataException("Unsafe archive path.");
        return normalized;
    }

    private static string Text(JsonElement node, string key, string fallback)
        => node.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? fallback : fallback;

    private static byte[] ReadEntry(ZipArchiveEntry entry, int max)
    {
        if (entry.Length < 0 || entry.Length > max) throw new InvalidDataException("Archive entry exceeds permitted size.");
        using var input = entry.Open();
        var bytes = new byte[checked((int)entry.Length)];
        input.ReadExactly(bytes);
        if (input.ReadByte() != -1) throw new InvalidDataException("Invalid archive entry size.");
        return bytes;
    }

    private static JsonDocument Parse(ZipArchiveEntry entry) => ParseBytes(ReadEntry(entry, MaxJsonBytes));

    private static JsonDocument ParseBytes(byte[] bytes)
    {
        return JsonDocument.Parse(bytes.AsSpan().StartsWith(new byte[] { 0xef, 0xbb, 0xbf }) ? bytes.AsMemory(3) : bytes.AsMemory());
    }

    private string BlobPath(string hash)
    {
        if (hash.Length != 64 || !hash.All(Uri.IsHexDigit)) throw new InvalidDataException("Invalid reference skeleton fingerprint.");
        return Path.Combine(_root, $"{hash}.sklb");
    }

    private static void WriteAtomic(string path, byte[] data)
    {
        var temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllBytes(temp, data);
            File.Move(temp, path, overwrite: true);
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    private void Refresh()
    {
        var variants = new List<SkeletonVariant>(_builtInVariants);
        foreach (var manifest in Directory.EnumerateFiles(_root, "*.json").Where(m => Path.GetFileNameWithoutExtension(m).Length == 64))
        {
            try
            {
                var entries = JsonSerializer.Deserialize<SkeletonVariant[]>(File.ReadAllBytes(manifest)) ?? [];
                variants.AddRange(entries.Where(x => x is not null && x.Id is { Length: 64 } && x.Id.All(Uri.IsHexDigit)
                    && x.RaceHashes is { Count: > 0 } && x.RaceHashes.All(h => CharacterRaceCatalog.FromCode(h.Key) is not null && File.Exists(BlobPath(h.Value)))));
            }
            catch (IOException) { }
            catch (JsonException) { }
            catch (InvalidDataException) { }
        }
        Volatile.Write(ref _variants, variants.DistinctBy(x => x.Id).OrderBy(x => x.Name, StringComparer.OrdinalIgnoreCase).ToArray());
    }
}
