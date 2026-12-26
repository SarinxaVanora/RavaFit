using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;

namespace RavaFit.Core.Skeletons;

/// <summary>Versioned built-in reference catalogue, separate from user imports.</summary>
public static class SkeletonCatalogue
{
    public const string ManifestName = "catalogue.json";
    private const int MaxBlobBytes = 16 * 1024 * 1024;
    private const long MaxPayloadBytes = 256L * 1024 * 1024;
    private sealed record Manifest(int Schema, SkeletonVariant[] Variants);

    private static bool IsHash(string? hash)
        => hash is { Length: 64 } && hash.All(Uri.IsHexDigit) && hash == hash.ToUpperInvariant();

    private static Manifest ReadManifest(Stream input)
    {
        var manifest = JsonSerializer.Deserialize<Manifest>(input);
        if (manifest is not { Schema: 1, Variants: { Length: > 0 and <= 512 } })
            throw new InvalidDataException("Invalid reference skeleton catalogue manifest.");
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var variant in manifest.Variants)
        {
            if (variant is null || !IsHash(variant.Id) || !ids.Add(variant.Id)
                || string.IsNullOrWhiteSpace(variant.Name) || string.IsNullOrWhiteSpace(variant.Package)
                || variant.RaceHashes is not { Count: > 0 }
                || variant.RaceHashes.Any(x => Models.CharacterRaceCatalog.FromCode(x.Key) is null || !IsHash(x.Value))
                || (variant.HeaderRaceAliases?.Any(x => !variant.RaceHashes.ContainsKey(x.Key)
                    || Models.CharacterRaceCatalog.FromCode(x.Value) is null) ?? false))
                throw new InvalidDataException("Invalid reference skeleton catalogue variant.");
        }
        return manifest;
    }

    private static HashSet<string> Expected(Manifest manifest)
        => manifest.Variants.SelectMany(v => v.RaceHashes.Values).ToHashSet(StringComparer.Ordinal);

    private static void VerifyBlob(byte[] bytes, string hash)
    {
        _ = SkeletonLibrary.ExtractHavok(bytes);
        if (Convert.ToHexString(SHA256.HashData(bytes)) != hash)
            throw new InvalidDataException("Reference skeleton catalogue fingerprint mismatch.");
    }

    public static IReadOnlyList<SkeletonVariant> ValidateDirectory(string directory)
    {
        var path = Path.Combine(directory, ManifestName);
        if (new FileInfo(path).Length > MaxBlobBytes) throw new InvalidDataException("Oversized skeleton catalogue manifest.");
        Manifest manifest;
        using (var input = File.OpenRead(path)) manifest = ReadManifest(input);
        long total = 0;
        foreach (var hash in Expected(manifest))
        {
            var file = Path.Combine(directory, hash + ".sklb");
            var size = new FileInfo(file).Length;
            if (size > MaxBlobBytes || (total += size) > MaxPayloadBytes) throw new InvalidDataException("Skeleton catalogue exceeds size limits.");
            VerifyBlob(File.ReadAllBytes(file), hash);
        }
        return manifest.Variants;
    }

    /// <summary>Extract only explicitly referenced, verified SKLB files into a new staging directory.</summary>
    public static void Extract(string archivePath, string staging)
    {
        if (Directory.Exists(staging) && Directory.EnumerateFileSystemEntries(staging).Any())
            throw new InvalidOperationException("Skeleton catalogue staging directory must be empty.");
        using var archive = ZipFile.OpenRead(archivePath);
        if (archive.Entries.Count > 513) throw new InvalidDataException("Too many skeleton catalogue entries.");
        var entries = archive.Entries.ToDictionary(e => e.FullName, StringComparer.Ordinal);
        if (!entries.TryGetValue(ManifestName, out var entry) || entry.Length > MaxBlobBytes)
            throw new InvalidDataException("Missing or oversized skeleton catalogue manifest.");
        byte[] metadata;
        Manifest manifest;
        using (var input = entry.Open())
        {
            using var buffer = new MemoryStream();
            input.CopyTo(buffer);
            metadata = buffer.ToArray();
            using var doc = new MemoryStream(metadata);
            manifest = ReadManifest(doc);
        }
        var hashes = Expected(manifest);
        if (hashes.Count != entries.Count - 1 || hashes.Any(h => !entries.ContainsKey(h + ".sklb")))
            throw new InvalidDataException("Skeleton catalogue has missing or unreferenced files.");
        Directory.CreateDirectory(staging);
        long total = 0;
        foreach (var hash in hashes.Order(StringComparer.Ordinal))
        {
            var blob = entries[hash + ".sklb"];
            if (blob.Length > MaxBlobBytes || (total += blob.Length) > MaxPayloadBytes)
                throw new InvalidDataException("Skeleton catalogue exceeds size limits.");
            using var input = blob.Open();
            var bytes = new byte[checked((int)blob.Length)];
            input.ReadExactly(bytes);
            if (input.ReadByte() != -1) throw new InvalidDataException("Invalid skeleton catalogue size.");
            VerifyBlob(bytes, hash);
            File.WriteAllBytes(Path.Combine(staging, hash + ".sklb"), bytes);
        }
        // Publish the manifest last. A partial extraction never becomes visible.
        File.WriteAllBytes(Path.Combine(staging, ManifestName), metadata);
    }
}
