using System.Text.RegularExpressions;
using Dalamud.Plugin.Services;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using RavaFit.Core.Preview;

namespace RavaFit.Services;

internal sealed partial class ModelPreviewTextureService
{
    [GeneratedRegex(@"(?:^|/)(v\d{4})(?:/|$)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex VersionRegex();

    [GeneratedRegex(@"^mt_c(\d{4})([eabfh])(\d{4})_", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MaterialRootRegex();

    private readonly IDataManager _dataManager;
    private readonly PenumbraService _penumbra;
    private readonly IPluginLog _log;

    public ModelPreviewTextureService(IDataManager dataManager, ITextureProvider textures, PenumbraService penumbra, IPluginLog log)
    {
        _dataManager = dataManager;
        _penumbra = penumbra;
        _log = log;
    }

    // Materials are immutable per inspected model; MainWindow owns the result
    // and clears it on selection change. No stale global filename cache.
    public void Clear() { }

    public IReadOnlyDictionary<int, PreviewMaterial> LoadMaterials(PenumbraV4Document document,
        string groupKey, string optionKey, ModelRedirect model, IReadOnlyList<CustomiseModelPart> parts,
        IReadOnlyDictionary<string, IReadOnlyCollection<string>>? active, CancellationToken token = default)
    {
        var context = PreviewResourceContext.Create(document, groupKey, optionKey, active);
        var byPart = new Dictionary<int, PreviewMaterial>();
        var byName = new Dictionary<string, PreviewMaterial>(StringComparer.OrdinalIgnoreCase);
        var textures = new Dictionary<string, PreviewTexture?>(StringComparer.OrdinalIgnoreCase);
        foreach (var part in parts)
        {
            token.ThrowIfCancellationRequested();
            if (!byName.TryGetValue(part.Material, out var material))
            {
                material = LoadMaterial(context, model.GamePath, part.Material, textures, token);
                byName[part.Material] = material;
            }
            byPart[part.PartIndex] = material;
        }
        return byPart;
    }

    internal IReadOnlyDictionary<int, PreviewMaterial> LoadActorMaterials(
        PreviewResourceContext context, string gamePath, IReadOnlyDictionary<int, string> names,
        CancellationToken token, IReadOnlyDictionary<string,PreviewNativeMaterial>? liveMaterials = null, PreviewAppearance? appearance = null)
    {
        var textures = new Dictionary<string, PreviewTexture?>(StringComparer.OrdinalIgnoreCase);
        var byName = new Dictionary<string, PreviewMaterial>(StringComparer.OrdinalIgnoreCase);
        var result = new Dictionary<int, PreviewMaterial>();
        foreach (var (index, name) in names)
        {
            token.ThrowIfCancellationRequested();
            if (!byName.TryGetValue(name, out var material))
                byName[name] = material = LoadMaterial(context, gamePath, name, textures, token,
                    liveMaterials is not null && liveMaterials.TryGetValue(PreviewResourceContext.Normalize(name),out var nativeMaterial) ? nativeMaterial : null) with { Appearance=appearance };
            result[index] = material;
        }
        return result;
    }

    private PreviewMaterial LoadMaterial(PreviewResourceContext context, string modelGamePath, string materialReference,
        Dictionary<string, PreviewTexture?> textures, CancellationToken token, PreviewNativeMaterial? nativeMaterial = null)
    {
        var maps = new Dictionary<PreviewSampler, PreviewTexture>();
        var warnings = new List<string>();
        PreviewMaterialFile? material = null;
        try
        {
            var materialPath = ResolveMaterialPath(context, modelGamePath, materialReference);
            var nativePath=nativeMaterial?.Path;
            byte[]? ReadExact(string path) => Path.IsPathRooted(path) ? File.ReadAllBytes(path) : _dataManager.GetFile(path)?.Data;
            var raw = nativePath is not null ? ReadExact(nativePath)
                : materialPath is null ? null : ReadResource(context, materialPath);
            if (raw is null) throw new FileNotFoundException("The selected material could not be resolved.");
            material = PreviewMaterialFile.Parse(raw);
            if (PreviewMaterial.IsAuxiliaryShader(nativeMaterial?.Shader ?? material.Shader))
                return new PreviewMaterial(materialReference,material,maps,NativeShader:nativeMaterial?.Shader);
            foreach (var (role, reference) in material.Samplers)
            {
                token.ThrowIfCancellationRequested();
                try
                {
                    var exact=nativeMaterial is not null && nativeMaterial.Textures.TryGetValue(PreviewResourceContext.Normalize(reference),out var loadedTexture)
                        ? loadedTexture : null;
                    var path = exact ?? ResolveTexturePath(context, materialPath ?? modelGamePath, reference);
                    if (path is null) { warnings.Add($"Unresolved {role} texture"); continue; }
                    var resolved = exact is not null
                        ? (GamePath:exact,Physical:Path.IsPathRooted(exact)?exact:null)
                        : Resolve(context, path);
                    // Some character materials bind a mask as a deliberate dummy
                    // diffuse. Do not paint its packed mask channels as real color.
                    if (role == PreviewSampler.Diffuse && material.Colors.Count > 0 &&
                        IsAuxiliaryTexture(resolved.Physical ?? resolved.GamePath))
                    {
                        warnings.Add("Diffuse sampler points at an auxiliary map; using the material color table.");
                        continue;
                    }
                    if (!textures.TryGetValue(path, out var texture))
                    {
                        var native = resolved.Physical is not null
                            ? File.ReadAllBytes(resolved.Physical)
                            : _dataManager.GetFile(resolved.GamePath)?.Data;
                        texture = native is null ? null : PreviewTexDecoder.Decode(native);
                        textures[path] = texture;
                    }
                    if (texture is not null) maps[role] = texture;
                    else warnings.Add($"Missing {role} texture: {reference}");
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    warnings.Add($"Unreadable {role} texture: {reference}");
                    _log.Debug(ex, "RavaFit preview texture {Texture} could not be decoded", reference);
                }
            }
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            warnings.Add(ex.Message);
            _log.Debug(ex, "RavaFit preview material {Material} could not be resolved", materialReference);
        }
        var result = new PreviewMaterial(materialReference, material, maps,
            warnings.Count > 0 ? string.Join("; ", warnings) : null, NativeShader:nativeMaterial?.Shader);
        if (!result.IsResolved && result.Warning is null)
            result = result with { Warning = "Material has no supported diffuse or color-table texture." };
        return result;
    }

    private static bool IsAuxiliaryTexture(string path)
    {
        var name = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return name.EndsWith("_mask") || name.EndsWith("_m") || name.EndsWith("_mult") ||
               name.EndsWith("_norm") || name.EndsWith("_n") || name.EndsWith("_normal") ||
               name.EndsWith("_id") || name.EndsWith("_s") || name.EndsWith("_spec");
    }

    private string? ResolveMaterialPath(PreviewResourceContext context, string modelPath, string reference)
    {
        var normalized = PreviewResourceContext.Normalize(reference);
        if (!normalized.EndsWith(".mtrl", StringComparison.OrdinalIgnoreCase)) return null;
        if (normalized.StartsWith("chara/") || normalized.StartsWith("common/")) return normalized;
        var name = Path.GetFileName(normalized);
        var model = PreviewResourceContext.Normalize(modelPath);
        var marker = model.IndexOf("/model/", StringComparison.OrdinalIgnoreCase);
        var root = marker > 0 ? model[..marker] : string.Empty;
        // Native models can refer to another equipment/body material by filename.
        var match = MaterialRootRegex().Match(name);
        if (match.Success)
        {
            var race = match.Groups[1].Value;
            var type = match.Groups[2].Value;
            var objectId = match.Groups[3].Value;
            root = type switch
            {
                "e" => $"chara/equipment/e{objectId}",
                "a" => $"chara/accessory/a{objectId}",
                "b" => $"chara/human/c{race}/obj/body/b{objectId}",
                "f" => $"chara/human/c{race}/obj/face/f{objectId}",
                "h" => $"chara/human/c{race}/obj/hair/h{objectId}",
                _ => root,
            };
        }
        var requestedVersion = VersionRegex().Match(normalized);
        var mapped = context.FindMapped(name);
        var related = mapped.Where(path => path.StartsWith(root + "/material/", StringComparison.OrdinalIgnoreCase)).ToArray();
        if (related.Length > 0) mapped = related;
        if (requestedVersion.Success)
            mapped = mapped.Where(path => path.Contains("/" + requestedVersion.Groups[1].Value + "/", StringComparison.OrdinalIgnoreCase)).ToArray();
        // Choose the only active material path, even if its version is not v0001.
        if (mapped.Count == 1) return mapped[0];
        if (mapped.Count > 1)
        {
            // Several IMC variants can redirect the exact same material file.
            if (mapped.Select(path => context.Resolve(path).Physical).Where(path => path is not null)
                    .Distinct(StringComparer.OrdinalIgnoreCase).Count() == 1 &&
                mapped.All(path => context.Resolve(path).Physical is not null)) return mapped[0];
            return null; // actual material version ambiguous: don't show the wrong one
        }
        return string.IsNullOrEmpty(root) ? null : $"{root}/material/{(requestedVersion.Success ? requestedVersion.Groups[1].Value : "v0001")}/{name}";
    }

    private string? ResolveTexturePath(PreviewResourceContext context, string materialPath, string reference)
    {
        var normalized = PreviewResourceContext.Normalize(reference);
        if (normalized.StartsWith("chara/") || normalized.StartsWith("common/")) return normalized;
        var name = Path.GetFileName(normalized);
        var marker = materialPath.IndexOf("/material/", StringComparison.OrdinalIgnoreCase);
        if (marker <= 0) return null;
        var root = materialPath[..marker];
        var mapped = context.FindMapped(name).Where(path => path.StartsWith(root + "/texture/", StringComparison.OrdinalIgnoreCase)).ToArray();
        if (mapped.Length == 1) return mapped[0];
        if (mapped.Length > 1) return null;
        return $"{root}/texture/{name}";
    }

    private byte[]? ReadResource(PreviewResourceContext context, string gamePath)
    {
        var resource = Resolve(context, gamePath);
        return resource.Physical is not null ? File.ReadAllBytes(resource.Physical) : _dataManager.GetFile(resource.GamePath)?.Data;
    }

    private (string GamePath, string? Physical) Resolve(PreviewResourceContext context, string gamePath)
    {
        var selected = context.Resolve(gamePath);
        if (selected.Physical is not null)
        {
            if (!File.Exists(selected.Physical)) throw new FileNotFoundException("Selected mod resource missing.", gamePath);
            return (selected.GamePath, selected.Physical);
        }
        // Don't accidentally display an inactive option of this very mod, even
        // if its active collection currently overrides the same game path.
        if (context.IsActorSnapshot || selected.Swapped || context.IsMentionedByMod(gamePath)) return (selected.GamePath, null);
        var live = _penumbra.ResolvePlayerPath(selected.GamePath);
        if (Path.IsPathRooted(live) && File.Exists(live)) return (selected.GamePath, live);
        return (PreviewResourceContext.Normalize(live), null);
    }
}
