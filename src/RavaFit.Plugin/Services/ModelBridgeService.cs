using Dalamud.Plugin.Services;
using RavaFit.ModelBridge;
using RavaFit.Core.Skeletons;
using RavaFit.Core.Models;
using System.Collections.Concurrent;

namespace RavaFit.Services;

internal sealed class ModelBridgeService : IDisposable
{
    private readonly IPluginLog _log;
    private readonly IModelBridge _bridge;
    private readonly SkeletonLibrary _rigs;
    private readonly ConcurrentDictionary<string, IReadOnlyList<string>> _rigBoneCache = new(StringComparer.Ordinal);
    private volatile bool _validatedThisSession;
    private string _validationDetail = string.Empty;

    public ModelBridgeService(IFramework framework, IDataManager dataManager, PenumbraService penumbra, SkeletonLibrary rigs, IPluginLog log)
    {
        _log = log;
        _rigs = rigs;
        _bridge = new PenumbraReflectionModelBridge(framework, dataManager, penumbra, rigs, log);
    }

    public ModelBridgeStatus Status
    {
        get
        {
            var provider = _bridge.Status;
            return provider with
            {
                Validated = provider.Available && _validatedThisSession,
                Detail = provider.Available && _validatedThisSession && !string.IsNullOrWhiteSpace(_validationDetail)
                    ? _validationDetail
                    : provider.Detail,
            };
        }
    }

    public Task ProbeAsync(CancellationToken cancellationToken = default) => _bridge.ProbeAsync(cancellationToken);

    public void MarkRoundTripValidated(string detail)
    {
        if (!_bridge.Status.Available)
            throw new InvalidOperationException("Cannot validate an unavailable model bridge.");
        _validationDetail = detail;
        _validatedThisSession = true;
    }

    public void ClearValidation()
    {
        _validationDetail = string.Empty;
        _validatedThisSession = false;
    }

    public Task<IReadOnlyList<string>> GetReferencedBoneNamesAsync(string path, CancellationToken cancellationToken)
        => _bridge.GetReferencedBoneNamesAsync(path, cancellationToken);

    public async Task<IReadOnlyList<string>> ResolveSourceRigAsync(ModelExportRequest request, string race, bool vanilla,
        CancellationToken cancellationToken)
    {
        var required = await _bridge.GetReferencedBoneNamesAsync(request.PhysicalMdlPath, cancellationToken).ConfigureAwait(false);
        return await ResolveCompatibleRigAsync(request, race, required, [], vanilla, cancellationToken).ConfigureAwait(false);
    }

    public Task<IReadOnlyList<string>> ResolveTargetRigAsync(ModelExportRequest request, string race,
        IReadOnlyCollection<string> requiredBones, IEnumerable<BodyVariantInfo> bodies, CancellationToken cancellationToken)
        => ResolveCompatibleRigAsync(request, race, requiredBones, _rigs.SavedBodyRigChoices(bodies.Select(body => (body, race))),
            false, cancellationToken);

    private async Task<IReadOnlyList<string>> ResolveCompatibleRigAsync(ModelExportRequest request, string race,
        IReadOnlyCollection<string> requiredBones, IReadOnlyList<string> saved, bool vanillaOnly, CancellationToken cancellationToken)
    {
        var evidence = new Dictionary<string, (RigEvidence Evidence, IReadOnlyList<string> Paths)>(StringComparer.Ordinal);

        async Task<RigEvidence?> Inspect(string choice)
        {
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                var paths = _bridge.ResolveSkeletonPaths(request with { SkeletonChoiceId = choice, SkeletonPathsOverride = null });
                // Resolve once and cache the exact physical bytes' fingerprint,
                // not the rig's display name or its currently active option.
                var identity = string.Join("|", paths.Select(path =>
                {
                    if (!Path.IsPathRooted(path)) return path;
                    using var input = File.OpenRead(path);
                    return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(input));
                }));
                if (evidence.TryGetValue(identity, out var existing)) return existing.Evidence;
                if (!_rigBoneCache.TryGetValue(identity, out var bones))
                {
                    bones = await _bridge.GetSkeletonBoneNamesAsync(request with { SkeletonPathsOverride = paths }, cancellationToken).ConfigureAwait(false);
                    _rigBoneCache.TryAdd(identity, bones);
                }
                var candidate = new RigEvidence(identity, bones);
                evidence[identity] = (candidate, paths);
                return candidate;
            }
            catch (Exception ex) when (ex is not OperationCanceledException && !cancellationToken.IsCancellationRequested)
            {
                _log.Debug(ex, "RavaFit could not inspect reference rig {Rig} for c{Race}.", choice, race);
                return null;
            }
        }

        var fallbackChoices = _rigs.Variants.Where(rig => rig.RaceHashes.ContainsKey(race))
            .DistinctBy(rig => rig.RaceHashes[race], StringComparer.Ordinal).Select(rig => rig.Id);
        var chosen = await AutomaticRigPolicy.SelectAsync(requiredBones, saved.Where(id => _rigs.Supports(id, [race])),
            fallbackChoices, vanillaOnly, Inspect).ConfigureAwait(false);
        if (chosen is not null)
        {
            var paths = evidence[chosen.Identity].Paths;
            _log.Debug("RavaFit automatically resolved c{Race} rig {Rig} covering {Count} required bones.", race, paths[0], requiredBones.Count);
            return paths;
        }

        var missing = evidence.Values.Select(candidate => requiredBones.Except(candidate.Evidence.Bones, StringComparer.Ordinal).ToArray())
            .OrderBy(names => names.Length).FirstOrDefault() ?? requiredBones.ToArray();
        throw new InvalidOperationException($"No compatible c{race} reference skeleton covers this model/body's native bones. "
            + $"Missing controls include: {string.Join(", ", missing.Order(StringComparer.Ordinal).Take(12))}. "
            + "Install the matching reference skeleton or enable its Penumbra collection.");
    }

    // Resolve the canonical counterpart of the exact selected actor skeleton.
    public IReadOnlyList<string> ResolveSharedPayloadSkeletonPaths(ModelExportRequest canonicalRequest,
        string actorRace, string payloadRace, IReadOnlyList<string> actorPaths)
    {
        if (actorPaths.Count == 0) throw new InvalidOperationException("The actual actor rig is unavailable.");
        var actorBase = actorPaths[0];
        string choice;
        if (actorBase.StartsWith(SkeletonLibrary.VanillaPathPrefix, StringComparison.OrdinalIgnoreCase))
            choice = SkeletonLibrary.Vanilla;
        else if (Path.IsPathRooted(actorBase))
        {
            using var input = File.OpenRead(actorBase);
            var hash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(input));
            var matches = _rigs.Variants.Where(variant => variant.RaceHashes.TryGetValue(actorRace, out var known)
                && string.Equals(known, hash, StringComparison.OrdinalIgnoreCase)
                && variant.RaceHashes.ContainsKey(payloadRace)).ToArray();
            var counterparts = matches.Select(variant => variant.RaceHashes[payloadRace]).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
            if (counterparts.Length != 1)
                throw new InvalidOperationException($"The selected c{actorRace} rig has no unambiguous same-family canonical c{payloadRace} counterpart.");
            choice = matches[0].Id;
        }
        else choice = SkeletonLibrary.Resolved;
        return _bridge.ResolveSkeletonPaths(canonicalRequest with { SkeletonChoiceId = choice, SkeletonPathsOverride = null });
    }

    public IReadOnlyList<string> ResolveSkeletonPaths(ModelExportRequest request) => _bridge.ResolveSkeletonPaths(request);

    public Task<IReadOnlyList<string>> FindMissingBonesAsync(ModelExportRequest request, CancellationToken cancellationToken = default)
        => _bridge.FindMissingBonesAsync(request, cancellationToken);

    public async Task ExportAsync(ModelExportRequest request, CancellationToken cancellationToken = default)
    {
        _log.Debug("Exporting {GamePath} through {Bridge}", request.GamePath, Status.Name);
        await _bridge.ExportAsync(request, cancellationToken).ConfigureAwait(false);
    }

    public Task<byte[]> ImportAsync(ModelImportRequest request, CancellationToken cancellationToken = default)
        => _bridge.ImportAsync(request, cancellationToken);

    public void Dispose() => _bridge.Dispose();
}
