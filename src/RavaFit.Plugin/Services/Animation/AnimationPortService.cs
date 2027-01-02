using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Dalamud.Plugin.Services;
using RavaFit.Core.Models;
using RavaFit.Core.Animation;
using RavaFit.Services;

namespace RavaFit.Services.Animation;

internal sealed record AnimationReplacementOption(VanillaAnimationAsset Asset, IReadOnlyDictionary<string, string> Mappings, IReadOnlyDictionary<string, string>? RouteRequests = null);
internal sealed record AnimationReplacementChoices(
    IReadOnlyDictionary<string, string>? SameAnimationMappings,
    string SameAnimationIssue,
    IReadOnlyList<AnimationReplacementOption> Options,
    IReadOnlyDictionary<string, string>? SameAnimationRouteRequests = null);

internal sealed record AnimationSourceChoice(string Id, string Name, IReadOnlyList<string> Paths);

internal sealed partial class AnimationPortService
{
    [GeneratedRegex(@"^chara/human/c(?<race>\d{4})/.*\.pap$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex HumanPapPathRegex();

    private readonly PenumbraService _penumbra;
    private readonly AnimationSkeletonService _skeletons;
    private readonly AnimationPapRetargeter _retargeter;
    private readonly IPluginLog _log;
    private readonly Lazy<PapLoadTable?> _papLoadTable;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly object _inspectionGate = new();
    // Game data is stable for the lifetime of the running client; keep only parsed headers,
    // never complete PAP payloads. A mod file is always re-read for a new source selection.
    private readonly ConcurrentDictionary<string, PapTargetHeader> _replacementGameHeaders = new(StringComparer.OrdinalIgnoreCase);
    private string _inspectionMetaPath = string.Empty;
    private DateTime _inspectionWriteUtc;
    private long _inspectionLength = -1;
    private AnimationModInspection? _inspection;

    private sealed record AnimationModInspection(IReadOnlyList<CharacterRaceIdentity> Sources, IReadOnlyList<string> GamePaths, string? Issue);
    private enum AnimationSourceKind { ModFile, GameFile }
    private sealed record SelectedAnimationSource(AnimationSourceKind Kind, string SourceReference, string SourceRaceCode, string TargetRelative, string TargetGamePath);

    public AnimationPortService(PenumbraService penumbra, AnimationSkeletonService skeletons, AnimationPapRetargeter retargeter, IPluginLog log)
    {
        _penumbra = penumbra;
        _skeletons = skeletons;
        _retargeter = retargeter;
        _log = log;
        _papLoadTable = new Lazy<PapLoadTable?>(() =>
        {
            try { return PapLoadTable.Read(_skeletons.ReadGameFileBytes(PapLoadTable.GamePath)); }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                _log.Warning(ex, "Cannot read game PAP load table; shared animation redirects will not be offered.");
                return null;
            }
        });
    }

    public bool Busy { get; private set; }
    public string LastError { get; private set; } = string.Empty;
    public AnimationPortProgress Progress { get; private set; } = new(AnimationPortStage.Idle, 0f);

    public IReadOnlyList<CharacterRaceIdentity> GetSourceCharacters(PenumbraModInfo? mod)
        => mod is null ? [] : Inspect(mod).Sources;

    public string? GetPortabilityIssue(PenumbraModInfo? mod)
        => mod is null ? null : Inspect(mod).Issue;

    public IReadOnlyList<string> GetSourceGamePaths(PenumbraModInfo? mod, string raceCode)
        => mod is null ? [] : Inspect(mod).GamePaths.Where(path => AnimationPathPlan.RaceCode(path) == raceCode).ToArray();

    public IReadOnlyList<AnimationSourceChoice> GetSourceAnimations(PenumbraModInfo? mod, string raceCode,
        IReadOnlyList<VanillaAnimationAsset> catalogue)
    {
        var paths = GetSourceGamePaths(mod, raceCode).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var choices = new List<AnimationSourceChoice>();
        // Only group PAPs proven to belong to one exact named game emote.
        var candidates = catalogue.Where(asset => asset.IsNamedFamily)
            .Select(asset => (asset, paths: asset.Variants.Where(v => v.SourceRaceCode == raceCode)
                .SelectMany(v => v.GamePaths).Where(paths.Contains).Distinct(StringComparer.OrdinalIgnoreCase).ToArray()))
            .Where(pair => pair.paths.Length > 0)
            .OrderByDescending(pair => pair.paths.Length).ThenBy(pair => pair.asset.Id, StringComparer.Ordinal).ToArray();
        foreach (var (asset, covered) in candidates)
        {
            if (!covered.All(paths.Contains)) continue;
            // Two overlapping named emotes cannot authoritatively own the same
            // source path. Keep a path-family fallback rather than mislabel it.
            if (candidates.Any(other => other.asset.Id != asset.Id && other.paths.Length == covered.Length
                && other.paths.Intersect(covered, StringComparer.OrdinalIgnoreCase).Any())) continue;
            choices.Add(new(asset.Id, asset.DisplayName, covered));
            paths.ExceptWith(covered);
        }
        foreach (var group in paths.GroupBy(AnimationPathPlan.FamilyKey, StringComparer.OrdinalIgnoreCase))
        {
            var label = Path.GetFileNameWithoutExtension(group.Key).Replace('_', ' ');
            choices.Add(new(group.Key, label, group.ToArray()));
        }
        return choices.OrderBy(choice => choice.Name, StringComparer.CurrentCultureIgnoreCase).ToArray();
    }

    public IReadOnlyDictionary<string, string> PlanTargetMappings(IEnumerable<string> sourcePaths, string sourceRaceCode, string targetRaceCode,
        IEnumerable<string>? explicitTargetPaths = null, bool verifyGameFiles = false)
        => AnimationPathPlan.Build(sourcePaths, sourceRaceCode, targetRaceCode, explicitTargetPaths, verifyGameFiles ? _skeletons.GameFileExists : null);

    // Called from a background task when the source or destination changes, not while drawing
    // a frame. Source PAPs include every mapped mod option and actual game-file swaps.
    public AnimationReplacementChoices GetReplacementChoices(
        PenumbraModInfo? sourceMod, IReadOnlyList<string> selectedSourcePaths, string sourceRaceCode,
        string targetRaceCode, IReadOnlyList<string>? sameAnimationPaths,
        IReadOnlyList<VanillaAnimationAsset> catalogue, CancellationToken cancellationToken, bool ignoreStartup = false, bool seamlessLoop = false)
    {
        var unavailableGameHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        PapTargetHeader GameHeader(string path)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_replacementGameHeaders.TryGetValue(path, out var cached)) return cached;
            if (unavailableGameHeaders.TryGetValue(path, out var error))
                throw new InvalidDataException(error);
            try
            {
                var header = PapTargetHeader.Read(_skeletons.ReadGameFileBytes(path));
                _replacementGameHeaders.TryAdd(path, header);
                return header;
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                unavailableGameHeaders[path] = ex.Message;
                throw new InvalidDataException(ex.Message, ex);
            }
        }

        var sourceHeaders = new Dictionary<string, List<PapTargetHeader>>(StringComparer.OrdinalIgnoreCase);
        void AddSource(string gamePath, PapTargetHeader header)
        {
            if (!sourceHeaders.TryGetValue(gamePath, out var headers))
                sourceHeaders[gamePath] = headers = [];
            headers.Add(header);
        }

        // Catalogue choices already identify their exact PAP family or explicit
        // role/phase. Re-expanding by basename would conflate separate emotes.
        var sourcePaths = AnimationPathPlan.SelectSourcePhases(sourceMod is null
            ? ValidateExactVanillaSelection(selectedSourcePaths)
            : selectedSourcePaths, ignoreStartup);
        if (sourceMod is null)
        {
            foreach (var path in sourcePaths) AddSource(path, GameHeader(path));
        }
        else
        {
            var root = ReadMeta(sourceMod);
            var identityPlan = PlanTargetMappings(sourcePaths, sourceRaceCode, sourceRaceCode);
            var selectedAnimations = new Dictionary<string, SelectedAnimationSource>(StringComparer.OrdinalIgnoreCase);
            RewriteAnimationMappings(root, sourceRaceCode, sourceRaceCode, identityPlan, selectedAnimations);
            var modHeaders = new Dictionary<string, PapTargetHeader>(StringComparer.OrdinalIgnoreCase);
            foreach (var source in selectedAnimations.Values)
            {
                cancellationToken.ThrowIfCancellationRequested();
                PapTargetHeader header;
                if (source.Kind == AnimationSourceKind.GameFile)
                    header = GameHeader(source.SourceReference);
                else
                {
                    if (!modHeaders.TryGetValue(source.SourceReference, out var cached))
                    {
                        cached = PapTargetHeader.Read(File.ReadAllBytes(SafeResolve(sourceMod.ModRoot, source.SourceReference)));
                        modHeaders[source.SourceReference] = cached;
                    }
                    header = cached;
                }
                AddSource(source.TargetGamePath, header);
            }
        }

        void ValidatePair(string sourcePath, string targetPath, string physicalRace)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!sourceHeaders.TryGetValue(sourcePath, out var headers) || headers.Count == 0)
                throw new InvalidDataException($"No readable source animation maps to '{sourcePath}'.");
            var targetHeader = GameHeader(targetPath);
            foreach (var sourceHeader in headers)
                sourceHeader.ValidateSelectedTarget(targetHeader, physicalRace);
        }

        IReadOnlyDictionary<string, string>? TryPlan(IReadOnlyList<string>? targetPaths, string physicalRace, bool explicitShared, out string reason)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (sourceMod is null && targetPaths is not null && targetPaths.Count > 0)
            {
                try { targetPaths = ValidateExactVanillaSelection(targetPaths); }
                catch (Exception ex) when (ex is InvalidDataException or IOException)
                {
                    reason = ex.Message;
                    return null;
                }
            }
            // Header reads prove the physical game file exists. A nominal actor path
            // is not valid if the installed PLT routes the game elsewhere.
            return AnimationPathPlan.TryBuildFamily(sourcePaths, sourceRaceCode, physicalRace,
                targetPaths, false, out reason, validatePair: (sourcePath, targetPath) =>
                {
                    if (!explicitShared && _papLoadTable.Value is { } table && table.Resolve(targetPath) != targetPath)
                        throw new InvalidDataException("The game loads this animation via a shared PAP route. Select its explicit shared replacement option.");
                    ValidatePair(sourcePath, targetPath, physicalRace);
                }, requireLoopDestination: seamlessLoop);
        }

        var options = new List<AnimationReplacementOption>();
        var loadTable = _papLoadTable.Value;
        var explicitContent = new Lazy<bool>(() => sourceMod is not null && LalafellContentGuard.InspectAnimation(sourceMod).Blocked);
        var availability = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);
        bool GameFileExists(string path)
        {
            if (!availability.TryGetValue(path, out var exists)) availability[path] = exists = _skeletons.GameFileExists(path);
            return exists;
        }

        (IReadOnlyDictionary<string, string>? Plan, IReadOnlyDictionary<string, string> Routes, string Issue) ResolveTargets(IEnumerable<string> paths)
        {
            var routeRequests = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (var path in paths.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                cancellationToken.ThrowIfCancellationRequested();
                try
                {
                    var requested = AnimationPathPlan.RewriteRace(path, targetRaceCode);
                    var routed = loadTable?.Resolve(requested) ?? requested;
                    if (GameFileExists(routed)) routeRequests.TryAdd(routed, requested);
                }
                catch (InvalidDataException) { }
            }
            var plans = new List<IReadOnlyDictionary<string, string>>();
            var issue = "No matching animation is available for this character.";
            // A named family can cover several physical race packs. Resolve the
            // actually selected phases before deciding whether its exact route is safe.
            foreach (var group in routeRequests.Keys.GroupBy(AnimationPathPlan.RaceCode))
            {
                if (group.Key is not { } physicalRace) continue;
                var plan = TryPlan(group.ToArray(), physicalRace, true, out issue);
                if (plan is null) continue;
                if (sourceMod is not null && loadTable is not null && explicitContent.Value
                    && (LalafellContentGuard.IsLalafell(CharacterRaceCatalog.FromCode(targetRaceCode)!)
                        || plan.Values.Any(path => LoadsForLalafell(path, loadTable, routeRequests.GetValueOrDefault(path)))))
                    continue;
                plans.Add(plan);
            }
            if (plans.Count != 1)
                return (null, routeRequests, plans.Count > 1 ? "This animation has more than one possible destination." : issue);
            var result = plans[0];
            return (result, routeRequests.Where(pair => result.Values.Contains(pair.Key, StringComparer.OrdinalIgnoreCase))
                .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.OrdinalIgnoreCase), string.Empty);
        }

        var same = ResolveTargets(sameAnimationPaths is { Count: > 0 } ? sameAnimationPaths : sourcePaths);
        foreach (var asset in catalogue.Where(asset => asset.IsNamedFamily))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var resolved = ResolveTargets(asset.Variants.SelectMany(v => v.GamePaths));
            if (resolved.Plan is not null)
                options.Add(new AnimationReplacementOption(asset, resolved.Plan, resolved.Routes));
        }
        return new AnimationReplacementChoices(same.Plan, same.Issue, options, same.Routes);
    }

    private static bool LoadsForLalafell(string path, PapLoadTable table, string? routeRequest = null)
    {
            foreach (var race in CharacterRaceCatalog.All.Where(LalafellContentGuard.IsLalafell))
            {
                try
                {
                    if (table.Resolve(AnimationPathPlan.RewriteRace(routeRequest ?? path, race.Code)) == path) return true;
                }
                catch (InvalidDataException) { }
            }
            return false;
    }

    private void ValidateTargetRouting(IEnumerable<string> paths, CharacterRaceIdentity physical, CharacterRaceIdentity requested,
        IReadOnlyDictionary<string, string>? routeRequests)
    {
        var table = _papLoadTable.Value;
        if (table is null && requested.Code != physical.Code)
            throw new InvalidDataException("The shared animation route could not be verified from game data.");
        if (table is null) return;
        foreach (var path in paths)
        {
            var requestedPath = routeRequests?.GetValueOrDefault(path) ?? AnimationPathPlan.RewriteRace(path, requested.Code);
            if (AnimationPathPlan.RaceCode(requestedPath) != requested.Code
                || !string.Equals(table.Resolve(requestedPath), path, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"The game does not load '{path}' for {requested.DisplayName}. Select its actual animation-load route.");
        }
    }

    private static string RequestedActorLabel(CharacterRaceIdentity physical, CharacterRaceIdentity requested)
        => requested.DisplayName;

    private Dictionary<string, PapTargetHeader> ReadTargetHeaders(IEnumerable<string> paths, string targetRaceCode)
    {
        var headers = new Dictionary<string, PapTargetHeader>(StringComparer.OrdinalIgnoreCase);
        foreach (var path in paths.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            var header = PapTargetHeader.Read(_skeletons.ReadGameFileBytes(path));
            if (header.RaceCode != targetRaceCode)
                throw new InvalidDataException($"Target path '{path}' actually uses skeleton c{header.RaceCode}, not selected c{targetRaceCode}. A shared-race redirect will not be written.");
            headers[path] = header;
        }
        return headers;
    }

    private async Task<IReadOnlyList<AnimationTargetSkeletonSnapshot>> GetAuthoredSkeletonsAsync(
        string actualSourceCode, string mappedSourceCode,
        Dictionary<string, IReadOnlyList<AnimationTargetSkeletonSnapshot>> cache, CancellationToken token, string sourceSkeletonChoiceId)
    {
        if (actualSourceCode != mappedSourceCode)
            _log.Warning("PAP header identifies c{ActualRace}, while the mod/game mapping is c{MappedRace}. Retargeting from the authored PAP skeleton.", actualSourceCode, mappedSourceCode);
        if (!cache.TryGetValue(actualSourceCode, out var skeletons))
        {
            var actor = CharacterRaceCatalog.FromCode(actualSourceCode) ?? throw new InvalidDataException($"Unsupported authored skeleton c{actualSourceCode}.");
            skeletons = await _skeletons.LoadAsync(actor, sourceSkeletonChoiceId, token).ConfigureAwait(false);
            if (skeletons.Count == 0) throw new InvalidOperationException($"The authored source skeleton c{actualSourceCode} could not be loaded.");
            cache[actualSourceCode] = skeletons;
        }
        return skeletons;
    }


    public CharacterRaceIdentity? GetVanillaSourceCharacter(string? gamePath)
    {
        if (string.IsNullOrWhiteSpace(gamePath)) return null;
        var normalized = gamePath.Trim().Replace('\\', '/').TrimStart('/');
        var match = HumanPapPathRegex().Match(normalized);
        return match.Success && XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(normalized)
            ? CharacterRaceCatalog.FromCode(match.Groups["race"].Value)
            : null;
    }

    public void ResetStatus()
    {
        if (Busy) return;
        LastError = string.Empty;
        Progress = new(AnimationPortStage.Idle, 0f);
    }

    private AnimationModInspection Inspect(PenumbraModInfo mod)
    {
        var metaPath = Path.Combine(mod.ModRoot, "meta.json");
        try
        {
            var info = new FileInfo(metaPath);
            if (!info.Exists) return new AnimationModInspection([], [], "The selected mod has no meta.json.");
            lock (_inspectionGate)
            {
                if (_inspection is not null
                    && string.Equals(_inspectionMetaPath, info.FullName, StringComparison.OrdinalIgnoreCase)
                    && _inspectionWriteUtc == info.LastWriteTimeUtc
                    && _inspectionLength == info.Length)
                {
                    return _inspection;
                }

                var root = ReadMeta(mod);
                var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                CollectHumanPapGamePaths(root, paths);
                var sources = paths.Select(AnimationPathPlan.RaceCode).Distinct(StringComparer.OrdinalIgnoreCase).Select(CharacterRaceCatalog.FromCode)
                    .Where(identity => identity is not null)
                    .Cast<CharacterRaceIdentity>()
                    .OrderBy(identity => identity.DisplayName, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
                var fileVersion = ReadInt(root, "FileVersion");
                var issue = fileVersion != 4 ? "Select a Penumbra V4 mod." : null;

                _inspectionMetaPath = info.FullName;
                _inspectionWriteUtc = info.LastWriteTimeUtc;
                _inspectionLength = info.Length;
                _inspection = new AnimationModInspection(sources, paths.OrderBy(path => path, StringComparer.OrdinalIgnoreCase).ToArray(), issue);
                return _inspection;
            }
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "RavaFit could not inspect animation metadata in {Mod}", mod.Name);
            return new AnimationModInspection([], [], ex.Message);
        }
    }

    public async Task<AnimationPortResult> PortAsync(PenumbraModInfo sourceMod, CharacterRaceIdentity sourceCharacter, CharacterRaceIdentity targetCharacter, string skeletonChoiceId, IReadOnlyCollection<string>? targetGamePaths = null, CancellationToken cancellationToken = default, string sourceSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId, SecondaryMotionOptions secondaryMotion = SecondaryMotionOptions.None, string? targetDisplayName = null, CharacterRaceIdentity? requestedTargetCharacter = null, IReadOnlyDictionary<string, string>? routeRequests = null,
        IReadOnlyCollection<string>? selectedSourcePaths = null, bool ignoreStartup = false, bool seamlessLoop = false)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        Busy = true;
        string? destinationRoot = null;
        string? work = null;
        var createdDestination = false;
        var registered = false;
        try
        {
            LastError = string.Empty;
            var root = ReadMeta(sourceMod);
            var fileVersion = ReadInt(root, "FileVersion");
            if (fileVersion != 4)
                throw new InvalidDataException($"Animation Porting supports Penumbra V4 mods. Found FileVersion={fileVersion?.ToString() ?? "<missing>"}.");
            var requestedActor = requestedTargetCharacter ?? targetCharacter;
            var actorLabel = RequestedActorLabel(targetCharacter, requestedActor);
            var replacementLabel = AnimationDestinationLabel.ExplicitName(targetDisplayName, targetGamePaths);
            var replacementSuffix = AnimationDestinationLabel.Suffix(replacementLabel);
            var destinationName = $"{sourceMod.Name} - Converted for {actorLabel}" + replacementSuffix + SecondaryMotionSuffix(secondaryMotion) + (seamlessLoop ? " - Looping" : "");
            var sourceParent = Directory.GetParent(sourceMod.ModRoot)?.FullName ?? throw new InvalidOperationException("The selected mod has no parent directory.");
            var directoryName = SanitizeDirectoryName($"{Path.GetFileName(sourceMod.ModRoot)} - Converted for {actorLabel}" + replacementSuffix + SecondaryMotionSuffix(secondaryMotion) + (seamlessLoop ? " - Looping" : ""));
            destinationRoot = Path.Combine(sourceParent, directoryName);
            if (Directory.Exists(destinationRoot))
                throw new InvalidOperationException($"'{destinationName}' already exists. Rename or remove it before converting again.");

            SetProperty(root, "Name", JsonValue.Create(destinationName));
            SetProperty(root, "Identifier", JsonValue.Create(Guid.NewGuid().ToString("D")));
            SetProperty(root, "LastWrite", JsonValue.Create(DateTimeOffset.UtcNow.ToString("O")));

            var sourcePaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            CollectHumanPapGamePaths(root, sourcePaths);
            var selectedSources = selectedSourcePaths ?? sourcePaths.Where(path => AnimationPathPlan.RaceCode(path) == sourceCharacter.Code).ToArray();
            if (selectedSources.Any(path => !sourcePaths.Contains(AnimationPathPlan.Normalize(path))))
                throw new InvalidDataException("The selected source animation changed. Choose it again.");
            var targetPlan = AnimationPathPlan.BuildFamily(selectedSources, sourceCharacter.Code, targetCharacter.Code,
                targetGamePaths, ignoreStartup, _skeletons.GameFileExists, requireLoopDestination: seamlessLoop);
            ValidateTargetRouting(targetPlan.Values, targetCharacter, requestedActor, routeRequests);
            if (LalafellContentGuard.IsLalafell(requestedActor) || LalafellContentGuard.IsLalafell(targetCharacter)
                || (_papLoadTable.Value is { } table && targetPlan.Values.Any(path => LoadsForLalafell(path, table, routeRequests?.GetValueOrDefault(path)))))
            {
                var guard = LalafellContentGuard.InspectAnimation(sourceMod);
                if (guard.Blocked)
                    throw new NotSupportedException("RavaFit will not port explicit/NSFW animation content to Lalafell or a shared route they use. Evidence: " + string.Join("; ", guard.Reasons));
            }
            AppendRavaFitProvenance(root, sourceMod.Name, actorLabel, replacementLabel, targetPlan.Values);
            var targetHeaders = ReadTargetHeaders(targetPlan.Values, targetCharacter.Code);
            var selectedAnimations = new Dictionary<string, SelectedAnimationSource>(StringComparer.OrdinalIgnoreCase);
            RewriteAnimationMappings(root, sourceCharacter.Code, targetCharacter.Code, targetPlan, selectedAnimations);
            if (selectedAnimations.Count == 0)
                throw new InvalidOperationException($"No {sourceCharacter.DisplayName} player animations were found in this mod.");

            Progress = new(AnimationPortStage.ReadingSkeleton, 0.04f, $"Preparing {sourceCharacter.DisplayName} and {targetCharacter.DisplayName}...");
            var sourceSkeletonCache = new Dictionary<string, IReadOnlyList<AnimationTargetSkeletonSnapshot>>(StringComparer.OrdinalIgnoreCase);
            var automaticRig = skeletonChoiceId == AnimationSkeletonService.AutomaticChoiceId
                || sourceSkeletonChoiceId == AnimationSkeletonService.AutomaticChoiceId;
            var automaticRigCache = new Dictionary<string, IReadOnlyList<AnimationSkeletonCandidate>>(StringComparer.OrdinalIgnoreCase);
            IReadOnlyList<AnimationTargetSkeletonSnapshot> targetSkeletons = automaticRig ? []
                : await _skeletons.LoadAsync(targetCharacter, skeletonChoiceId, cancellationToken).ConfigureAwait(false);
            if (!automaticRig && targetSkeletons.Count == 0)
                throw new InvalidOperationException("The selected target character could not be loaded.");


            Progress = new(AnimationPortStage.Copying, 0.09f, "Copying mod...");
            Directory.CreateDirectory(destinationRoot);
            createdDestination = true;
            CopyDirectory(sourceMod.ModRoot, destinationRoot, cancellationToken);
            var destinationMeta = Path.Combine(destinationRoot, "meta.json");

            var converted = 0;
            var unchanged = 0;
            var droppedTracks = 0;
            var bindings = 0;
            var skirtTracks = 0;
            var tailTracks = 0;
            var secondaryPartialPaps = 0;
            var gamePapCache = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var files = selectedAnimations.Values.OrderBy(source => source.SourceReference, StringComparer.OrdinalIgnoreCase).ThenBy(source => source.TargetRelative, StringComparer.OrdinalIgnoreCase).ToArray();
            for (var i = 0; i < files.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var source = files[i];
                string sourceFull;
                if (source.Kind == AnimationSourceKind.ModFile)
                {
                    sourceFull = SafeResolve(destinationRoot, source.SourceReference);
                    if (!File.Exists(sourceFull))
                        throw new FileNotFoundException($"Animation file referenced by the mod was not found: {source.SourceReference}", sourceFull);
                }
                else
                {
                    if (!gamePapCache.TryGetValue(source.SourceReference, out var cachedSource))
                    {
                        work ??= Path.Combine(Path.GetTempPath(), "RavaFit", "animation-port", Guid.NewGuid().ToString("N"));
                        Directory.CreateDirectory(work);
                        var bytes = _skeletons.ReadGameFileBytes(source.SourceReference);
                        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(source.SourceReference.ToLowerInvariant()))).ToLowerInvariant();
                        sourceFull = Path.Combine(work, $"{hash[..24]}-{Path.GetFileName(source.SourceReference)}");
                        await File.WriteAllBytesAsync(sourceFull, bytes, cancellationToken).ConfigureAwait(false);
                        gamePapCache[source.SourceReference] = sourceFull;
                    }
                    else
                    {
                        sourceFull = cachedSource;
                    }
                }

                IReadOnlyList<AnimationTargetSkeletonSnapshot> animationSourceSkeletons;
                IReadOnlyList<AnimationTargetSkeletonSnapshot> animationTargetSkeletons;
                if (automaticRig)
                {
                    var pair = await GetAutomaticSkeletonPairAsync(sourceFull,
                        CharacterRaceCatalog.FromCode(source.SourceRaceCode) ?? sourceCharacter, targetCharacter,
                        automaticRigCache, cancellationToken, source.Kind == AnimationSourceKind.GameFile).ConfigureAwait(false);
                    animationSourceSkeletons = pair.Source;
                    animationTargetSkeletons = pair.Target;
                }
                else
                {
                    var authored = PapTargetHeader.Read(await File.ReadAllBytesAsync(sourceFull, cancellationToken).ConfigureAwait(false));
                    animationSourceSkeletons = await GetAuthoredSkeletonsAsync(authored.RaceCode, source.SourceRaceCode,
                        sourceSkeletonCache, cancellationToken, sourceSkeletonChoiceId).ConfigureAwait(false);
                    animationTargetSkeletons = targetSkeletons;
                }
                if (secondaryMotion != SecondaryMotionOptions.None
                    && AnimationSkeletonService.SecondaryMotionIssue(secondaryMotion,
                        AnimationSkeletonService.GetSecondaryMotionChains(animationTargetSkeletons), targetCharacter) is { } physicsIssue)
                    throw new InvalidDataException(physicsIssue);
                var targetFull = SafeResolve(destinationRoot, source.TargetRelative);
                var progress = 0.12f + (0.78f * ((float)i / Math.Max(1, files.Length)));
                Progress = new(AnimationPortStage.Converting, progress, $"Converting animation {i + 1}/{files.Length}...");
                var result = await _retargeter.RewriteFileAsync(sourceFull, targetFull, animationSourceSkeletons, animationTargetSkeletons, targetHeaders[source.TargetGamePath], targetCharacter.Code, cancellationToken, secondaryMotion, IsUpperBodyPap(source.TargetGamePath), isLoop: AnimationPathPlan.IsLoop(source.TargetGamePath), seamlessLoop: seamlessLoop && AnimationPathPlan.IsLoop(source.TargetGamePath)).ConfigureAwait(false);
                if (result.Status == AnimationPapRewriteStatus.Blocked)
                    throw new InvalidDataException($"Could not safely convert {Path.GetFileName(sourceFull)}: {result.Reason}");

                if (result.Status == AnimationPapRewriteStatus.Converted) converted++; else unchanged++;
                droppedTracks += result.DroppedTrackCount;
                bindings += result.BindingCount;
                skirtTracks += result.SkirtTracks;
                tailTracks += result.TailTracks;
                if ((secondaryMotion.HasFlag(SecondaryMotionOptions.Skirt) && result.SkirtTracks == 0)
                    || (secondaryMotion.HasFlag(SecondaryMotionOptions.Tail) && result.TailTracks == 0))
                    secondaryPartialPaps++;
                await Task.Yield();
            }

            RequireRequestedSecondaryMotion(secondaryMotion, skirtTracks, tailTracks);
            Progress = new(AnimationPortStage.Writing, 0.92f, "Writing new mod...");
            var options = new JsonSerializerOptions { WriteIndented = true };
            var tempMeta = destinationMeta + $".ravafit-{Guid.NewGuid():N}.tmp";
            await File.WriteAllTextAsync(tempMeta, root.ToJsonString(options), cancellationToken).ConfigureAwait(false);
            _ = JsonNode.Parse(await File.ReadAllTextAsync(tempMeta, cancellationToken).ConfigureAwait(false))
                ?? throw new InvalidDataException("Generated animation mod metadata could not be verified.");
            File.Move(tempMeta, destinationMeta, true);
            ValidateGeneratedMappings(root, targetPlan.Values, destinationRoot);
            var generatedDirectory = Path.GetFileName(destinationRoot);
            var addResult = await _penumbra.AddModAsync(generatedDirectory, cancellationToken).ConfigureAwait(false);
            if (!addResult.Success)
                throw new InvalidOperationException($"Penumbra could not register the generated animation mod: {addResult.Error}");
            registered = true;
            await _penumbra.RefreshAsync(cancellationToken).ConfigureAwait(false);
            Progress = new(AnimationPortStage.Complete, 1f, "Done");
            return new AnimationPortResult(destinationName, destinationRoot, converted, unchanged, droppedTracks, bindings, skirtTracks, tailTracks, secondaryPartialPaps);
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            Progress = new(AnimationPortStage.Failed, 1f, "Failed");
            _log.Error(ex, "RavaFit animation port failed.");
            if (createdDestination && !registered && !string.IsNullOrWhiteSpace(destinationRoot) && Directory.Exists(destinationRoot))
            {
                try { Directory.Delete(destinationRoot, true); }
                catch (Exception cleanup) { _log.Warning(cleanup, "RavaFit could not remove incomplete animation port {Path}", destinationRoot); }
            }
            throw;
        }
        finally
        {
            if (!string.IsNullOrWhiteSpace(work))
            {
                try { Directory.Delete(work, true); } catch { }
            }
            Busy = false;
            _gate.Release();
        }
    }

    public Task<AnimationPortResult> PortVanillaAsync(string gamePathRaw, CharacterRaceIdentity targetCharacter, string skeletonChoiceId, string? sourceDisplayName = null, CancellationToken cancellationToken = default, SecondaryMotionOptions secondaryMotion = SecondaryMotionOptions.None)
    {
        var gamePath = gamePathRaw.Trim().Replace('\\', '/').TrimStart('/');
        var sourceCharacter = GetVanillaSourceCharacter(gamePath)
            ?? throw new InvalidDataException("Enter a vanilla player animation path under chara/human/c####/.../animation/...pap.");
        return PortVanillaAsync(ExpandVanillaSelection([gamePath]), sourceCharacter, targetCharacter, skeletonChoiceId, sourceDisplayName, null, cancellationToken, secondaryMotion);
    }

    public async Task<AnimationPortResult> PortVanillaAsync(IReadOnlyCollection<string> gamePathsRaw, CharacterRaceIdentity sourceCharacter, CharacterRaceIdentity targetCharacter, string skeletonChoiceId, string? sourceDisplayName = null, IReadOnlyCollection<string>? targetGamePaths = null, CancellationToken cancellationToken = default, SecondaryMotionOptions secondaryMotion = SecondaryMotionOptions.None, string? targetDisplayName = null, CharacterRaceIdentity? requestedTargetCharacter = null, IReadOnlyDictionary<string, string>? routeRequests = null, bool ignoreStartup = false, bool seamlessLoop = false)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        Busy = true;
        string? destinationRoot = null;
        string? work = null;
        var createdDestination = false;
        var registered = false;
        try
        {
            LastError = string.Empty;
            if (string.IsNullOrWhiteSpace(_penumbra.ModDirectoryRoot) || !Directory.Exists(_penumbra.ModDirectoryRoot))
                throw new DirectoryNotFoundException("Penumbra did not provide its mod directory.");

            var selectedPaths = gamePathsRaw
                .Where(path => !string.IsNullOrWhiteSpace(path))
                .Select(path => path.Trim().Replace('\\', '/').TrimStart('/'))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
            if (selectedPaths.Length == 0)
                throw new InvalidDataException("The selected vanilla animation family has no PAP files for this base race.");

            var animationPaths = ValidateExactVanillaSelection(selectedPaths);

            foreach (var animationPath in animationPaths)
            {
                var pathSource = GetVanillaSourceCharacter(animationPath);
                if (pathSource is null || !string.Equals(pathSource.Code, sourceCharacter.Code, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Vanilla animation '{animationPath}' does not use the selected base race {sourceCharacter.DisplayName}.");
            }

            var explicitTargets = targetGamePaths is null ? null : ValidateExactVanillaSelection(targetGamePaths);
            var targetPlan = AnimationPathPlan.BuildFamily(animationPaths, sourceCharacter.Code, targetCharacter.Code,
                explicitTargets, ignoreStartup, _skeletons.GameFileExists, requireLoopDestination: seamlessLoop);
            animationPaths = targetPlan.Keys.OrderBy(AnimationPhaseOrder).ThenBy(path => path, StringComparer.OrdinalIgnoreCase).ToArray();
            var requestedActor = requestedTargetCharacter ?? targetCharacter;
            var actorLabel = RequestedActorLabel(targetCharacter, requestedActor);
            ValidateTargetRouting(targetPlan.Values, targetCharacter, requestedActor, routeRequests);
            var targetHeaders = ReadTargetHeaders(targetPlan.Values, targetCharacter.Code);
            Progress = new(AnimationPortStage.ReadingSkeleton, 0.05f, $"Preparing {sourceCharacter.DisplayName} and {targetCharacter.DisplayName}...");
            var automaticRig = skeletonChoiceId == AnimationSkeletonService.AutomaticChoiceId;
            // Vanilla animations always use the native game rig of the PAP's authored race.
            var targetSkeletons = await _skeletons.LoadAsync(targetCharacter,
                automaticRig ? AnimationSkeletonService.StandardChoiceId : skeletonChoiceId, cancellationToken).ConfigureAwait(false);
            if (targetSkeletons.Count == 0)
                throw new InvalidOperationException("The selected target player skeleton could not be loaded.");
            if (secondaryMotion != SecondaryMotionOptions.None
                && AnimationSkeletonService.SecondaryMotionIssue(secondaryMotion,
                    AnimationSkeletonService.GetSecondaryMotionChains(targetSkeletons), targetCharacter) is { } physicsIssue)
                throw new InvalidDataException(physicsIssue);

            var authoredSkeletonCache = new Dictionary<string, IReadOnlyList<AnimationTargetSkeletonSnapshot>>(StringComparer.OrdinalIgnoreCase);

            work = Path.Combine(Path.GetTempPath(), "RavaFit", "vanilla-animation", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(work);

            var friendlyName = string.IsNullOrWhiteSpace(sourceDisplayName)
                ? Path.GetFileNameWithoutExtension(animationPaths[0])
                : sourceDisplayName.Trim();
            var replacementLabel = AnimationDestinationLabel.ExplicitName(targetDisplayName, targetGamePaths);
            var destinationName = $"RavaFit Vanilla Animation - {friendlyName} - Converted for {actorLabel}" + AnimationDestinationLabel.Suffix(replacementLabel) + SecondaryMotionSuffix(secondaryMotion) + (seamlessLoop ? " - Looping" : "");
            var directoryName = SanitizeDirectoryName(destinationName);
            destinationRoot = Path.Combine(_penumbra.ModDirectoryRoot, directoryName);
            var suffix = 2;
            while (Directory.Exists(destinationRoot))
                destinationRoot = Path.Combine(_penumbra.ModDirectoryRoot, SanitizeDirectoryName($"{destinationName} {suffix++}"));
            Directory.CreateDirectory(destinationRoot);
            createdDestination = true;

            var files = new JsonObject();
            var targetMappings = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var converted = 0;
            var unchanged = 0;
            var droppedTracks = 0;
            var bindings = 0;
            var skirtTracks = 0;
            var tailTracks = 0;
            var secondaryPartialPaps = 0;
            var crossRaceRetarget = !string.Equals(sourceCharacter.Code, targetCharacter.Code, StringComparison.OrdinalIgnoreCase);

            for (var i = 0; i < animationPaths.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var animationPath = animationPaths[i];
                var raw = _skeletons.ReadGameFileBytes(animationPath);
                var sourcePap = Path.Combine(work, $"{i:D3}-{Path.GetFileName(animationPath)}");
                await File.WriteAllBytesAsync(sourcePap, raw, cancellationToken).ConfigureAwait(false);

                var targetGamePath = targetPlan[AnimationPathPlan.Normalize(animationPath)];
                var authored = PapTargetHeader.Read(raw);
                var authoredSkeletons = await GetAuthoredSkeletonsAsync(authored.RaceCode, sourceCharacter.Code, authoredSkeletonCache,
                    cancellationToken, AnimationSkeletonService.StandardChoiceId).ConfigureAwait(false);
                if (!XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(targetGamePath))
                    throw new InvalidDataException($"Retargeted vanilla animation path '{targetGamePath}' is outside the supported player a0001 animation tree.");
                if (!targetMappings.Add(targetGamePath))
                    throw new InvalidDataException($"Vanilla animation family produced more than one source PAP for target path '{targetGamePath}'.");

                var targetRelative = GetGeneratedPapRelativePath(animationPath, targetCharacter.Code, targetGamePath);
                var targetPhysical = SafeResolve(destinationRoot, targetRelative);
                Directory.CreateDirectory(Path.GetDirectoryName(targetPhysical)!);

                Progress = new(AnimationPortStage.Converting, 0.25f + (0.60f * ((float)i / Math.Max(1, animationPaths.Length))), $"Retargeting vanilla animation {i + 1}/{animationPaths.Length}...");
                var result = await _retargeter.RewriteFileAsync(sourcePap, targetPhysical, authoredSkeletons, targetSkeletons, targetHeaders[targetGamePath], targetCharacter.Code, cancellationToken, secondaryMotion, IsUpperBodyPap(targetGamePath), isLoop: AnimationPathPlan.IsLoop(targetGamePath), seamlessLoop: seamlessLoop && AnimationPathPlan.IsLoop(targetGamePath)).ConfigureAwait(false);
                if (result.Status == AnimationPapRewriteStatus.Blocked)
                    throw new InvalidDataException($"Could not safely retarget {Path.GetFileName(animationPath)}: {result.Reason}");

                if (crossRaceRetarget && result.Status != AnimationPapRewriteStatus.Converted)
                    throw new InvalidDataException($"Could not safely retarget {Path.GetFileName(animationPath)}: no rewritten target-race animation was produced ({result.Reason}).");

                files[targetGamePath] = targetRelative;
                if (result.Status == AnimationPapRewriteStatus.Converted) converted++; else unchanged++;
                droppedTracks += result.DroppedTrackCount;
                bindings += result.BindingCount;
                skirtTracks += result.SkirtTracks;
                tailTracks += result.TailTracks;
                if ((secondaryMotion.HasFlag(SecondaryMotionOptions.Skirt) && result.SkirtTracks == 0)
                    || (secondaryMotion.HasFlag(SecondaryMotionOptions.Tail) && result.TailTracks == 0))
                    secondaryPartialPaps++;
            }

            RequireRequestedSecondaryMotion(secondaryMotion, skirtTracks, tailTracks);
            Progress = new(AnimationPortStage.Writing, 0.90f, "Creating Penumbra mod...");
            var meta = new JsonObject
            {
                ["FileVersion"] = 4,
                ["Name"] = destinationName,
                ["Author"] = "RavaFit",
                ["Version"] = "1.1.0",
                ["Website"] = string.Empty,
                ["Identifier"] = Guid.NewGuid().ToString("D"),
                ["Description"] = AnimationDestinationLabel.Describe(replacementLabel ?? friendlyName, targetPlan.Values)
                    + $"\n\nRavaFit vanilla animation port · {friendlyName} · {sourceCharacter.DisplayName} → {actorLabel}.",
                ["Tags"] = new JsonArray(),
                ["LastWrite"] = DateTimeOffset.UtcNow.ToString("O"),
                ["DefaultData"] = new JsonObject
                {
                    ["Files"] = files,
                    ["FileSwaps"] = new JsonObject(),
                    ["Manipulations"] = new JsonArray(),
                },
                ["PageNames"] = new JsonObject(),
                ["Groups"] = new JsonArray(),
            };
            await File.WriteAllTextAsync(Path.Combine(destinationRoot, "meta.json"), meta.ToJsonString(new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);
            ValidateGeneratedMappings(meta, targetPlan.Values, destinationRoot);
            var generatedModDirectory = Path.GetFileName(destinationRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            if (string.IsNullOrWhiteSpace(generatedModDirectory))
                throw new InvalidOperationException("RavaFit wrote the converted vanilla animation safely, but Penumbra could not register the generated mod: generated mod directory was invalid");
            var addResult = await _penumbra.AddModAsync(generatedModDirectory, cancellationToken).ConfigureAwait(false);
            if (!addResult.Success)
                throw new InvalidOperationException($"RavaFit wrote the converted vanilla animation safely, but Penumbra could not register the generated mod: {addResult.Error}");
            registered = true;
            await _penumbra.RefreshAsync(cancellationToken).ConfigureAwait(false);
            Progress = new(AnimationPortStage.Complete, 1f, "Done");
            return new AnimationPortResult(destinationName, destinationRoot, converted, unchanged, droppedTracks, bindings, skirtTracks, tailTracks, secondaryPartialPaps);
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            Progress = new(AnimationPortStage.Failed, 1f, "Failed");
            _log.Error(ex, "RavaFit vanilla animation port failed.");
            if (createdDestination && !registered && !string.IsNullOrWhiteSpace(destinationRoot) && Directory.Exists(destinationRoot))
            {
                try { Directory.Delete(destinationRoot, true); } catch { }
            }
            throw;
        }
        finally
        {
            if (!string.IsNullOrWhiteSpace(work))
            {
                try { Directory.Delete(work, true); } catch { }
            }
            Busy = false;
            _gate.Release();
        }
    }

    private static string SecondaryMotionSuffix(SecondaryMotionOptions options)
        => options switch
        {
            SecondaryMotionOptions.Skirt => " - Skirt physics",
            SecondaryMotionOptions.Tail => " - Tail physics",
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail => " - Skirt and tail physics",
            _ => string.Empty,
        };

    private static bool IsUpperBodyPap(string gamePath)
    {
        // The u_ companion is an upper-body overlay; adding pelvis/tail/skirt channels would
        // interfere with whichever independent lower-body motion the game is currently playing.
        return Path.GetFileName(gamePath).StartsWith("u_", StringComparison.OrdinalIgnoreCase);
    }

    private static void RequireRequestedSecondaryMotion(SecondaryMotionOptions requested, int skirtTracks, int tailTracks)
    {
        var missing = new List<string>();
        if (requested.HasFlag(SecondaryMotionOptions.Skirt) && skirtTracks == 0) missing.Add("skirt");
        if (requested.HasFlag(SecondaryMotionOptions.Tail) && tailTracks == 0) missing.Add("tail");
        if (missing.Count != 0)
            throw new InvalidDataException($"No {string.Join(" or ", missing)} secondary bone motion could be generated from the selected full-body animation and target skeleton. The selected skeleton has a requested chain, but the clip may be static, additive-only, upper-body-only, or incompatible with that chain; no physics mod was written.");
    }

    private static int AnimationPhaseOrder(string gamePath)
    {
        if (gamePath.EndsWith("_start.pap", StringComparison.OrdinalIgnoreCase)) return 0;
        if (gamePath.EndsWith("_loop.pap", StringComparison.OrdinalIgnoreCase)) return 1;
        if (gamePath.EndsWith("_end.pap", StringComparison.OrdinalIgnoreCase)) return 2;
        if (gamePath.EndsWith("_stop.pap", StringComparison.OrdinalIgnoreCase)) return 3;
        return 4;
    }

    private string[] ValidateExactVanillaSelection(IEnumerable<string> paths)
    {
        var normalized = paths.Select(AnimationPathPlan.Normalize).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (normalized.Length == 0)
            throw new InvalidDataException("The selected player animation has no exact PAP paths.");
        var invalid = normalized.Where(path => AnimationPathPlan.RaceCode(path) is null || !_skeletons.GameFileExists(path)).ToArray();
        if (invalid.Length > 0)
            throw new FileNotFoundException($"The selected player animation contains unavailable or unsupported PAPs: {string.Join(", ", invalid)}");
        return normalized.OrderBy(AnimationPhaseOrder).ThenBy(path => path, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private string[] ExpandVanillaSelection(IEnumerable<string> paths, Func<string, IReadOnlyList<string>>? resolveFamily = null)
    {
        resolveFamily ??= ResolveVanillaAnimationPhaseFamily;
        var expanded = paths.Select(path => (Path: path, Resolved: resolveFamily(path))).ToArray();
        var unresolved = expanded.Where(item => item.Resolved.Count == 0).Select(item => item.Path).ToArray();
        if (unresolved.Length > 0)
            throw new FileNotFoundException($"The selected vanilla animation family contains PAPs that could not be read safely: {string.Join(", ", unresolved)}");
        return expanded.SelectMany(item => item.Resolved).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(AnimationPhaseOrder).ThenBy(path => path, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private IReadOnlyList<string> ResolveVanillaAnimationPhaseFamily(string selectedGamePath)
    {
        var normalized = selectedGamePath.Trim().Replace('\\', '/').TrimStart('/');
        var suffixes = new[] { "_start.pap", "_loop.pap", "_end.pap", "_stop.pap" };
        var matchedSuffix = suffixes.FirstOrDefault(suffix => normalized.EndsWith(suffix, StringComparison.OrdinalIgnoreCase));
        if (matchedSuffix is not null)
        {
            var familyBase = normalized[..^matchedSuffix.Length];
            var phased = new List<string>(suffixes.Length);
            foreach (var suffix in suffixes)
            {
                var path = familyBase + suffix;
                if (!XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(path) || !_skeletons.GameFileExists(path)) continue;
                phased.Add(path);
            }
            return phased;
        }

        if (!XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(normalized) || !_skeletons.GameFileExists(normalized))
            return [];

        var output = new List<string>(1 + suffixes.Length) { normalized };
        var baseWithoutExtension = normalized.EndsWith(".pap", StringComparison.OrdinalIgnoreCase) ? normalized[..^4] : normalized;
        foreach (var suffix in suffixes)
        {
            var path = baseWithoutExtension + suffix;
            if (!XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(path) || !_skeletons.GameFileExists(path)) continue;
            output.Add(path);
        }
        return output;
    }

    private static void AppendRavaFitProvenance(JsonObject root, string sourceName, string actorLabel, string? replacementLabel, IEnumerable<string> paths)
    {
        var existing = ReadString(root, "Description")?.Trim() ?? string.Empty;
        var author = ReadString(root, "Author")?.Trim();
        var notice = $"RavaFit port of '{sourceName}' for {actorLabel}."
            + (string.IsNullOrWhiteSpace(author) ? string.Empty : $" Credit: {author}.")
            + " Check the original creator's permissions before sharing.";
        SetProperty(root, "Description", JsonValue.Create(AnimationDestinationLabel.WithOriginalDescription(existing, notice,
            AnimationDestinationLabel.Describe(replacementLabel, paths))));
    }

    private static JsonObject ReadMeta(PenumbraModInfo mod)
    {
        var metaPath = Path.Combine(mod.ModRoot, "meta.json");
        if (!File.Exists(metaPath)) throw new FileNotFoundException("The selected mod has no meta.json.", metaPath);
        return JsonNode.Parse(File.ReadAllText(metaPath), documentOptions: new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip })?.AsObject()
            ?? throw new InvalidDataException("The selected mod meta.json is not a JSON object.");
    }

    private static void CollectHumanPapGamePaths(JsonNode node, HashSet<string> output)
    {
        if (node is JsonArray array)
        {
            foreach (var child in array) if (child is not null) CollectHumanPapGamePaths(child, output);
            return;
        }
        if (node is not JsonObject obj) return;

        foreach (var pair in obj)
        {
            if ((string.Equals(pair.Key, "Files", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(pair.Key, "FileSwaps", StringComparison.OrdinalIgnoreCase))
                && pair.Value is JsonObject mappings)
            {
                foreach (var mapping in mappings)
                {
                    var normalized = AnimationPathPlan.Normalize(mapping.Key);
                    var match = HumanPapPathRegex().Match(normalized);
                    if (match.Success && XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(normalized)
                        && CharacterRaceCatalog.FromCode(match.Groups["race"].Value) is not null)
                    {
                        output.Add(AnimationPathPlan.Normalize(normalized));
                    }
                }
                continue;
            }
            if (pair.Value is not null) CollectHumanPapGamePaths(pair.Value, output);
        }
    }

    private static void RewriteAnimationMappings(JsonNode node, string sourceRaceCode, string targetRaceCode, IReadOnlyDictionary<string, string> targetPlan, Dictionary<string, SelectedAnimationSource> selectedAnimations)
    {
        if (node is JsonArray array)
        {
            foreach (var child in array) if (child is not null) RewriteAnimationMappings(child, sourceRaceCode, targetRaceCode, targetPlan, selectedAnimations);
            return;
        }
        if (node is not JsonObject obj) return;

        var filesProperty = obj.FirstOrDefault(pair => string.Equals(pair.Key, "Files", StringComparison.OrdinalIgnoreCase));
        var files = filesProperty.Value as JsonObject;
        if (!string.IsNullOrWhiteSpace(filesProperty.Key) && files is null)
            throw new InvalidDataException("Penumbra animation container has a Files property that is not an object.");
        if (files is not null)
            RewriteFilesMap(files, sourceRaceCode, targetRaceCode, targetPlan, selectedAnimations);

        var swapsProperty = obj.FirstOrDefault(pair => string.Equals(pair.Key, "FileSwaps", StringComparison.OrdinalIgnoreCase));
        if (!string.IsNullOrWhiteSpace(swapsProperty.Key) && swapsProperty.Value is not JsonObject)
            throw new InvalidDataException("Penumbra animation container has a FileSwaps property that is not an object.");
        if (swapsProperty.Value is JsonObject swaps)
        {
            if (files is null)
            {
                files = new JsonObject();
                obj[string.IsNullOrWhiteSpace(filesProperty.Key) ? "Files" : filesProperty.Key] = files;
            }
            RewriteFileSwapsMap(files, swaps, sourceRaceCode, targetRaceCode, targetPlan, selectedAnimations);
        }

        foreach (var pair in obj.ToArray())
        {
            if (string.Equals(pair.Key, "Files", StringComparison.OrdinalIgnoreCase)
                || string.Equals(pair.Key, "FileSwaps", StringComparison.OrdinalIgnoreCase))
                continue;
            if (pair.Value is not null) RewriteAnimationMappings(pair.Value, sourceRaceCode, targetRaceCode, targetPlan, selectedAnimations);
        }
    }

    private static void RewriteFilesMap(JsonObject files, string sourceRaceCode, string targetRaceCode, IReadOnlyDictionary<string, string> targetPlan, Dictionary<string, SelectedAnimationSource> selectedAnimations)
    {
        var changes = new List<(string OldKey, string? NewKey, JsonNode? Value)>();
        foreach (var pair in files.ToArray())
        {
            var normalizedKey = AnimationPathPlan.Normalize(pair.Key);
            var match = HumanPapPathRegex().Match(normalizedKey);
            if (!match.Success || !XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(normalizedKey)) continue;

            var race = match.Groups["race"].Value;
            if (!string.Equals(race, sourceRaceCode, StringComparison.OrdinalIgnoreCase)
                || !targetPlan.ContainsKey(normalizedKey))
            {
                // This copy is target-specific, so drop other player race/gender PAP mappings.
                changes.Add((pair.Key, null, null));
                continue;
            }

            if (pair.Value is not JsonValue value || !value.TryGetValue<string>(out var sourceRelative) || string.IsNullOrWhiteSpace(sourceRelative))
                throw new InvalidDataException($"Animation mapping '{pair.Key}' did not point to a physical PAP file.");

            var newKey = targetPlan[AnimationPathPlan.Normalize(normalizedKey)];
            var generatedRelative = GetGeneratedPapRelativePath(sourceRelative, targetRaceCode, newKey);
            RegisterSelectedAnimation(selectedAnimations, $"mod:{sourceRelative}|{newKey}", new SelectedAnimationSource(AnimationSourceKind.ModFile, sourceRelative, sourceRaceCode, generatedRelative, newKey));
            changes.Add((pair.Key, newKey, JsonValue.Create(generatedRelative)));
        }

        AnimationPathPlan.ReplaceMappings(files, changes);
    }

    private static void RewriteFileSwapsMap(JsonObject files, JsonObject swaps, string sourceRaceCode, string targetRaceCode, IReadOnlyDictionary<string, string> targetPlan, Dictionary<string, SelectedAnimationSource> selectedAnimations)
    {
        var removals = new List<string>();
        var additions = new List<(string Key, JsonNode Value)>();
        foreach (var pair in swaps.ToArray())
        {
            var originalGamePath = AnimationPathPlan.Normalize(pair.Key);
            var originalMatch = HumanPapPathRegex().Match(originalGamePath);
            if (!originalMatch.Success || !XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(originalGamePath)) continue;

            removals.Add(pair.Key);
            var targetedRace = originalMatch.Groups["race"].Value;
            if (!string.Equals(targetedRace, sourceRaceCode, StringComparison.OrdinalIgnoreCase)
                || !targetPlan.ContainsKey(originalGamePath))
                continue;

            if (pair.Value is not JsonValue value || !value.TryGetValue<string>(out var actualRaw) || string.IsNullOrWhiteSpace(actualRaw))
                throw new InvalidDataException($"Animation file swap '{pair.Key}' did not point at a vanilla game PAP.");
            var actualGamePath = actualRaw.Replace('\\', '/').TrimStart('/');
            var actualMatch = HumanPapPathRegex().Match(actualGamePath);
            if (!actualMatch.Success || !XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(actualGamePath))
                throw new NotSupportedException($"Animation file swap '{pair.Key}' points at '{actualGamePath}', which is not a supported player PAP.");

            var actualSourceRaceCode = actualMatch.Groups["race"].Value;
            if (CharacterRaceCatalog.FromCode(actualSourceRaceCode) is null)
                throw new NotSupportedException($"Animation file swap '{pair.Key}' uses unsupported source race c{actualSourceRaceCode}.");

            var newKey = targetPlan[AnimationPathPlan.Normalize(originalGamePath)];
            var generatedRelative = GetGeneratedPapRelativePath($"game:{actualGamePath}", targetRaceCode, newKey);
            RegisterSelectedAnimation(selectedAnimations, $"game:{actualGamePath}|{newKey}", new SelectedAnimationSource(AnimationSourceKind.GameFile, actualGamePath, actualSourceRaceCode, generatedRelative, newKey));
            additions.Add((newKey, JsonValue.Create(generatedRelative)!));
        }

        foreach (var key in removals) swaps.Remove(key);
        foreach (var addition in additions)
            AnimationPathPlan.SetMapping(files, addition.Key, addition.Value);
    }

    private static void RegisterSelectedAnimation(Dictionary<string, SelectedAnimationSource> selectedAnimations, string sourceId, SelectedAnimationSource source)
    {
        if (selectedAnimations.TryGetValue(sourceId, out var existing))
        {
            if (!string.Equals(existing.TargetRelative, source.TargetRelative, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(existing.SourceRaceCode, source.SourceRaceCode, StringComparison.OrdinalIgnoreCase)
                || existing.Kind != source.Kind)
                throw new InvalidDataException($"Animation source '{source.SourceReference}' resolved to conflicting target conversions.");
            return;
        }
        selectedAnimations[sourceId] = source;
    }

    private static string GetGeneratedPapRelativePath(string sourceRelative, string targetRaceCode, string targetGamePath)
    {
        var normalized = sourceRelative.Replace('\\', '/').TrimStart('/');
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(normalized.ToLowerInvariant() + "|" + targetGamePath.ToLowerInvariant()))).ToLowerInvariant();
        var fileName = Path.GetFileName(normalized);
        if (string.IsNullOrWhiteSpace(fileName) || !fileName.EndsWith(".pap", StringComparison.OrdinalIgnoreCase)) fileName = "animation.pap";
        return $"ravafit/animationport/{targetRaceCode}/{hash[..24]}-{fileName.ToLowerInvariant()}";
    }

    private static void ValidateGeneratedMappings(JsonNode metadata, IEnumerable<string> expectedTargets, string destinationRoot)
        => AnimationPathPlan.ValidateGeneratedMappings(metadata, expectedTargets,
            relative => File.Exists(SafeResolve(destinationRoot, relative)));

    private static void CopyDirectory(string source, string destination, CancellationToken cancellationToken)
    {
        Directory.CreateDirectory(destination);
        foreach (var directory in Directory.EnumerateDirectories(source, "*", SearchOption.AllDirectories))
        {
            cancellationToken.ThrowIfCancellationRequested();
            Directory.CreateDirectory(Path.Combine(destination, Path.GetRelativePath(source, directory)));
        }
        foreach (var file in Directory.EnumerateFiles(source, "*", SearchOption.AllDirectories))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var relative = Path.GetRelativePath(source, file);
            if (relative.EndsWith(".ravafit-last.bak", StringComparison.OrdinalIgnoreCase)
                || Path.GetFileName(relative).Contains(".ravafit-", StringComparison.OrdinalIgnoreCase) && relative.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            var target = Path.Combine(destination, relative);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target, false);
        }
    }

    private static string SafeResolve(string root, string relative)
    {
        var fullRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root)) + Path.DirectorySeparatorChar;
        var full = Path.GetFullPath(Path.Combine(root, relative));
        if (!full.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException($"Mod file path escapes its folder: {relative}");
        return full;
    }

    private static string SanitizeDirectoryName(string value)
    {
        foreach (var c in Path.GetInvalidFileNameChars()) value = value.Replace(c, '_');
        return value.Trim().TrimEnd('.');
    }

    private static string? ReadString(JsonObject obj, string name)
    {
        foreach (var pair in obj)
            if (string.Equals(pair.Key, name, StringComparison.OrdinalIgnoreCase) && pair.Value is JsonValue value && value.TryGetValue<string>(out var result))
                return result;
        return null;
    }

    private static int? ReadInt(JsonObject obj, string name)
    {
        foreach (var pair in obj)
            if (string.Equals(pair.Key, name, StringComparison.OrdinalIgnoreCase) && pair.Value is JsonValue value && value.TryGetValue<int>(out var result))
                return result;
        return null;
    }

    private static void SetProperty(JsonObject obj, string name, JsonNode? value)
    {
        var existing = obj.FirstOrDefault(pair => string.Equals(pair.Key, name, StringComparison.OrdinalIgnoreCase)).Key;
        obj[string.IsNullOrWhiteSpace(existing) ? name : existing] = value;
    }
}
