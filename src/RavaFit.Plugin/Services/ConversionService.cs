using System.Text.Json;
using System.Text.Json.Serialization;
using Dalamud.Plugin.Services;
using RavaFit.Core.Models;
using RavaFit.Core.Conversion;
using RavaFit.Core.Skeletons;
using RavaFit.Core.Penumbra;
using RavaFit.ModelBridge;

namespace RavaFit.Services;

internal sealed partial class ConversionService
{
    private readonly PenumbraService _penumbra;
    private readonly IDataManager _dataManager;
    private readonly SolverHostService _solver;
    private readonly ModelBridgeService _bridge;
    private readonly BodyLibraryService _bodies;
    private readonly IPluginLog _log;
    private readonly GeneratedModelStore _store = new();
    private readonly PenumbraV4Writer _writer = new();
    private readonly SemaphoreSlim _conversionGate = new(1, 1);
    private readonly object _coverageCacheLock = new();
    private readonly Dictionary<string, GarmentCoverageResult> _coverageCache = new(StringComparer.OrdinalIgnoreCase);

    internal void InvalidateCoverageCache()
    {
        lock (_coverageCacheLock) _coverageCache.Clear();
    }


    private sealed record SharedPayloadRig([property: JsonPropertyName("canonical_glb")] string CanonicalGlb,
        [property: JsonPropertyName("actor_glb")] string ActorGlb);
    private sealed record TargetBodyArtifacts(Dictionary<string, string> Glbs, Dictionary<string, string> Mdls, Dictionary<string, SharedPayloadRig> SharedRigs);
    private sealed record TargetBodyArtifact(string Glb, string Mdl, string PayloadRace, SharedPayloadRig? Alignment);
    private sealed record VanillaSourceBodyArtifact(string Glb, string Mdl, string GamePath, string RaceCode);
    private sealed record PreparedOutfitFit(string SpecPath, string SolvedGlb, string FileName, string BuildDetail, Func<JsonElement, Task> BuildAsync);

    public ConversionService(PenumbraService penumbra, IDataManager dataManager, SolverHostService solver, ModelBridgeService bridge, BodyLibraryService bodies, IPluginLog log)
    {
        _penumbra = penumbra;
        _dataManager = dataManager;
        _solver = solver;
        _bridge = bridge;
        _bodies = bodies;
        _log = log;
    }

    public bool Busy => _conversionGate.CurrentCount == 0;
    public ConversionProgress Progress { get; private set; } = new(ConversionStage.Idle, 0);
    public string LastError { get; private set; } = string.Empty;
    public string LastWarning { get; private set; } = string.Empty;
    public event Action? ProgressChanged;

    public async Task<GarmentCoverageResult> AnalyseCoverageAsync(PenumbraModInfo mod, string groupKey, string optionKey, ModelRedirect model, CancellationToken cancellationToken = default, bool detectSourceBodies = true, string? sourceSkeletonChoiceId = null, string? restrictSourceBodyId = null, Guid? collectionId = null)
    {
        if (!_solver.Ready)
            throw new InvalidOperationException("RavaFit is still getting ready.");
        RequireBridgeAvailable();

        var metaPath = Path.Combine(mod.ModRoot, "meta.json");
        var document = PenumbraV4Document.Load(metaPath);
        var selectedGroup = document.GetGroup(groupKey);
        var selectedOption = document.GetOption(selectedGroup, optionKey);
        var physicalMdl = document.ResolvePhysicalPath(model);
        if (!File.Exists(physicalMdl))
            throw new FileNotFoundException("The selected Penumbra model redirection does not exist.", physicalMdl);

        var activeSettings = _penumbra.GetCurrentOptionSettings(mod, collectionId);
        var estOverrides = document.GetEstSkeletonOverrides(groupKey, optionKey, model.GamePath, activeSettings)
            .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
            .ToArray();
        var originalRequest = new ModelExportRequest(model.GamePath, physicalMdl, string.Empty, estOverrides, SkeletonChoiceId: sourceSkeletonChoiceId);
        var skeletonPaths = await _bridge.ResolveSourceRigAsync(originalRequest, ResolveRaceCode(model.GamePath),
            sourceSkeletonChoiceId == SkeletonLibrary.Vanilla, cancellationToken).ConfigureAwait(false);
        var rigStamp = string.Join(";", skeletonPaths.Select(path =>
        {
            if (!Path.IsPathRooted(path)) return path;
            using var input = File.OpenRead(path);
            return path + ":" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(input));
        }));
        var info = new FileInfo(physicalMdl);
        var metaInfo = new FileInfo(metaPath);
        var cacheKey = string.Join("|", mod.Directory, groupKey, optionKey, selectedGroup.Name, selectedOption.Name, model.GamePath, info.Length, info.LastWriteTimeUtc.Ticks, metaInfo.LastWriteTimeUtc.Ticks, _bodies.CatalogueStamp, detectSourceBodies ? "source-detect" : "coverage-only", sourceSkeletonChoiceId, rigStamp, restrictSourceBodyId, collectionId);
        lock (_coverageCacheLock)
        {
            if (_coverageCache.TryGetValue(cacheKey, out var cached))
                return cached;
        }

        await _conversionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        string? work = null;
        try
        {
            // Recheck after the wait in case another request already filled the cache.
            lock (_coverageCacheLock)
            {
                if (_coverageCache.TryGetValue(cacheKey, out var cached))
                    return cached;
            }

            work = CreateWorkDirectory("coverage");
            var sourceGlb = Path.Combine(work, "source.glb");
            await _bridge.ExportAsync(originalRequest with { OutputGlbPath = sourceGlb, SkeletonPathsOverride = skeletonPaths }, cancellationToken).ConfigureAwait(false);
            if (!File.Exists(sourceGlb) || new FileInfo(sourceGlb).Length == 0)
                throw new InvalidDataException("RavaFit couldn't prepare the selected model for fitting.");

            using var reply = await _solver.CallAsync("analyze_coverage", new { glb = sourceGlb, game_path = model.GamePath }, cancellationToken).ConfigureAwait(false);
            var root = reply.RootElement;
            var physicalBodySlot = TryResolveBodyModelSlot(model.GamePath);
            var primary = root.TryGetProperty("primary_slot", out var primaryNode) && primaryNode.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(primaryNode.GetString())
                ? primaryNode.GetString()!
                : physicalBodySlot ?? throw new InvalidDataException($"RavaFit couldn't work out which body shape {model.FileName} should fit against.");
            var slots = new Dictionary<string, GarmentCoverageSlot>(StringComparer.OrdinalIgnoreCase);
            if (root.TryGetProperty("slots", out var slotsNode) && slotsNode.ValueKind == JsonValueKind.Object)
            {
                foreach (var slot in BodySlots.All)
                {
                    if (!slotsNode.TryGetProperty(slot, out var slotNode) || slotNode.ValueKind != JsonValueKind.Object)
                        continue;
                    var recommended = slotNode.TryGetProperty("recommended", out var recommendedNode)
                        && (recommendedNode.ValueKind is JsonValueKind.True or JsonValueKind.False)
                        && recommendedNode.GetBoolean();
                    var isPrimary = slotNode.TryGetProperty("primary", out var primaryFlagNode)
                        && (primaryFlagNode.ValueKind is JsonValueKind.True or JsonValueKind.False)
                        && primaryFlagNode.GetBoolean();
                    var confidence = slotNode.TryGetProperty("confidence", out var confidenceNode) && confidenceNode.TryGetSingle(out var value) ? value : 0f;
                    var reason = slotNode.TryGetProperty("reason", out var reasonNode) && reasonNode.ValueKind == JsonValueKind.String ? reasonNode.GetString() ?? string.Empty : string.Empty;
                    slots[slot] = new GarmentCoverageSlot(slot, recommended, isPrimary, confidence, reason);
                }
            }

            foreach (var slot in BodySlots.All)
                if (!slots.ContainsKey(slot))
                    slots[slot] = new GarmentCoverageSlot(slot, string.Equals(slot, primary, StringComparison.OrdinalIgnoreCase), string.Equals(slot, primary, StringComparison.OrdinalIgnoreCase), string.Equals(slot, primary, StringComparison.OrdinalIgnoreCase) ? 1f : 0f, string.Equals(slot, primary, StringComparison.OrdinalIgnoreCase) ? "Primary XIV model slot" : "No strong interaction detected");

            var sourceMatches = new Dictionary<string, SourceBodyMatch>(StringComparer.OrdinalIgnoreCase);
            if (detectSourceBodies)
            {
                try
                {
                    var requiredSlots = BodySlots.All.Where(slot => slots[slot].Primary || slots[slot].Recommended).ToArray();
                    var preferredRaceCode = ResolveRaceCode(model.GamePath);
                    var preferredGender = CharacterRaceCatalog.FromCode(preferredRaceCode)?.Gender;
                    var candidates = requiredSlots.SelectMany(slot => _bodies.ForSlot(slot)).Where(variant => variant.SupportsGender(preferredGender) && (restrictSourceBodyId is null || restrictSourceBodyId.Split('|').Contains(variant.BodyId, StringComparer.OrdinalIgnoreCase))).ToArray();
                    if (candidates.Length > 0)
                    {
                        using var sourceReply = await _solver.CallAsync("detect_source_bodies", new
                        {
                            glb = sourceGlb,
                            game_path = model.GamePath,
                            preferred_race_code = preferredRaceCode,
                            required_slots = requiredSlots,
                            primary_slot = primary,
                            source_context = new
                            {
                                mod = mod.Name,
                                group = selectedGroup.Name,
                                option = selectedOption.Name,
                            },
                            candidates = candidates.Select(v => new
                            {
                                rbody = v.RBodyPath,
                                collection = v.Collection,
                                body_id = v.BodyId,
                                body = v.BodyName,
                                slot = v.Slot,
                                variant_id = v.VariantId,
                                variant = v.VariantName,
                                race_codes = v.RaceCodes,
                            }).ToArray(),
                        }, cancellationToken).ConfigureAwait(false);
                        var sourceRoot = sourceReply.RootElement;
                        if (sourceRoot.TryGetProperty("matches", out var matchesNode) && matchesNode.ValueKind == JsonValueKind.Array)
                        {
                            foreach (var matchNode in matchesNode.EnumerateArray())
                            {
                                if (!matchNode.TryGetProperty("slot", out var slotNode) || slotNode.ValueKind != JsonValueKind.String
                                    || !matchNode.TryGetProperty("rbody", out var rbodyNode) || rbodyNode.ValueKind != JsonValueKind.String
                                    || !matchNode.TryGetProperty("body_id", out var bodyNode) || bodyNode.ValueKind != JsonValueKind.String
                                    || !matchNode.TryGetProperty("variant_id", out var variantNode) || variantNode.ValueKind != JsonValueKind.String)
                                    continue;
                                var slot = slotNode.GetString()!;
                                var variant = _bodies.ResolveVariant(rbodyNode.GetString()!, bodyNode.GetString()!, slot, variantNode.GetString()!);
                                if (variant is null)
                                    continue;
                                var confidence = matchNode.TryGetProperty("confidence", out var confidenceNode) && confidenceNode.TryGetSingle(out var confidenceValue) ? confidenceValue : 0f;
                                var reason = matchNode.TryGetProperty("reason", out var reasonNode) && reasonNode.ValueKind == JsonValueKind.String ? reasonNode.GetString() ?? string.Empty : string.Empty;
                                sourceMatches[slot] = new SourceBodyMatch(slot, variant, confidence, reason);
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                    // Source inference helps, but it is not required for conversion.
                    _log.Debug(ex, "Automatic source-body matching could not resolve {GamePath}", model.GamePath);
                }
            }

            var sourceContainsBody = !root.TryGetProperty("source_contains_body", out var sourceContainsBodyNode)
                || sourceContainsBodyNode.ValueKind != JsonValueKind.False;
            var result = new GarmentCoverageResult(primary, slots, sourceMatches, sourceContainsBody);
            lock (_coverageCacheLock)
                _coverageCache[cacheKey] = result;
            return result;
        }
        finally
        {
            if (!string.IsNullOrWhiteSpace(work))
            {
                try { Directory.Delete(work, true); }
                catch (Exception ex) { _log.Debug(ex, "RavaFit could not remove coverage-analysis work directory {Directory}", work); }
            }
            _conversionGate.Release();
        }
    }

    public async Task<V4AppendResult> RunRoundTripAsync(RoundTripRequest request, CancellationToken cancellationToken = default)
    {
        await _conversionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            LastError = string.Empty;
            LastWarning = string.Empty;
            RequireBridgeAvailable();
            SetProgress(ConversionStage.Preparing, 0.05f, "Preparing");
            var work = CreateWorkDirectory("roundtrip");
            var glb = Path.Combine(work, "source.glb");

            var document = PenumbraV4Document.Load(Path.Combine(request.ModRoot, "meta.json"));
            var mod = new PenumbraModInfo(request.ModDirectory, request.ModName, request.ModRoot);
            var activeSettings = _penumbra.GetCurrentOptionSettings(mod);
            var estOverrides = document.GetEstSkeletonOverrides(request.GroupKey, request.SourceOptionKey, request.GamePath, activeSettings)
                .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
                .ToArray();
            var exportRequest = new ModelExportRequest(request.GamePath, request.SourceMdlPath, glb, estOverrides);
            var skeletonPaths = _bridge.ResolveSkeletonPaths(exportRequest);

            SetProgress(ConversionStage.Exporting, 0.25f, skeletonPaths.Count > 1 ? "Exporting model + supplemental skeleton" : "Exporting model");
            await _bridge.ExportAsync(exportRequest with { SkeletonPathsOverride = skeletonPaths }, cancellationToken).ConfigureAwait(false);
            if (!File.Exists(glb) || new FileInfo(glb).Length == 0)
                throw new InvalidDataException("Model bridge did not produce a GLB.");

            SetProgress(ConversionStage.Building, 0.55f, "Building model");
            var mdl = await _bridge.ImportAsync(new ModelImportRequest(request.GamePath, request.SourceMdlPath, glb), cancellationToken).ConfigureAwait(false);
            var generated = await _store.WriteAsync(request.ModRoot, request.GamePath, request.OutputOptionName, mdl, cancellationToken).ConfigureAwait(false);

            SetProgress(ConversionStage.UpdatingPenumbra, 0.80f, "Updating Penumbra");
            V4AppendResult result;
            try
            {
                result = await _writer.AppendClonedOptionAsync(new V4AppendRequest(
                    Path.Combine(request.ModRoot, "meta.json"),
                    request.GroupKey,
                    request.SourceOptionKey,
                    request.OutputOptionName,
                    new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                    {
                        [generated.GamePath] = generated.RelativePath,
                    }), cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                DeleteUnreferencedGeneratedFile(generated);
                throw;
            }

            var reloadResult = await _penumbra.ReloadAsync(mod, cancellationToken).ConfigureAwait(false);
            if (!reloadResult.Success)
                throw new InvalidOperationException($"The new option was written safely, but Penumbra reload failed: {reloadResult.Error}");

            SetProgress(ConversionStage.Complete, 1.0f, "Complete");
            return result;
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            SetProgress(ConversionStage.Failed, 1.0f, "Failed");
            _log.Error(ex, "RavaFit round-trip failed.");
            throw;
        }
        finally
        {
            _conversionGate.Release();
        }
    }

    public async Task<V4AppendResult> RunConversionAsync(ConversionRequest request, CancellationToken cancellationToken = default, bool allowClearancePreview = false)
    {
        await _conversionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            LastError = string.Empty;
            LastWarning = string.Empty;
            RequireBridgeAvailable();
            if (!_solver.Ready || !_solver.ConversionReady)
                throw new InvalidOperationException("Solver conversion engine is not ready.");
            if (request.Models.Count != 1)
                throw new NotSupportedException("The first vertical slice converts one MDL at a time. Multi-MDL transactions come after the single-model path is verified.");
            if (request.Slots.Count == 0)
                throw new InvalidOperationException("Select at least one body slot.");

            var model = request.Models[0];
            var document = PenumbraV4Document.Load(Path.Combine(request.ModRoot, "meta.json"));
            var physicalMdl = document.ResolvePhysicalPath(model);
            if (!File.Exists(physicalMdl))
                throw new FileNotFoundException("The selected Penumbra model redirection does not exist.", physicalMdl);

            var physicalBodySlot = TryResolveBodyModelSlot(model.GamePath);
            var modelSlot = ResolvePrimaryBodySlot(model.GamePath, request.PrimaryBodySlot);
            var modelRaceCode = ResolveRaceCode(model.GamePath);
            // Accessory slots are fit-only; coverage chooses their body support region.
            var slots = request.Slots.ToArray();
            var useVanillaSourceBody = slots.Length > 0 && slots.All(selection => selection.Source is null);
            var (sourceContainsBody, transplantTargetBody, fitOnly) = ResolveBodyOutputPolicy(model.GamePath, request.SourceContainsBody, request.TransplantTargetBody);
            ValidateStandardBodySelections(slots, modelRaceCode, useVanillaSourceBody);
            if (slots.Any(selection => IsResolvedLalafellTarget(selection.Target, modelRaceCode)))
            {
                var guard = LalafellContentGuard.InspectOutfit(
                    new PenumbraModInfo(request.ModDirectory, request.ModName, request.ModRoot),
                    [(request.GroupKey, request.SourceOptionKey)],
                    slots.SelectMany(selection => new BodyVariantInfo?[] { selection.Source, selection.Target }).OfType<BodyVariantInfo>());
                if (guard.Blocked)
                    throw new NotSupportedException("RavaFit will not create an explicit/NSFW Lalafell outfit conversion. Evidence: " + string.Join("; ", guard.Reasons));
            }
            if (!slots.Any(s => string.Equals(s.Slot, modelSlot, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException($"The selected {modelSlot} model requires a {modelSlot} source and target body selection.");

            var work = CreateWorkDirectory("convert");
            var sourceGlb = Path.Combine(work, "source.glb");
            var sourceRestGlb = Path.Combine(work, "source-rest.glb");
            var solvedGlb = Path.Combine(work, "solved.glb");
            var specPath = Path.Combine(work, "conversion.json");

            var penumbraMod = new PenumbraModInfo(request.ModDirectory, request.ModName, request.ModRoot);
            var activeSettings = _penumbra.GetCurrentOptionSettings(penumbraMod);
            var estOverrides = document.GetEstSkeletonOverrides(request.GroupKey, request.SourceOptionKey, model.GamePath, activeSettings)
                .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
                .ToArray();
            var sourceExport = new ModelExportRequest(model.GamePath, physicalMdl, sourceRestGlb, estOverrides);
            var targetExport = new ModelExportRequest(model.GamePath, physicalMdl, sourceGlb, estOverrides);
            var sourceSkeletonPaths = await _bridge.ResolveSourceRigAsync(sourceExport, modelRaceCode, useVanillaSourceBody, cancellationToken).ConfigureAwait(false);
            var skeletonPaths = await ResolveTargetSkeletonPathsAsync(targetExport, slots, request.SupportContext, modelRaceCode, modelRaceCode, work, cancellationToken).ConfigureAwait(false);
            var distinctRigs = !sourceSkeletonPaths.SequenceEqual(skeletonPaths, StringComparer.OrdinalIgnoreCase);
            var targetRigRequest = targetExport with { SkeletonPathsOverride = skeletonPaths };
            var missingBones = await _bridge.FindMissingBonesAsync(targetRigRequest, cancellationToken).ConfigureAwait(false);
            ValidateProxyRequirement(missingBones, distinctRigs, useVanillaSourceBody);

            SetProgress(ConversionStage.Exporting, 0.10f, skeletonPaths.Count > 1 ? "Exporting model + supplemental skeleton" : "Exporting model");
            if (distinctRigs)
                await _bridge.ExportAsync(sourceExport with { SkeletonPathsOverride = sourceSkeletonPaths }, cancellationToken).ConfigureAwait(false);
            if (missingBones.Count == 0)
                await _bridge.ExportAsync(targetRigRequest, cancellationToken).ConfigureAwait(false);

            SetProgress(ConversionStage.Preparing, 0.20f, "Preparing target body regions");
            var targetBodies = await PrepareTargetBodiesAsync(slots, work, modelRaceCode, estOverrides, skeletonPaths, null, cancellationToken).ConfigureAwait(false);
            var targetProxyBoneMap = await PrepareRigProxyAsync(missingBones, sourceRestGlb, sourceGlb,
                targetBodies.Glbs[modelSlot], slots, modelRaceCode, cancellationToken).ConfigureAwait(false);
            var vanillaSourceBodies = useVanillaSourceBody
                ? await PrepareVanillaSourceBodiesAsync(slots, work, modelRaceCode, estOverrides, sourceSkeletonPaths, cancellationToken).ConfigureAwait(false)
                : null;

            var sourceSharedRigs = await PrepareSourceSharedRigsAsync(slots, work, modelRaceCode, estOverrides, sourceSkeletonPaths,
                distinctRigs ? sourceRestGlb : sourceGlb, cancellationToken).ConfigureAwait(false);
            var spec = new
            {
                game_path = model.GamePath,
                model_slot = modelSlot,
                source_glb = sourceGlb,
                source_rest_glb = distinctRigs ? sourceRestGlb : null,
                target_proxy_bone_map = targetProxyBoneMap,
                source_race_code = modelRaceCode,
                target_race_code = modelRaceCode,
                source_body_glbs = vanillaSourceBodies?.ToDictionary(pair => pair.Key, pair => pair.Value.Glb, StringComparer.OrdinalIgnoreCase),
                shared_payload_rigs = new { source = sourceSharedRigs, target = targetBodies.SharedRigs },
                target_body_glbs = targetBodies.Glbs,
                allow_clearance_preview = allowClearancePreview,
                output_glb = solvedGlb,
                source_body_mode = useVanillaSourceBody ? "vanilla" : "rbody",
                support_context = BuildSupportContext(request.SupportContext, modelRaceCode, modelRaceCode),
                source_contains_body = sourceContainsBody,
                transplant_target_body = transplantTargetBody,
                fit_only = fitOnly,
                slots = slots.Select(s => new
                {
                    slot = s.Slot,
                    source_mode = useVanillaSourceBody ? "vanilla" : "rbody",
                    source_race_code = modelRaceCode,
                    target_race_code = modelRaceCode,
                    target_support_surface = s.Target.IsSmallclothesSupport ? "smallclothes" : "body",
                    source = useVanillaSourceBody || s.Source is null ? null : new { rbody = s.Source!.RBodyPath, body = s.Source!.BodyId, variant = s.Source!.VariantId, payload_race_code = ResolveBodyRaceCode(s.Source!, modelRaceCode) },
                    target = new { rbody = s.Target.RBodyPath, body = s.Target.BodyId, variant = s.Target.VariantId, payload_race_code = ResolveBodyRaceCode(s.Target, modelRaceCode) },
                }).ToArray(),
            };
            await File.WriteAllTextAsync(specPath, JsonSerializer.Serialize(spec, new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);

            SetProgress(ConversionStage.Fitting, 0.35f, "Fitting");
            using var reply = await _solver.CallAsync("convert", new { spec = specPath }, cancellationToken).ConfigureAwait(false);
            RecordSolverWarnings(reply.RootElement);
            if (!reply.RootElement.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
                throw new InvalidOperationException("Solver conversion did not complete successfully.");
            if (!File.Exists(solvedGlb))
                throw new FileNotFoundException("Solver did not produce solved.glb.", solvedGlb);

            SetProgress(ConversionStage.Building, 0.68f, transplantTargetBody ? "Building model + restoring native body" : "Building garment-only model");
            var mdl = await _bridge.ImportAsync(new ModelImportRequest(model.GamePath, physicalMdl, solvedGlb), cancellationToken).ConfigureAwait(false);
            var nativeTransplant = NativeBodyTransplantPolicy.ShouldTransplant(transplantTargetBody, reply.RootElement);
            if (nativeTransplant)
                mdl = await RestoreNativeTargetBodyAsync(mdl, physicalMdl, work, reply.RootElement, targetBodies.Mdls, cancellationToken).ConfigureAwait(false);
            if (missingBones.Count > 0)
                await ValidateNativeRigAsync(targetRigRequest, mdl, work, cancellationToken).ConfigureAwait(false);
            var generated = await _store.WriteAsync(request.ModRoot, model.GamePath, request.OutputOptionName, mdl, cancellationToken).ConfigureAwait(false);
            var generatedSupportFiles = new List<string>();

            SetProgress(ConversionStage.UpdatingPenumbra, 0.84f, transplantTargetBody ? "Updating Penumbra + target body options" : "Updating Penumbra");
            V4AppendResult result;
            try
            {
                var targetBodyGroups = Array.Empty<V4TargetBodyGroupRequest>();
                if (nativeTransplant && physicalBodySlot is not null)
                {
                    var primarySelection = slots.Single(selection => string.Equals(selection.Slot, modelSlot, StringComparison.OrdinalIgnoreCase));
                    var preparedBodyOptions = await _bodies.PrepareTargetBodyOptionsAsync(primarySelection.Target, modelSlot, ResolveBodyRaceCode(primarySelection.Target, modelRaceCode), request.ModRoot, cancellationToken).ConfigureAwait(false);
                    generatedSupportFiles.AddRange(preparedBodyOptions.CreatedFiles);
                    targetBodyGroups = preparedBodyOptions.Groups.Select(group => new V4TargetBodyGroupRequest(
                        request.GroupKey, request.OutputOptionName, group.BodyName, group.Slot, model.GamePath, group.SourceKey, group.Group)).ToArray();
                }
                var append = new V4AppendRequest(
                    Path.Combine(request.ModRoot, "meta.json"), request.GroupKey, request.SourceOptionKey, request.OutputOptionName,
                    new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { [generated.GamePath] = generated.RelativePath });
                result = targetBodyGroups.Length > 0
                    ? (await _writer.AppendClonedOptionsWithTargetBodyGroupsAsync([append], targetBodyGroups, cancellationToken).ConfigureAwait(false)).Single()
                    : await _writer.AppendClonedOptionAsync(append, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                DeleteUnreferencedGeneratedFile(generated);
                foreach (var support in generatedSupportFiles) DeleteUnreferencedSupportFile(support);
                throw;
            }
            var reloadResult = await _penumbra.ReloadAsync(penumbraMod, cancellationToken).ConfigureAwait(false);
            if (!reloadResult.Success)
                throw new InvalidOperationException($"Conversion was written safely, but Penumbra reload failed: {reloadResult.Error}");

            SetProgress(ConversionStage.Complete, 1.0f, "Complete");
            return result;
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            SetProgress(ConversionStage.Failed, 1.0f, "Failed");
            _log.Error(ex, "RavaFit conversion failed.");
            throw;
        }
        finally
        {
            _conversionGate.Release();
        }
    }


    public async Task<IReadOnlyList<V4AppendResult>> RunOutfitConversionAsync(IReadOnlyList<ConversionRequest> requests, CancellationToken cancellationToken = default, bool allowClearancePreview = false, Guid? collectionId = null)
    {
        await _conversionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        var generatedFiles = new List<GeneratedModelFile>();
        var generatedSupportFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var targetBodyGroups = new List<V4TargetBodyGroupRequest>();
        var metaCommitted = false;
        try
        {
            LastError = string.Empty;
            LastWarning = string.Empty;
            RequireBridgeAvailable();
            if (!_solver.Ready || !_solver.ConversionReady)
                throw new InvalidOperationException("Solver conversion engine is not ready.");
            if (requests.Count == 0)
                throw new InvalidOperationException("Select at least one outfit row to convert.");

            var request = requests[0];
            if (requests.Any(candidate => !string.Equals(candidate.ModDirectory, request.ModDirectory, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(candidate.ModRoot, request.ModRoot, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException("All outfit rows must belong to the same Penumbra mod.");

            var workItems = requests.SelectMany(candidate => candidate.Models.Select(model => (Request: candidate, Model: model))).ToArray();
            if (workItems.Length == 0)
                throw new InvalidOperationException("Select at least one outfit model to convert.");

            var document = PenumbraV4Document.Load(Path.Combine(request.ModRoot, "meta.json"));
            var penumbraMod = new PenumbraModInfo(request.ModDirectory, request.ModName, request.ModRoot);
            var standardTargetsLalafell = requests.Any(candidate => candidate.Slots.Any(selection =>
            {
                var preferredRaceCode = selection.RaceCode ?? candidate.Models.Select(model => TryResolveRaceCode(model.GamePath)).FirstOrDefault(code => !string.IsNullOrWhiteSpace(code));
                return !string.IsNullOrWhiteSpace(preferredRaceCode) && IsResolvedLalafellTarget(selection.Target, preferredRaceCode!);
            }));
            if (standardTargetsLalafell)
            {
                var guard = LalafellContentGuard.InspectOutfit(
                    penumbraMod,
                    requests.Select(candidate => (candidate.GroupKey, candidate.SourceOptionKey)).Distinct().ToArray(),
                    requests.SelectMany(candidate => candidate.Slots).SelectMany(selection => new BodyVariantInfo?[] { selection.Source, selection.Target }).OfType<BodyVariantInfo>());
                if (guard.Blocked)
                    throw new NotSupportedException("RavaFit will not create an explicit/NSFW Lalafell outfit conversion. Evidence: " + string.Join("; ", guard.Reasons));
            }
            var activeSettings = _penumbra.GetCurrentOptionSettings(penumbraMod, collectionId);
            var appendMaps = new Dictionary<string, (string GroupKey, string SourceOptionKey, string OutputOptionName, Dictionary<string, string> Redirects)>(StringComparer.OrdinalIgnoreCase);
            var targetBodyArtifactCache = new Dictionary<string, TargetBodyArtifact>(StringComparer.Ordinal);
            var preparedFits = new List<PreparedOutfitFit>(workItems.Length);

            for (var index = 0; index < workItems.Length; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var item = workItems[index];
                var itemRequest = item.Request;
                var model = item.Model;
                if (itemRequest.Slots.Count == 0)
                    throw new InvalidOperationException($"{model.FileName} has no source/target body context.");
                var physicalMdl = document.ResolvePhysicalPath(model);
                if (!File.Exists(physicalMdl))
                    throw new FileNotFoundException("The selected Penumbra model redirection does not exist.", physicalMdl);

                var physicalBodySlot = TryResolveBodyModelSlot(model.GamePath);
                var modelSlot = ResolvePrimaryBodySlot(model.GamePath, itemRequest.PrimaryBodySlot);
                var modelRaceCode = ResolveRaceCode(model.GamePath);
                var slots = itemRequest.Slots.ToArray();
                var useVanillaSourceBody = slots.Length > 0 && slots.All(selection => selection.Source is null);
                var (sourceContainsBody, transplantTargetBody, fitOnly) = ResolveBodyOutputPolicy(model.GamePath, itemRequest.SourceContainsBody, itemRequest.TransplantTargetBody);
                ValidateStandardBodySelections(slots, modelRaceCode, useVanillaSourceBody);
                if (!slots.Any(s => string.Equals(s.Slot, modelSlot, StringComparison.OrdinalIgnoreCase)))
                    throw new InvalidOperationException($"The selected {modelSlot} model requires a {modelSlot} source and target body selection.");

                var fractionStart = (float)index / workItems.Length;
                var fractionEnd = (float)(index + 1) / workItems.Length;
                float Step(float local) => 0.04f + ((fractionStart + ((fractionEnd - fractionStart) * local)) * 0.20f);
                var prefix = $"{index + 1}/{workItems.Length} {model.FileName}";

                var work = CreateWorkDirectory("outfit");
                var sourceGlb = Path.Combine(work, "source.glb");
                var sourceRestGlb = Path.Combine(work, "source-rest.glb");
                var solvedGlb = Path.Combine(work, "solved.glb");
                var specPath = Path.Combine(work, "conversion.json");

                var estOverrides = document.GetEstSkeletonOverrides(itemRequest.GroupKey, itemRequest.SourceOptionKey, model.GamePath, activeSettings)
                    .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
                    .ToArray();
                var sourceExport = new ModelExportRequest(model.GamePath, physicalMdl, sourceRestGlb, estOverrides);
                var targetExport = new ModelExportRequest(model.GamePath, physicalMdl, sourceGlb, estOverrides);
                var sourceSkeletonPaths = await _bridge.ResolveSourceRigAsync(sourceExport, modelRaceCode, useVanillaSourceBody, cancellationToken).ConfigureAwait(false);
                var skeletonPaths = await ResolveTargetSkeletonPathsAsync(targetExport, slots, itemRequest.SupportContext, modelRaceCode, modelRaceCode, work, cancellationToken).ConfigureAwait(false);
                var distinctRigs = !sourceSkeletonPaths.SequenceEqual(skeletonPaths, StringComparer.OrdinalIgnoreCase);
                var targetRigRequest = targetExport with { SkeletonPathsOverride = skeletonPaths };
                var missingBones = await _bridge.FindMissingBonesAsync(targetRigRequest, cancellationToken).ConfigureAwait(false);
                ValidateProxyRequirement(missingBones, distinctRigs, useVanillaSourceBody);

                SetProgress(ConversionStage.Exporting, Step(0.08f), $"{prefix} — exporting");
                if (distinctRigs)
                    await _bridge.ExportAsync(sourceExport with { SkeletonPathsOverride = sourceSkeletonPaths }, cancellationToken).ConfigureAwait(false);
                if (missingBones.Count == 0)
                {
                    await _bridge.ExportAsync(targetRigRequest, cancellationToken).ConfigureAwait(false);
                    if (!File.Exists(sourceGlb) || new FileInfo(sourceGlb).Length == 0)
                        throw new InvalidDataException($"Model bridge did not produce a GLB for {model.FileName}.");
                }

                SetProgress(ConversionStage.Preparing, Step(0.22f), $"{prefix} — preparing body support regions");
                var targetBodies = await PrepareTargetBodiesAsync(slots, work, modelRaceCode, estOverrides, skeletonPaths, targetBodyArtifactCache, cancellationToken).ConfigureAwait(false);
                var targetProxyBoneMap = await PrepareRigProxyAsync(missingBones, sourceRestGlb, sourceGlb,
                    targetBodies.Glbs[modelSlot], slots, modelRaceCode, cancellationToken).ConfigureAwait(false);
                var vanillaSourceBodies = useVanillaSourceBody
                    ? await PrepareVanillaSourceBodiesAsync(slots, work, modelRaceCode, estOverrides, sourceSkeletonPaths, cancellationToken).ConfigureAwait(false)
                    : null;

                var sourceSharedRigs = await PrepareSourceSharedRigsAsync(slots, work, modelRaceCode, estOverrides, sourceSkeletonPaths,
                    distinctRigs ? sourceRestGlb : sourceGlb, cancellationToken).ConfigureAwait(false);
                var spec = new
                {
                    game_path = model.GamePath,
                    model_slot = modelSlot,
                    source_glb = sourceGlb,
                    source_rest_glb = distinctRigs ? sourceRestGlb : null,
                    target_proxy_bone_map = targetProxyBoneMap,
                    source_race_code = modelRaceCode,
                    target_race_code = modelRaceCode,
                    source_body_glbs = vanillaSourceBodies?.ToDictionary(pair => pair.Key, pair => pair.Value.Glb, StringComparer.OrdinalIgnoreCase),
                    shared_payload_rigs = new { source = sourceSharedRigs, target = targetBodies.SharedRigs },
                    target_body_glbs = targetBodies.Glbs,
                    allow_clearance_preview = allowClearancePreview,
                    output_glb = solvedGlb,
                    source_body_mode = useVanillaSourceBody ? "vanilla" : "rbody",
                    support_context = BuildSupportContext(itemRequest.SupportContext, modelRaceCode, modelRaceCode),
                    source_contains_body = sourceContainsBody,
                    transplant_target_body = transplantTargetBody,
                    fit_only = fitOnly,
                    slots = slots.Select(slot => new
                    {
                        slot = slot.Slot,
                        source_mode = useVanillaSourceBody ? "vanilla" : "rbody",
                        source_race_code = modelRaceCode,
                        target_race_code = modelRaceCode,
                        target_support_surface = slot.Target.IsSmallclothesSupport ? "smallclothes" : "body",
                        source = useVanillaSourceBody || slot.Source is null ? null : new { rbody = slot.Source!.RBodyPath, body = slot.Source!.BodyId, variant = slot.Source!.VariantId, payload_race_code = ResolveBodyRaceCode(slot.Source!, modelRaceCode) },
                        target = new { rbody = slot.Target.RBodyPath, body = slot.Target.BodyId, variant = slot.Target.VariantId, payload_race_code = ResolveBodyRaceCode(slot.Target, modelRaceCode) },
                    }).ToArray(),
                };
                await File.WriteAllTextAsync(specPath, JsonSerializer.Serialize(spec, new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);

                preparedFits.Add(new PreparedOutfitFit(specPath, solvedGlb, model.FileName, $"{prefix} — {(transplantTargetBody ? "building model + restoring native body" : "building garment-only model")}", async reply =>
                {
                    var mdl = await _bridge.ImportAsync(new ModelImportRequest(model.GamePath, physicalMdl, solvedGlb), cancellationToken).ConfigureAwait(false);
                    var nativeTransplant = NativeBodyTransplantPolicy.ShouldTransplant(transplantTargetBody, reply);
                    if (nativeTransplant)
                        mdl = await RestoreNativeTargetBodyAsync(mdl, physicalMdl, work, reply, targetBodies.Mdls, cancellationToken).ConfigureAwait(false);
                    if (missingBones.Count > 0)
                        await ValidateNativeRigAsync(targetRigRequest, mdl, work, cancellationToken).ConfigureAwait(false);
                    var generated = await _store.WriteAsync(request.ModRoot, model.GamePath, itemRequest.OutputOptionName, mdl, cancellationToken).ConfigureAwait(false);
                    generatedFiles.Add(generated);

                    var appendKey = string.Join("|", itemRequest.GroupKey, itemRequest.SourceOptionKey, itemRequest.OutputOptionName);
                    if (!appendMaps.TryGetValue(appendKey, out var append))
                    {
                        append = (itemRequest.GroupKey, itemRequest.SourceOptionKey, itemRequest.OutputOptionName, new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase));
                        appendMaps[appendKey] = append;
                    }
                    if (!append.Redirects.TryAdd(generated.GamePath, generated.RelativePath))
                        throw new InvalidOperationException($"The outfit transaction attempted to generate '{generated.GamePath}' more than once.");

                    // Fit-only accessories do not inherit target-body option groups.
                    if (nativeTransplant && physicalBodySlot is not null)
                    {
                        var primarySelection = slots.Single(selection => string.Equals(selection.Slot, modelSlot, StringComparison.OrdinalIgnoreCase));
                        var preparedBodyOptions = await _bodies.PrepareTargetBodyOptionsAsync(primarySelection.Target, modelSlot, ResolveBodyRaceCode(primarySelection.Target, modelRaceCode), request.ModRoot, cancellationToken).ConfigureAwait(false);
                        foreach (var created in preparedBodyOptions.CreatedFiles) generatedSupportFiles.Add(created);
                        foreach (var group in preparedBodyOptions.Groups)
                            targetBodyGroups.Add(new V4TargetBodyGroupRequest(
                                itemRequest.GroupKey, itemRequest.OutputOptionName, group.BodyName, group.Slot, model.GamePath, group.SourceKey, group.Group));
                    }
                }));
            }

            await FitPreparedOutfitAsync(preparedFits, cancellationToken).ConfigureAwait(false);

            var conflicting = appendMaps.Values
                .GroupBy(x => $"{x.GroupKey}\u001f{x.OutputOptionName}", StringComparer.OrdinalIgnoreCase)
                .FirstOrDefault(group => group.Select(x => x.SourceOptionKey).Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1);
            if (conflicting is not null)
                throw new InvalidOperationException($"Selected outfit rows map target '{conflicting.First().OutputOptionName}' from different source options in the same Penumbra group. Choose one source option for that group.");

            SetProgress(ConversionStage.UpdatingPenumbra, 0.90f, "Writing converted outfit options");
            IReadOnlyList<V4AppendResult> results;
            try
            {
                var appendRequests = appendMaps.Values.Select(append => new V4AppendRequest(
                    Path.Combine(request.ModRoot, "meta.json"), append.GroupKey, append.SourceOptionKey, append.OutputOptionName, append.Redirects)).ToArray();
                results = await _writer.AppendClonedOptionsWithTargetBodyGroupsAsync(appendRequests, targetBodyGroups, cancellationToken).ConfigureAwait(false);
                metaCommitted = true;
            }
            catch
            {
                foreach (var generated in generatedFiles)
                    DeleteUnreferencedGeneratedFile(generated);
                foreach (var support in generatedSupportFiles)
                    DeleteUnreferencedSupportFile(support);
                generatedFiles.Clear();
                generatedSupportFiles.Clear();
                throw;
            }

            var reloadResult = await _penumbra.ReloadAsync(penumbraMod, cancellationToken).ConfigureAwait(false);
            if (!reloadResult.Success)
                throw new InvalidOperationException($"The converted outfit was written safely, but Penumbra reload failed: {reloadResult.Error}");

            SetProgress(ConversionStage.Complete, 1.0f, "Complete");
            return results;
        }
        catch (Exception ex)
        {
            if (!metaCommitted)
            {
                foreach (var generated in generatedFiles)
                    DeleteUnreferencedGeneratedFile(generated);
                foreach (var support in generatedSupportFiles)
                    DeleteUnreferencedSupportFile(support);
            }
            LastError = ex.Message;
            SetProgress(ConversionStage.Failed, 1.0f, "Failed");
            _log.Error(ex, "RavaFit outfit conversion failed.");
            throw;
        }
        finally
        {
            _conversionGate.Release();
        }
    }

    public async Task<IReadOnlyList<V4AppendResult>> RunRaceSwapOutfitConversionAsync(IReadOnlyList<RaceSwapConversionRequest> requests, CancellationToken cancellationToken = default, bool allowClearancePreview = false)
    {
        await _conversionGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        var generatedFiles = new List<GeneratedModelFile>();
        var generatedSupportFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var targetBodyGroups = new List<V4TargetBodyGroupRequest>();
        var metaCommitted = false;
        try
        {
            LastError = string.Empty;
            LastWarning = string.Empty;
            RequireBridgeAvailable();
            if (!_solver.Ready || !_solver.ConversionReady)
                throw new InvalidOperationException("Solver conversion engine is not ready.");
            if (requests.Count == 0)
                throw new InvalidOperationException("Select at least one outfit row to convert.");

            var request = requests[0];
            if (requests.Any(candidate => !string.Equals(candidate.ModDirectory, request.ModDirectory, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(candidate.ModRoot, request.ModRoot, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException("All outfit rows must belong to the same Penumbra mod.");
            if (requests.Any(candidate => !string.Equals(candidate.TargetRaceCode, request.TargetRaceCode, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidOperationException("All race-swap rows must use the same target character.");

            var targetIdentity = CharacterRaceCatalog.FromCode(request.TargetRaceCode)
                ?? throw new InvalidOperationException($"Unknown target character code c{request.TargetRaceCode}.");
            var workItems = requests.SelectMany(candidate => candidate.Models.Select(model => (Request: candidate, Model: model))).ToArray();
            if (workItems.Length == 0)
                throw new InvalidOperationException("Select at least one outfit model to convert.");

            var document = PenumbraV4Document.Load(Path.Combine(request.ModRoot, "meta.json"));
            var penumbraMod = new PenumbraModInfo(request.ModDirectory, request.ModName, request.ModRoot);
            if (LalafellContentGuard.IsLalafell(targetIdentity))
            {
                var guard = LalafellContentGuard.InspectOutfit(
                    penumbraMod,
                    requests.Select(candidate => (candidate.GroupKey, candidate.SourceOptionKey)).Distinct().ToArray(),
                    requests.SelectMany(candidate => candidate.Slots).SelectMany(selection => new BodyVariantInfo?[] { selection.Source, selection.Target }).OfType<BodyVariantInfo>());
                if (guard.Blocked)
                    throw new NotSupportedException("RavaFit will not port explicit/NSFW outfit content to Lalafell. Evidence: " + string.Join("; ", guard.Reasons));
            }
            var activeSettings = _penumbra.GetCurrentOptionSettings(penumbraMod);
            var targetEqdpDefaults = ReadRaceSwapEqdpDefaults(workItems.Select(item =>
                CharacterRaceCatalog.RewriteHumanRaceCode(item.Model.GamePath, targetIdentity.Code)));
            // Fail before fitting if the exact target material flag cannot be established.
            foreach (var item in workItems)
            {
                var targetEqdp = EquipmentRaceActivation.ParseTarget(CharacterRaceCatalog.RewriteHumanRaceCode(item.Model.GamePath, targetIdentity.Code));
                _ = EquipmentRaceActivation.BuildManipulation(document, item.Request.GroupKey, item.Request.SourceOptionKey,
                    targetEqdp, targetEqdpDefaults.GetValueOrDefault(targetEqdp.GamePath), activeSettings);
            }
            var appendMaps = new Dictionary<string, (string GroupKey, string SourceOptionKey, string OutputOptionName, Dictionary<string, string> Redirects)>(StringComparer.OrdinalIgnoreCase);
            var targetBodyArtifactCache = new Dictionary<string, TargetBodyArtifact>(StringComparer.Ordinal);
            var preparedFits = new List<PreparedOutfitFit>(workItems.Length);

            for (var index = 0; index < workItems.Length; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var item = workItems[index];
                var itemRequest = item.Request;
                var model = item.Model;
                if (itemRequest.Slots.Count == 0)
                    throw new InvalidOperationException($"{model.FileName} has no source/target body context.");
                var physicalMdl = document.ResolvePhysicalPath(model);
                if (!File.Exists(physicalMdl))
                    throw new FileNotFoundException("The selected Penumbra model redirection does not exist.", physicalMdl);

                var physicalBodySlot = TryResolveBodyModelSlot(model.GamePath);
                var modelSlot = ResolvePrimaryBodySlot(model.GamePath, itemRequest.PrimaryBodySlot);
                var (sourceContainsBody, transplantTargetBody, fitOnly) = ResolveBodyOutputPolicy(model.GamePath, itemRequest.SourceContainsBody, itemRequest.TransplantTargetBody);
                var sourceRaceCode = ResolveRaceCode(model.GamePath);
                var targetGamePath = CharacterRaceCatalog.RewriteHumanRaceCode(model.GamePath, targetIdentity.Code);
                var targetTemplateRedirect = document.GetOptionModelRedirects(itemRequest.GroupKey, itemRequest.SourceOptionKey)
                    .FirstOrDefault(candidate => string.Equals(candidate.GamePath, targetGamePath, StringComparison.OrdinalIgnoreCase));
                var targetTemplateMdl = targetTemplateRedirect is null ? physicalMdl : document.ResolvePhysicalPath(targetTemplateRedirect);
                if (!File.Exists(targetTemplateMdl)) targetTemplateMdl = physicalMdl;
                var slots = itemRequest.Slots.ToArray();
                if (!slots.Any(s => string.Equals(s.Slot, modelSlot, StringComparison.OrdinalIgnoreCase)))
                    throw new InvalidOperationException($"The selected {modelSlot} model requires a {modelSlot} source and target body selection.");
                ValidateRaceSwapBodySelections(slots, sourceRaceCode, targetIdentity);

                var fractionStart = (float)index / workItems.Length;
                var fractionEnd = (float)(index + 1) / workItems.Length;
                float Step(float local) => 0.04f + ((fractionStart + ((fractionEnd - fractionStart) * local)) * 0.20f);
                var prefix = $"{index + 1}/{workItems.Length} {model.FileName}";

                var work = CreateWorkDirectory("race-swap");
                var sourceGlb = Path.Combine(work, "source.glb");
                var sourceRestGlb = Path.Combine(work, "source-rest.glb");
                var solvedGlb = Path.Combine(work, "solved.glb");
                var specPath = Path.Combine(work, "conversion.json");

                var sourceEstOverrides = document.GetEstSkeletonOverrides(itemRequest.GroupKey, itemRequest.SourceOptionKey, model.GamePath, activeSettings)
                    .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
                    .ToArray();
                var targetEstOverrides = document.GetEstSkeletonOverrides(itemRequest.GroupKey, itemRequest.SourceOptionKey, targetGamePath, activeSettings)
                    .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source))
                    .ToArray();
                if (!string.Equals(sourceRaceCode, targetIdentity.Code, StringComparison.OrdinalIgnoreCase)
                    && sourceEstOverrides.Any(x => x.Entry > 0)
                    && !targetEstOverrides.Any(x => x.Entry > 0))
                    throw new NotSupportedException($"This outfit uses a race-specific body skeleton but has no matching {targetIdentity.DisplayName} skeleton mapping.");

                var sourceSkeletonRequest = new ModelExportRequest(model.GamePath, physicalMdl, sourceRestGlb, sourceEstOverrides);
                var sourceSkeletonPaths = await _bridge.ResolveSourceRigAsync(sourceSkeletonRequest, sourceRaceCode, false, cancellationToken).ConfigureAwait(false);
                var resolvedSourceSkeletonRequest = sourceSkeletonRequest with { SkeletonPathsOverride = sourceSkeletonPaths };
                var targetSkeletonRequest = new ModelExportRequest(targetGamePath, physicalMdl, sourceGlb, targetEstOverrides);
                var targetSkeletonPaths = await ResolveTargetSkeletonPathsAsync(targetSkeletonRequest, slots, itemRequest.SupportContext,
                    targetIdentity.Code, sourceRaceCode, work, cancellationToken).ConfigureAwait(false);
                var resolvedTargetSkeletonRequest = targetSkeletonRequest with { SkeletonPathsOverride = targetSkeletonPaths };
                var skeletonRetarget = CharacterRaceCatalog.RequiresSkeletonProportionRetarget(sourceRaceCode, targetIdentity.Code);
                var distinctRigs = skeletonRetarget || !sourceSkeletonPaths.SequenceEqual(targetSkeletonPaths, StringComparer.OrdinalIgnoreCase);

                SetProgress(ConversionStage.Preparing, Step(0.06f), $"{prefix} — checking {targetIdentity.DisplayName} skeleton");
                var missingBones = await _bridge.FindMissingBonesAsync(resolvedTargetSkeletonRequest, cancellationToken).ConfigureAwait(false);
                // Preserve the original authored mesh export under its source rig.
                // When optional anatomical controls are unavailable on a distinct
                // target rig, build a target-native proxy from exact source
                // geometry and the actual target armature. Unsupported garment
                // attachments still fail closed in the proxy's hierarchy audit.
                var requiresBoneRemap = missingBones.Count > 0;
                if (requiresBoneRemap && !_solver.RaceProxyReady)
                    throw new NotSupportedException("Update the RavaFit runtime assets to enable target-native anatomical bone remapping.");
                if (requiresBoneRemap && !distinctRigs)
                    throw new NotSupportedException($"Selected rig is missing referenced source bones: {string.Join(", ", missingBones.Take(12))}.");
                SetProgress(ConversionStage.Exporting, Step(0.08f), $"{prefix} — reading for {targetIdentity.DisplayName}");
                if (distinctRigs)
                {
                    await _bridge.ExportAsync(resolvedSourceSkeletonRequest, cancellationToken).ConfigureAwait(false);
                    if (!File.Exists(sourceRestGlb) || new FileInfo(sourceRestGlb).Length == 0)
                        throw new InvalidDataException($"Model bridge did not produce the source-rest GLB for {model.FileName}.");
                }
                if (!requiresBoneRemap)
                {
                    await _bridge.ExportAsync(resolvedTargetSkeletonRequest, cancellationToken).ConfigureAwait(false);
                    if (!File.Exists(sourceGlb) || new FileInfo(sourceGlb).Length == 0)
                        throw new InvalidDataException($"Model bridge did not produce a GLB for {model.FileName}.");
                }

                SetProgress(ConversionStage.Preparing, Step(0.22f), $"{prefix} — preparing {targetIdentity.DisplayName}");
                var targetBodies = await PrepareRaceSwapTargetBodiesAsync(slots, work, targetIdentity.Code, targetEstOverrides, targetSkeletonPaths, targetBodyArtifactCache, cancellationToken).ConfigureAwait(false);
                Dictionary<string, string>? targetProxyBoneMap = null;
                if (requiresBoneRemap)
                {
                    using var proxy = await _solver.CallAsync("prepare_race_proxy", new
                    {
                        source_rest_glb = sourceRestGlb,
                        target_rig_glb = targetBodies.Glbs[modelSlot],
                        output_glb = sourceGlb,
                        missing_bones = missingBones,
                        source_bodies = slots.Select(slot => new
                        {
                            rbody = slot.Source!.RBodyPath, body = slot.Source.BodyId, variant = slot.Source.VariantId,
                            slot = slot.Slot, race_code = ResolveRaceSwapBodyRaceCode(slot.Source, sourceRaceCode),
                            support_surface = slot.Source.IsSmallclothesSupport ? "smallclothes" : "body",
                        }).ToArray(),
                    }, cancellationToken).ConfigureAwait(false);
                    targetProxyBoneMap = proxy.RootElement.GetProperty("bone_map").Deserialize<Dictionary<string, string>>()
                        ?? throw new InvalidDataException("Target rig proxy did not return its verified bone map.");
                    if (!File.Exists(sourceGlb) || new FileInfo(sourceGlb).Length == 0)
                        throw new InvalidDataException("Target rig proxy did not produce a GLB.");
                    _log.Information("RavaFit target-native proxy for {Model}: {Count} unavailable anatomical controls remapped.", model.FileName, targetProxyBoneMap.Count);
                }

                var sourceSharedRigs = await PrepareSourceSharedRigsAsync(slots, work, sourceRaceCode, sourceEstOverrides, sourceSkeletonPaths,
                    distinctRigs ? sourceRestGlb : sourceGlb, cancellationToken).ConfigureAwait(false);
                var spec = new
                {
                    game_path = targetGamePath,
                    model_slot = modelSlot,
                    source_glb = sourceGlb,
                    source_rest_glb = distinctRigs ? sourceRestGlb : null,
                    target_proxy_bone_map = targetProxyBoneMap,
                    race_skeleton_retarget = skeletonRetarget,
                    source_race_code = sourceRaceCode,
                    target_race_code = targetIdentity.Code,
                    support_context = BuildSupportContext(itemRequest.SupportContext, sourceRaceCode, targetIdentity.Code),
                    shared_payload_rigs = new { source = sourceSharedRigs, target = targetBodies.SharedRigs },
                    target_body_glbs = targetBodies.Glbs,
                    allow_clearance_preview = allowClearancePreview,
                    output_glb = solvedGlb,
                    source_contains_body = sourceContainsBody,
                    transplant_target_body = transplantTargetBody,
                    fit_only = fitOnly,
                    slots = slots.Select(slot => new
                    {
                        slot = slot.Slot,
                        source_race_code = sourceRaceCode,
                        target_race_code = targetIdentity.Code,
                        source_support_surface = slot.Source!.IsSmallclothesSupport ? "smallclothes" : "body",
                        target_support_surface = slot.Target.IsSmallclothesSupport ? "smallclothes" : "body",
                        source = new { rbody = slot.Source!.RBodyPath, body = slot.Source!.BodyId, variant = slot.Source!.VariantId, payload_race_code = ResolveRaceSwapBodyRaceCode(slot.Source!, sourceRaceCode) },
                        target = new { rbody = slot.Target.RBodyPath, body = slot.Target.BodyId, variant = slot.Target.VariantId, payload_race_code = ResolveRaceSwapBodyRaceCode(slot.Target, targetIdentity.Code) },
                    }).ToArray(),
                };
                await File.WriteAllTextAsync(specPath, JsonSerializer.Serialize(spec, new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);

                preparedFits.Add(new PreparedOutfitFit(specPath, solvedGlb, model.FileName, $"{prefix} — rebuilding for {targetIdentity.DisplayName}", async reply =>
                {
                    var mdl = await _bridge.ImportAsync(new ModelImportRequest(targetGamePath, targetTemplateMdl, solvedGlb), cancellationToken).ConfigureAwait(false);
                    var nativeTransplant = NativeBodyTransplantPolicy.ShouldTransplant(transplantTargetBody, reply);
                    if (nativeTransplant)
                        mdl = await RestoreNativeTargetBodyAsync(mdl, targetTemplateMdl, work, reply, targetBodies.Mdls, cancellationToken).ConfigureAwait(false);
                    if (requiresBoneRemap)
                    {
                        // Verify the rebuilt native MDL itself against the exact
                        // selected rig, including any transplanted body parts.
                        var nativePath = Path.Combine(work, "target-native-validated.mdl");
                        await File.WriteAllBytesAsync(nativePath, mdl, cancellationToken).ConfigureAwait(false);
                        var remaining = await _bridge.FindMissingBonesAsync(resolvedTargetSkeletonRequest with { PhysicalMdlPath = nativePath }, cancellationToken).ConfigureAwait(false);
                        if (remaining.Count != 0)
                            throw new InvalidDataException($"Rebuilt target MDL contains unsupported bones: {string.Join(", ", remaining.Take(12))}.");
                    }
                    var generated = await _store.WriteAsync(request.ModRoot, targetGamePath, itemRequest.OutputOptionName, mdl, cancellationToken).ConfigureAwait(false);
                    generatedFiles.Add(generated);

                    var appendKey = string.Join("|", itemRequest.GroupKey, itemRequest.SourceOptionKey, itemRequest.OutputOptionName);
                    if (!appendMaps.TryGetValue(appendKey, out var append))
                    {
                        append = (itemRequest.GroupKey, itemRequest.SourceOptionKey, itemRequest.OutputOptionName, new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase));
                        appendMaps[appendKey] = append;
                    }
                    if (!append.Redirects.TryAdd(generated.GamePath, generated.RelativePath))
                        throw new InvalidOperationException($"The race-swap transaction attempted to generate '{generated.GamePath}' more than once.");

                    // Accessory body slots provide fitting support only.
                    if (nativeTransplant && physicalBodySlot is not null)
                    {
                        var primarySelection = slots.Single(selection => string.Equals(selection.Slot, modelSlot, StringComparison.OrdinalIgnoreCase));
                        var effectiveBodyRace = ResolveRaceSwapBodyRaceCode(primarySelection.Target, targetIdentity.Code);
                        var preparedBodyOptions = await _bodies.PrepareTargetBodyOptionsAsync(primarySelection.Target, modelSlot, effectiveBodyRace, request.ModRoot, cancellationToken).ConfigureAwait(false);
                        foreach (var created in preparedBodyOptions.CreatedFiles) generatedSupportFiles.Add(created);
                        foreach (var group in preparedBodyOptions.Groups)
                            targetBodyGroups.Add(new V4TargetBodyGroupRequest(
                                itemRequest.GroupKey, itemRequest.OutputOptionName, group.BodyName, group.Slot, targetGamePath, group.SourceKey, group.Group));
                    }
                }));
            }

            await FitPreparedOutfitAsync(preparedFits, cancellationToken).ConfigureAwait(false);

            var conflicting = appendMaps.Values
                .GroupBy(x => $"{x.GroupKey}\u001f{x.OutputOptionName}", StringComparer.OrdinalIgnoreCase)
                .FirstOrDefault(group => group.Select(x => x.SourceOptionKey).Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1);
            if (conflicting is not null)
                throw new InvalidOperationException($"Selected outfit rows map target '{conflicting.First().OutputOptionName}' from different source options in the same Penumbra group. Choose one source option for that group.");

            SetProgress(ConversionStage.UpdatingPenumbra, 0.90f, $"Writing {targetIdentity.DisplayName} option");
            IReadOnlyList<V4AppendResult> results;
            try
            {
                var appendRequests = appendMaps.Values.Select(append => new V4AppendRequest(
                    Path.Combine(request.ModRoot, "meta.json"), append.GroupKey, append.SourceOptionKey, append.OutputOptionName, append.Redirects)).ToArray();
                results = await _writer.AppendRaceSwapOptionsAsync(appendRequests, targetIdentity.Code, targetBodyGroups,
                    cancellationToken, targetEqdpDefaults, activeSettings).ConfigureAwait(false);
                metaCommitted = true;
                var optionWarnings = results.Select(result => result.Warning).OfType<string>().Distinct(StringComparer.Ordinal).ToArray();
                foreach (var warning in optionWarnings)
                    _log.Warning("RavaFit mod option warning: {Warning}", warning);
                if (optionWarnings.Any(w => w.StartsWith("Select ", StringComparison.Ordinal)))
                    AddUserWarning("Some ports require a shared material or setting. Check the option description in Penumbra.");
                if (optionWarnings.Any(w => !w.StartsWith("Select ", StringComparison.Ordinal)))
                    AddUserWarning("Some optional body settings were kept unchanged. See the Dalamud log for details.");
            }
            catch
            {
                foreach (var generated in generatedFiles) DeleteUnreferencedGeneratedFile(generated);
                foreach (var support in generatedSupportFiles) DeleteUnreferencedSupportFile(support);
                generatedFiles.Clear();
                generatedSupportFiles.Clear();
                throw;
            }

            var reloadResult = await _penumbra.ReloadAsync(penumbraMod, cancellationToken).ConfigureAwait(false);
            if (!reloadResult.Success)
                throw new InvalidOperationException($"The converted outfit was written safely, but Penumbra reload failed: {reloadResult.Error}");

            SetProgress(ConversionStage.Complete, 1.0f, "Complete");
            return results;
        }
        catch (Exception ex)
        {
            if (!metaCommitted)
            {
                foreach (var generated in generatedFiles) DeleteUnreferencedGeneratedFile(generated);
                foreach (var support in generatedSupportFiles) DeleteUnreferencedSupportFile(support);
            }
            LastError = ex.Message;
            SetProgress(ConversionStage.Failed, 1.0f, "Failed");
            _log.Error(ex, "RavaFit gender/race swap conversion failed.");
            throw;
        }
        finally
        {
            _conversionGate.Release();
        }
    }

    private IReadOnlyDictionary<string, ushort?> ReadRaceSwapEqdpDefaults(IEnumerable<string> gamePaths)
    {
        var tables = new Dictionary<string, byte[]?>(StringComparer.OrdinalIgnoreCase);
        var defaults = new Dictionary<string, ushort?>(StringComparer.OrdinalIgnoreCase);
        foreach (var gamePath in gamePaths.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            var target = EquipmentRaceActivation.ParseTarget(gamePath);
            if (!target.NeedsActivation) continue;
            if (!tables.TryGetValue(target.EqdpGamePath, out var table))
            {
                // IDataManager accesses unmodified SqPack data, not a guessed or retargeted entry.
                table = _dataManager.FileExists(target.EqdpGamePath) ? _dataManager.GetFile(target.EqdpGamePath)?.Data : null;
                tables[target.EqdpGamePath] = table;
            }
            defaults[target.GamePath] = table is null ? null : EquipmentRaceActivation.ReadGameEntry(table, target.SetId);
        }
        return defaults;
    }

    private async Task<IReadOnlyList<string>> ResolveTargetSkeletonPathsAsync(ModelExportRequest request,
        IReadOnlyList<SlotConversionSelection> slots, IReadOnlyList<FitSupportSelection>? support, string race,
        string sourceRace, string work, CancellationToken cancellationToken)
    {
        var bodies = slots.Select(selection => selection.Target)
            .Concat((support ?? []).Where(s => s.Target is not null && _bodies.IsEnabled(s.Target)
                && !slots.Any(selection => string.Equals(selection.Slot, s.Slot, StringComparison.OrdinalIgnoreCase))
                && CompatibleTemporarySupport(s.Target, s.Slot, race, sourceRace)).Select(s => s.Target!))
            .DistinctBy(body => (body.RBodyPath, body.BodyId, body.Slot, body.VariantId)).ToArray();
        var required = new HashSet<string>(StringComparer.Ordinal);
        foreach (var body in bodies)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var payloadRace = CharacterRaceCatalog.ResolveBodyPayloadRace(body, race)
                ?? throw new InvalidOperationException($"{body.BodyName} / {body.VariantName} has no body payload for c{race}.");
            var bones = body.RigBonesForCharacter(race);
            if (bones is null)
            {
                // Legacy/custom catalogues can omit the payload index's bone
                // metadata. Read the exact native MDL rather than guessing.
                var path = Path.Combine(work, $"rig-evidence-{Guid.NewGuid():N}.mdl");
                try
                {
                    using var reply = await _solver.CallAsync("extract_payload", new
                    {
                        rbody = body.RBodyPath, body = body.BodyId, slot = body.Slot,
                        variant = body.VariantId, race_code = payloadRace, destination = path,
                    }, cancellationToken).ConfigureAwait(false);
                    bones = await _bridge.GetReferencedBoneNamesAsync(path, cancellationToken).ConfigureAwait(false);
                }
                finally { if (File.Exists(path)) File.Delete(path); }
            }
            required.UnionWith(bones);
        }
        return await _bridge.ResolveTargetRigAsync(request, race, required, bodies, cancellationToken).ConfigureAwait(false);
    }

    private void ValidateProxyRequirement(IReadOnlyList<string> missing, bool distinctRigs, bool vanillaSource)
    {
        if (missing.Count == 0) return;
        if (!distinctRigs || vanillaSource || !_solver.RaceProxyReady)
            throw new NotSupportedException($"The target body's exact rig is missing source controls ({string.Join(", ", missing.Take(12))}). "
                + (vanillaSource ? "Vanilla-source remapping has not been qualified for this rig."
                    : !_solver.RaceProxyReady ? "Update the runtime assets for target-native anatomical remapping."
                    : "The source rig cannot be verified."));
    }

    private async Task<Dictionary<string, string>?> PrepareRigProxyAsync(IReadOnlyList<string> missing,
        string sourceRestGlb, string sourceGlb, string targetRigGlb, IReadOnlyList<SlotConversionSelection> slots,
        string sourceRace, CancellationToken cancellationToken)
    {
        if (missing.Count == 0) return null;
        using var reply = await _solver.CallAsync("prepare_race_proxy", new
        {
            source_rest_glb = sourceRestGlb,
            target_rig_glb = targetRigGlb,
            output_glb = sourceGlb,
            missing_bones = missing,
            source_bodies = slots.Select(selection => new
            {
                rbody = selection.Source!.RBodyPath, body = selection.Source.BodyId, variant = selection.Source.VariantId,
                slot = selection.Slot, race_code = ResolveBodyRaceCode(selection.Source, sourceRace),
                support_surface = selection.Source.IsSmallclothesSupport ? "smallclothes" : "body",
            }).ToArray(),
        }, cancellationToken).ConfigureAwait(false);
        var map = reply.RootElement.GetProperty("bone_map").Deserialize<Dictionary<string, string>>()
            ?? throw new InvalidDataException("Target rig proxy did not return its verified bone map.");
        if (!File.Exists(sourceGlb) || new FileInfo(sourceGlb).Length == 0)
            throw new InvalidDataException("Target rig proxy did not produce a GLB.");
        _log.Information("RavaFit target-native proxy remapped {Count} unavailable anatomical controls.", map.Count);
        return map;
    }

    private async Task ValidateNativeRigAsync(ModelExportRequest targetRig, byte[] mdl, string work, CancellationToken cancellationToken)
    {
        var nativePath = Path.Combine(work, "target-native-validated.mdl");
        await File.WriteAllBytesAsync(nativePath, mdl, cancellationToken).ConfigureAwait(false);
        var remaining = await _bridge.FindMissingBonesAsync(targetRig with { PhysicalMdlPath = nativePath }, cancellationToken).ConfigureAwait(false);
        if (remaining.Count != 0)
            throw new InvalidDataException($"Rebuilt target MDL contains unsupported bones: {string.Join(", ", remaining.Take(12))}.");
    }

    private async Task<SharedPayloadRig?> AlignNativeSharedBodyAsync(string mdl, string glb, string payloadPath, string actorPath,
        string payloadRace, string actorRace, IReadOnlyList<EstSkeletonOverride> est, IReadOnlyList<string> actorPaths, CancellationToken token)
    {
        if (payloadRace == actorRace) return null;
        var canonical = Path.ChangeExtension(glb, ".canonical.glb");
        var actorBind = Path.ChangeExtension(glb, ".actor-bind.glb");
        var aligned = Path.ChangeExtension(mdl, ".aligned.mdl");
        File.Move(glb, actorBind, true);
        await ExportCanonicalSharedRigAsync(mdl, payloadPath, canonical, payloadRace, actorRace, actorPaths, token).ConfigureAwait(false);
        using var preparation = await _solver.CallAsync("prepare_shared_payload", new
        {
            raw_mdl = mdl, canonical_glb = canonical, actor_glb = actorBind, output_mdl = aligned,
            payload_race = payloadRace, actor_race = actorRace,
        }, token).ConfigureAwait(false);
        if (!preparation.RootElement.GetProperty("ok").GetBoolean()) throw new InvalidDataException("Shared native body alignment failed.");
        File.Move(aligned, mdl, true);
        if (preparation.RootElement.GetProperty("reexport_required").GetBoolean())
            await _bridge.ExportAsync(new ModelExportRequest(actorPath, mdl, glb, est, actorPaths), token).ConfigureAwait(false);
        else File.Copy(actorBind, glb, true);
        using var verification = await _solver.CallAsync("verify_shared_payload",
            new { native_mdl = mdl, aligned_glb = glb, expected_actor_glb = actorBind }, token).ConfigureAwait(false);
        if (!verification.RootElement.GetProperty("ok").GetBoolean()) throw new InvalidDataException("Aligned native body and bridge export disagree.");
        return new SharedPayloadRig(canonical, actorBind);
    }

    private async Task ExportCanonicalSharedRigAsync(string mdl, string modelPath, string canonicalGlb, string payloadRace,
        string actorRace, IReadOnlyList<string> actorPaths, CancellationToken token)
    {
        var payloadPath = CharacterRaceCatalog.RewriteHumanRaceCode(modelPath, payloadRace);
        var canonical = new ModelExportRequest(payloadPath, mdl, canonicalGlb, Array.Empty<EstSkeletonOverride>());
        var paths = _bridge.ResolveSharedPayloadSkeletonPaths(canonical, actorRace, payloadRace, actorPaths);
        await _bridge.ExportAsync(canonical with { SkeletonPathsOverride = paths }, token).ConfigureAwait(false);
    }

    private static string? SharedFallbackRace(string actorRace)
        => actorRace == "1201" ? "1101" : CharacterRaceCatalog.FromCode(actorRace)?.MidlanderFallbackCode;

    private async Task<SharedPayloadRig> PrepareSharedRigEvidenceAsync(BodyVariantInfo body, string actorRace, string payloadRace,
        string work, string prefix, IReadOnlyList<string> actorPaths, string actorGlb, CancellationToken token)
    {
        var seedRace = ResolveBodyRaceCode(body, actorRace)
            ?? throw new InvalidOperationException("Body has no compatible native payload.");
        var mdl = Path.Combine(work, $"{prefix}-{payloadRace}.mdl");
        using var extracted = await _solver.CallAsync("extract_payload", new
        {
            rbody = body.RBodyPath, body = body.BodyId, slot = body.Slot, variant = body.VariantId,
            race_code = seedRace, destination = mdl
        }, token).ConfigureAwait(false);
        var modelPath = extracted.RootElement.GetProperty("target_path").GetString()
            ?? throw new InvalidDataException("Body payload lacks a native model path.");
        var canonical = Path.Combine(work, $"{prefix}-{payloadRace}.glb");
        await ExportCanonicalSharedRigAsync(mdl, modelPath, canonical, payloadRace, actorRace, actorPaths, token).ConfigureAwait(false);
        return new SharedPayloadRig(canonical, actorGlb);
    }

    private async Task<Dictionary<string, SharedPayloadRig>> PrepareSourceSharedRigsAsync(IReadOnlyList<SlotConversionSelection> slots,
        string work, string actorRace, IReadOnlyList<EstSkeletonOverride> est, IReadOnlyList<string> actorPaths, string actorGlb, CancellationToken token)
    {
        var rigs = new Dictionary<string, SharedPayloadRig>(StringComparer.OrdinalIgnoreCase);
        var sources = slots.Select(slot => slot.Source).OfType<BodyVariantInfo>().ToArray();
        foreach (var body in sources)
        {
            var payload = ResolveBodyRaceCode(body, actorRace);
            if (payload is null || payload == actorRace || rigs.ContainsKey(payload)) continue;
            rigs[payload] = await PrepareSharedRigEvidenceAsync(body, actorRace, payload, work, "source-payload", actorPaths, actorGlb, token).ConfigureAwait(false);
        }
        var fallback = SharedFallbackRace(actorRace);
        if (sources.Length > 0 && slots.Count < 4 && fallback is not null && fallback != actorRace && !rigs.ContainsKey(fallback))
        {
            try { rigs[fallback] = await PrepareSharedRigEvidenceAsync(sources[0], actorRace, fallback, work, "source-support", actorPaths, actorGlb, token).ConfigureAwait(false); }
            catch (Exception e) when (e is not OperationCanceledException)
            { _log.Debug("No verified source shared-body support for c{Race}: {Reason}", fallback, e.Message); }
        }
        return rigs;
    }

    private async Task AddOptionalTargetSharedRigAsync(Dictionary<string, SharedPayloadRig> rigs, IReadOnlyList<SlotConversionSelection> slots,
        string work, string actorRace, IReadOnlyList<EstSkeletonOverride> est, IReadOnlyList<string> actorPaths, Dictionary<string, string> actorGlbs, CancellationToken token)
    {
        var fallback = SharedFallbackRace(actorRace);
        if (slots.Count == 0 || slots.Count >= 4 || fallback is null || fallback == actorRace || rigs.ContainsKey(fallback)) return;
        try { rigs[fallback] = await PrepareSharedRigEvidenceAsync(slots[0].Target, actorRace, fallback, work, "target-support", actorPaths, actorGlbs[slots[0].Slot], token).ConfigureAwait(false); }
        catch (Exception e) when (e is not OperationCanceledException)
        { _log.Debug("No verified target shared-body support for c{Race}: {Reason}", fallback, e.Message); }
    }

    private async Task<TargetBodyArtifacts> PrepareRaceSwapTargetBodiesAsync(IReadOnlyList<SlotConversionSelection> slots, string work, string targetRaceCode, IReadOnlyList<EstSkeletonOverride> targetEstOverrides, IReadOnlyList<string> targetSkeletonPaths, Dictionary<string, TargetBodyArtifact>? reuseCache, CancellationToken cancellationToken)
    {
        var duplicate = slots.GroupBy(x => x.Slot, StringComparer.OrdinalIgnoreCase).FirstOrDefault(group => group.Count() > 1);
        if (duplicate is not null)
            throw new InvalidOperationException($"Body context contains the {duplicate.Key} slot more than once.");

        var targetBodyGlbs = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var targetBodyMdls = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var sharedRigs = new Dictionary<string, SharedPayloadRig>(StringComparer.OrdinalIgnoreCase);
        foreach (var selection in slots)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var safeSlot = selection.Slot.ToLowerInvariant();
            var effectiveRaceCode = ResolveRaceSwapBodyRaceCode(selection.Target, targetRaceCode)
                ?? throw new InvalidOperationException($"{selection.Target.BodyName} / {selection.Target.VariantName} has no payload compatible with c{targetRaceCode}.");
            var cacheKey = BuildTargetBodyArtifactCacheKey(selection, $"swap:{targetRaceCode}:{effectiveRaceCode}", targetEstOverrides, targetSkeletonPaths);
            if (reuseCache is not null && reuseCache.TryGetValue(cacheKey, out var cached)
                && File.Exists(cached.Mdl) && new FileInfo(cached.Mdl).Length > 0
                && File.Exists(cached.Glb) && new FileInfo(cached.Glb).Length > 0)
            {
                targetBodyGlbs.Add(selection.Slot, cached.Glb);
                targetBodyMdls.Add(selection.Slot, cached.Mdl);
                if (cached.Alignment is not null) sharedRigs[cached.PayloadRace] = cached.Alignment;
                continue;
            }

            var targetBodyMdl = Path.Combine(work, $"target-body-{safeSlot}.mdl");
            var targetBodyGlb = Path.Combine(work, $"target-body-{safeSlot}.glb");
            using var targetReply = await _solver.CallAsync("extract_payload", new
            {
                rbody = selection.Target.RBodyPath,
                body = selection.Target.BodyId,
                slot = selection.Target.Slot,
                variant = selection.Target.VariantId,
                race_code = effectiveRaceCode,
                destination = targetBodyMdl,
            }, cancellationToken).ConfigureAwait(false);
            var targetRoot = targetReply.RootElement;
            if (!targetRoot.TryGetProperty("target_path", out var targetPathNode) || targetPathNode.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(targetPathNode.GetString()))
                throw new InvalidDataException($"RBODY {selection.Slot} target payload did not provide its original XIV model path.");

            var targetGamePath = CharacterRaceCatalog.RewriteHumanRaceCode(targetPathNode.GetString()!, targetRaceCode);
            await _bridge.ExportAsync(new ModelExportRequest(targetGamePath, targetBodyMdl, targetBodyGlb, targetEstOverrides, targetSkeletonPaths), cancellationToken).ConfigureAwait(false);
            if (!File.Exists(targetBodyGlb) || new FileInfo(targetBodyGlb).Length == 0)
                throw new InvalidDataException($"Model bridge did not produce the {selection.Slot} target-body GLB.");
            var alignment = await AlignNativeSharedBodyAsync(targetBodyMdl, targetBodyGlb, targetPathNode.GetString()!, targetGamePath,
                effectiveRaceCode, targetRaceCode, targetEstOverrides, targetSkeletonPaths, cancellationToken).ConfigureAwait(false);
            if (alignment is not null) sharedRigs[effectiveRaceCode] = alignment;
            targetBodyGlbs.Add(selection.Slot, targetBodyGlb);
            targetBodyMdls.Add(selection.Slot, targetBodyMdl);
            if (reuseCache is not null) reuseCache[cacheKey] = new TargetBodyArtifact(targetBodyGlb, targetBodyMdl, effectiveRaceCode, alignment);
        }
        await AddOptionalTargetSharedRigAsync(sharedRigs, slots, work, targetRaceCode, targetEstOverrides, targetSkeletonPaths, targetBodyGlbs, cancellationToken).ConfigureAwait(false);
        return new TargetBodyArtifacts(targetBodyGlbs, targetBodyMdls, sharedRigs);
    }

    private static string? ResolveRaceSwapBodyRaceCode(BodyVariantInfo variant, string targetRaceCode)
        => CharacterRaceCatalog.ResolveBodyPayloadRace(variant, targetRaceCode);

    private async Task<Dictionary<string, VanillaSourceBodyArtifact>> PrepareVanillaSourceBodiesAsync(IReadOnlyList<SlotConversionSelection> slots, string work, string modelRaceCode, IReadOnlyList<EstSkeletonOverride> estOverrides, IReadOnlyList<string> skeletonPaths, CancellationToken cancellationToken)
    {
        var duplicate = slots.GroupBy(x => x.Slot, StringComparer.OrdinalIgnoreCase).FirstOrDefault(group => group.Count() > 1);
        if (duplicate is not null)
            throw new InvalidOperationException($"Vanilla body context contains the {duplicate.Key} slot more than once.");

        var output = new Dictionary<string, VanillaSourceBodyArtifact>(StringComparer.OrdinalIgnoreCase);
        foreach (var slot in new[] { BodySlots.Chest, BodySlots.Hands, BodySlots.Legs, BodySlots.Feet })
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (gamePath, sourceRaceCode) = ResolveVanillaBodyGamePath(modelRaceCode, slot);
            var resource = _dataManager.GetFile(gamePath)
                ?? throw new FileNotFoundException($"XIV game data did not return the vanilla {slot} body model '{gamePath}'.");

            var safeSlot = slot.ToLowerInvariant();
            var sourceBodyMdl = Path.Combine(work, $"vanilla-source-body-{safeSlot}.mdl");
            var sourceBodyGlb = Path.Combine(work, $"vanilla-source-body-{safeSlot}.glb");
            await File.WriteAllBytesAsync(sourceBodyMdl, resource.Data, cancellationToken).ConfigureAwait(false);

            // Use complete XIV body support for fitting; outfit fragments only control replacement.
            var actorPath = CharacterRaceCatalog.RewriteHumanRaceCode(gamePath, modelRaceCode);
            await _bridge.ExportAsync(new ModelExportRequest(actorPath, sourceBodyMdl, sourceBodyGlb, estOverrides, skeletonPaths), cancellationToken).ConfigureAwait(false);
            await AlignNativeSharedBodyAsync(sourceBodyMdl, sourceBodyGlb, gamePath, actorPath, sourceRaceCode, modelRaceCode,
                estOverrides, skeletonPaths, cancellationToken).ConfigureAwait(false);
            if (!File.Exists(sourceBodyGlb) || new FileInfo(sourceBodyGlb).Length == 0)
                throw new InvalidDataException($"Model bridge did not produce the vanilla {slot} source-body GLB.");

            output.Add(slot, new VanillaSourceBodyArtifact(sourceBodyGlb, sourceBodyMdl, gamePath, sourceRaceCode));
        }
        return output;
    }

    private (string GamePath, string RaceCode) ResolveVanillaBodyGamePath(string modelRaceCode, string slot)
    {
        var suffix = slot switch
        {
            BodySlots.Chest => "top",
            BodySlots.Legs => "dwn",
            BodySlots.Hands => "glv",
            BodySlots.Feet => "sho",
            _ => throw new InvalidOperationException($"Unsupported body slot '{slot}'."),
        };

        var candidates = new List<string>();
        void AddCandidate(string? raceCode)
        {
            if (string.IsNullOrWhiteSpace(raceCode)) return;
            if (string.Equals(raceCode, "1201", StringComparison.OrdinalIgnoreCase) && string.Equals(slot, BodySlots.Feet, StringComparison.OrdinalIgnoreCase))
                raceCode = "1101"; // Female Lalafell feet use the shared male Lalafell body payload.
            if (!candidates.Contains(raceCode, StringComparer.OrdinalIgnoreCase)) candidates.Add(raceCode);
        }

        AddCandidate(modelRaceCode);
        AddCandidate(CharacterRaceCatalog.FromCode(modelRaceCode)?.MidlanderFallbackCode);
        foreach (var raceCode in candidates)
        {
            var path = $"chara/equipment/e0000/model/c{raceCode}e0000_{suffix}.mdl";
            if (_dataManager.FileExists(path)) return (path, raceCode);
        }

        throw new FileNotFoundException($"XIV game data contains no canonical vanilla {slot} body model for c{modelRaceCode}. Tried: {string.Join(", ", candidates.Select(raceCode => $"c{raceCode}e0000_{suffix}.mdl"))}.");
    }

    private async Task<TargetBodyArtifacts> PrepareTargetBodiesAsync(IReadOnlyList<SlotConversionSelection> slots, string work, string modelRaceCode, IReadOnlyList<EstSkeletonOverride> estOverrides, IReadOnlyList<string> skeletonPaths, Dictionary<string, TargetBodyArtifact>? reuseCache, CancellationToken cancellationToken)
    {
        var duplicate = slots.GroupBy(x => x.Slot, StringComparer.OrdinalIgnoreCase).FirstOrDefault(group => group.Count() > 1);
        if (duplicate is not null)
            throw new InvalidOperationException($"Body context contains the {duplicate.Key} slot more than once.");

        var targetBodyGlbs = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var targetBodyMdls = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var sharedRigs = new Dictionary<string, SharedPayloadRig>(StringComparer.OrdinalIgnoreCase);
        foreach (var selection in slots)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var safeSlot = selection.Slot.ToLowerInvariant();
            var targetRaceCode = ResolveBodyRaceCode(selection.Target, modelRaceCode) ?? throw new InvalidOperationException("Target body has no compatible payload.");
            var cacheKey = BuildTargetBodyArtifactCacheKey(selection, $"standard:{modelRaceCode}:{targetRaceCode}", estOverrides, skeletonPaths);
            if (reuseCache is not null && reuseCache.TryGetValue(cacheKey, out var cached)
                && File.Exists(cached.Mdl) && new FileInfo(cached.Mdl).Length > 0
                && File.Exists(cached.Glb) && new FileInfo(cached.Glb).Length > 0)
            {
                targetBodyGlbs.Add(selection.Slot, cached.Glb);
                targetBodyMdls.Add(selection.Slot, cached.Mdl);
                if (cached.Alignment is not null) sharedRigs[cached.PayloadRace] = cached.Alignment;
                _log.Debug("RavaFit reused prepared {Slot} target body {Body}/{Variant} for this outfit transaction.", selection.Slot, selection.Target.BodyName, selection.Target.VariantName);
                continue;
            }

            var targetBodyMdl = Path.Combine(work, $"target-body-{safeSlot}.mdl");
            var targetBodyGlb = Path.Combine(work, $"target-body-{safeSlot}.glb");
            using var targetReply = await _solver.CallAsync("extract_payload", new
            {
                rbody = selection.Target.RBodyPath,
                body = selection.Target.BodyId,
                slot = selection.Target.Slot,
                variant = selection.Target.VariantId,
                race_code = targetRaceCode,
                destination = targetBodyMdl,
            }, cancellationToken).ConfigureAwait(false);
            var targetRoot = targetReply.RootElement;
            if (!targetRoot.TryGetProperty("target_path", out var targetPathNode) || targetPathNode.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(targetPathNode.GetString()))
                throw new InvalidDataException($"RBODY {selection.Slot} target payload did not provide its original XIV model path.");

            var targetGamePath = CharacterRaceCatalog.RewriteHumanRaceCode(targetPathNode.GetString()!, modelRaceCode);
            // Export every target region against the outfit armature so incompatible skeletons fail cleanly.
            await _bridge.ExportAsync(new ModelExportRequest(targetGamePath, targetBodyMdl, targetBodyGlb, estOverrides, skeletonPaths), cancellationToken).ConfigureAwait(false);
            if (!File.Exists(targetBodyGlb) || new FileInfo(targetBodyGlb).Length == 0)
                throw new InvalidDataException($"Model bridge did not produce the {selection.Slot} target-body GLB.");
            var alignment = await AlignNativeSharedBodyAsync(targetBodyMdl, targetBodyGlb, targetPathNode.GetString()!, targetGamePath,
                targetRaceCode, modelRaceCode, estOverrides, skeletonPaths, cancellationToken).ConfigureAwait(false);
            if (alignment is not null) sharedRigs[targetRaceCode] = alignment;
            targetBodyGlbs.Add(selection.Slot, targetBodyGlb);
            targetBodyMdls.Add(selection.Slot, targetBodyMdl);
            if (reuseCache is not null) reuseCache[cacheKey] = new TargetBodyArtifact(targetBodyGlb, targetBodyMdl, targetRaceCode, alignment);
        }

        await AddOptionalTargetSharedRigAsync(sharedRigs, slots, work, modelRaceCode, estOverrides, skeletonPaths, targetBodyGlbs, cancellationToken).ConfigureAwait(false);
        return new TargetBodyArtifacts(targetBodyGlbs, targetBodyMdls, sharedRigs);
    }

    private static string BuildTargetBodyArtifactCacheKey(SlotConversionSelection selection, string? targetRaceCode, IReadOnlyList<EstSkeletonOverride> estOverrides, IReadOnlyList<string> skeletonPaths)
    {
        var rbodyPath = Path.GetFullPath(selection.Target.RBodyPath);
        var rbodyInfo = new FileInfo(rbodyPath);
        return JsonSerializer.Serialize(new
        {
            rbodyPath,
            rbodyInfo.Length,
            RBodyWriteTicks = rbodyInfo.LastWriteTimeUtc.Ticks,
            selection.Slot,
            selection.Target.BodyId,
            selection.Target.VariantId,
            TargetRaceCode = targetRaceCode ?? string.Empty,
            EstOverrides = estOverrides.Select(value => new { value.Slot, value.Entry, value.Gender, value.Race, value.SetId, value.Source }).ToArray(),
            SkeletonPaths = skeletonPaths.Select(value => Path.GetFullPath(value)).ToArray(),
        });
    }

    private async Task<byte[]> RestoreNativeTargetBodyAsync(byte[] importedMdl, string sourceMdl, string work, JsonElement conversionReply, IReadOnlyDictionary<string, string> targetBodyMdls, CancellationToken cancellationToken)
    {
        if (!NativeBodyTransplantPolicy.ShouldTransplant(true, conversionReply))
        {
            _log.Information("RavaFit conversion used body support for fitting only; no native target-body graft was required.");
            return importedMdl;
        }

        if (!conversionReply.TryGetProperty("report", out var reportNode) || reportNode.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(reportNode.GetString()))
            throw new InvalidDataException("Solver conversion did not provide the body-transplant report required for native RBODY restoration.");

        var importedPath = Path.Combine(work, "imported-before-native-body-graft.mdl");
        var graftedPath = Path.Combine(work, "native-body-grafted.mdl");
        await File.WriteAllBytesAsync(importedPath, importedMdl, cancellationToken).ConfigureAwait(false);
        using var graftReply = await _solver.CallAsync("graft_native_body", new
        {
            imported_mdl = importedPath,
            output_mdl = graftedPath,
            conversion_report = reportNode.GetString(),
            target_body_mdls = targetBodyMdls,
            source_model_mdl = sourceMdl,
        }, cancellationToken).ConfigureAwait(false);
        if (!graftReply.RootElement.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
            throw new InvalidOperationException("Native RBODY restoration did not complete successfully.");
        if (!File.Exists(graftedPath) || new FileInfo(graftedPath).Length == 0)
            throw new FileNotFoundException("Native RBODY restoration did not produce the final MDL.", graftedPath);

        var bodyCount = graftReply.RootElement.TryGetProperty("body_meshes", out var bodyMeshes) && bodyMeshes.ValueKind == JsonValueKind.Array ? bodyMeshes.GetArrayLength() : 0;
        _log.Information("RavaFit restored {BodyMeshCount} native RBODY mesh group(s) after Penumbra model import.", bodyCount);
        return await File.ReadAllBytesAsync(graftedPath, cancellationToken).ConfigureAwait(false);
    }

    private static bool CompatibleTemporarySupport(BodyVariantInfo? variant, string slot, string race, string otherRace)
    {
        if (variant is null || !string.Equals(variant.Slot, slot, StringComparison.OrdinalIgnoreCase)) return false;
        var identity = CharacterRaceCatalog.FromCode(race);
        var other = CharacterRaceCatalog.FromCode(otherRace);
        if (identity is null || !variant.SupportsGender(identity.Gender)) return false;
        if (CharacterRaceCatalog.RequiresSmallclothesSource(identity, other?.Gender, slot) && !variant.IsSmallclothesSupport) return false;
        return CharacterRaceCatalog.BodySupports(variant, race);
    }

    // These selections are only consulted when a partial body family lacks a
    // temporary region. They never enter the native graft list.
    private object BuildSupportContext(IReadOnlyList<FitSupportSelection>? context, string sourceRace, string targetRace)
    {
        var rows = context ?? [];
        return new
        {
            source = rows.Where(row => row.Source is not null && _bodies.IsEnabled(row.Source) && CompatibleTemporarySupport(row.Source, row.Slot, sourceRace, targetRace)).Select(row => new
            { slot = row.Slot, rbody = row.Source!.RBodyPath, body = row.Source.BodyId, variant = row.Source.VariantId, payload_race_code = CharacterRaceCatalog.ResolveBodyPayloadRace(row.Source, sourceRace) }).ToArray(),
            target = rows.Where(row => row.Target is not null && _bodies.IsEnabled(row.Target) && CompatibleTemporarySupport(row.Target, row.Slot, targetRace, sourceRace)).Select(row => new
            { slot = row.Slot, rbody = row.Target!.RBodyPath, body = row.Target.BodyId, variant = row.Target.VariantId, payload_race_code = CharacterRaceCatalog.ResolveBodyPayloadRace(row.Target, targetRace) }).ToArray(),
        };
    }

    private void ValidateStandardBodySelections(IEnumerable<SlotConversionSelection> slots, string modelRaceCode, bool useVanillaSourceBody = false)
    {
        var identity = CharacterRaceCatalog.FromCode(modelRaceCode)
            ?? throw new InvalidOperationException($"Unknown source character code c{modelRaceCode}.");
        foreach (var slot in slots)
        {
            _bodies.RequireEnabled(slot.Target);
            if (!useVanillaSourceBody)
            {
                if (slot.Source is null)
                    throw new InvalidOperationException($"{slot.Slot} requires a source body.");
                _bodies.RequireEnabled(slot.Source);
                if (!CharacterRaceCatalog.StandardBodySupports(slot.Source, modelRaceCode))
                    throw new InvalidOperationException($"{slot.Source.BodyName} / {slot.Source.VariantName} has no source payload compatible with {identity.DisplayName}. Use Gender / Race Swap for a different character race.");
            }
            if (!CharacterRaceCatalog.StandardBodySupports(slot.Target, modelRaceCode))
                throw new InvalidOperationException($"{slot.Target.BodyName} / {slot.Target.VariantName} has no target payload compatible with {identity.DisplayName}. Use Gender / Race Swap for a different character race.");
        }
    }

    private void ValidateRaceSwapBodySelections(IEnumerable<SlotConversionSelection> slots, string sourceRaceCode, CharacterRaceIdentity targetIdentity)
    {
        var sourceIdentity = CharacterRaceCatalog.FromCode(sourceRaceCode)
            ?? throw new InvalidOperationException($"Unknown source character code c{sourceRaceCode}.");
        foreach (var slot in slots)
        {
            if (slot.Source is null)
                throw new InvalidOperationException($"{slot.Slot} requires a source body for race/gender swap.");
            _bodies.RequireEnabled(slot.Source);
            _bodies.RequireEnabled(slot.Target);
            if (!slot.Source.SupportsGender(sourceIdentity.Gender) || !CharacterRaceCatalog.BodySupports(slot.Source, sourceRaceCode))
                throw new InvalidOperationException($"{slot.Source.BodyName} / {slot.Source.VariantName} is not a {sourceIdentity.Gender.ToLowerInvariant()} source body compatible with c{sourceRaceCode}.");
            if (!slot.Target.SupportsGender(targetIdentity.Gender) || !CharacterRaceCatalog.BodySupports(slot.Target, targetIdentity.Code))
                throw new InvalidOperationException($"{slot.Target.BodyName} / {slot.Target.VariantName} is not a {targetIdentity.Gender.ToLowerInvariant()} target body compatible with {targetIdentity.DisplayName}.");
            if (CharacterRaceCatalog.RequiresSmallclothesTarget(sourceIdentity.Gender, targetIdentity, slot.Slot) && !slot.Target.IsSmallclothesSupport)
                throw new InvalidOperationException($"Female-to-male gender ports require an authored SFW Smallclothes Legs target; {slot.Target.BodyName} / {slot.Target.VariantName} is not marked as one.");
            if (CharacterRaceCatalog.RequiresSmallclothesSource(sourceIdentity, targetIdentity.Gender, slot.Slot) && !slot.Source.IsSmallclothesSupport)
                throw new InvalidOperationException($"Male-to-female gender ports require an authored SFW Smallclothes Legs source; {slot.Source.BodyName} / {slot.Source.VariantName} is not marked as one.");
        }
    }

    private void RequireBridgeAvailable()
    {
        if (!_bridge.Status.Available)
            throw new InvalidOperationException(_bridge.Status.Detail);
    }

    private void DeleteUnreferencedGeneratedFile(GeneratedModelFile generated)
    {
        try
        {
            if (File.Exists(generated.AbsolutePath))
                File.Delete(generated.AbsolutePath);
            var directory = Path.GetDirectoryName(generated.AbsolutePath);
            if (!string.IsNullOrWhiteSpace(directory) && Directory.Exists(directory) && !Directory.EnumerateFileSystemEntries(directory).Any())
                Directory.Delete(directory);
        }
        catch (Exception cleanupError)
        {
            _log.Warning(cleanupError, "RavaFit could not remove an unreferenced generated model after the metadata transaction failed: {Path}", generated.AbsolutePath);
        }
    }

    private void DeleteUnreferencedSupportFile(string path)
    {
        try
        {
            if (File.Exists(path)) File.Delete(path);
            var directory = Path.GetDirectoryName(path);
            while (!string.IsNullOrWhiteSpace(directory) && Directory.Exists(directory) && !Directory.EnumerateFileSystemEntries(directory).Any())
            {
                var parent = Path.GetDirectoryName(directory);
                Directory.Delete(directory);
                if (string.Equals(Path.GetFileName(directory), "TargetBodyOptions", StringComparison.OrdinalIgnoreCase)) break;
                directory = parent;
            }
        }
        catch (Exception cleanupError)
        {
            _log.Warning(cleanupError, "RavaFit could not remove an unreferenced target-body support asset after the metadata transaction failed: {Path}", path);
        }
    }

    private string CreateWorkDirectory(string kind)
    {
        var root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RavaFit", "Work");
        var path = Path.Combine(root, $"{DateTime.UtcNow:yyyyMMdd-HHmmss}-{kind}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static string? ResolveBodyRaceCode(BodyVariantInfo variant, string preferredRaceCode)
        => CharacterRaceCatalog.ResolveBodyPayloadRace(variant, preferredRaceCode);

    private static bool IsResolvedLalafellTarget(BodyVariantInfo variant, string preferredRaceCode)
        => LalafellContentGuard.IsLalafell(CharacterRaceCatalog.FromCode(ResolveBodyRaceCode(variant, preferredRaceCode) ?? variant.CanonicalRaceCode));

    private static string? TryResolveRaceCode(string gamePath)
    {
        try { return ResolveRaceCode(gamePath); }
        catch { return null; }
    }

    private static string ResolveRaceCode(string gamePath)
    {
        var path = gamePath.Replace('\\', '/');
        var slash = path.LastIndexOf('/');
        var file = slash >= 0 ? path[(slash + 1)..] : path;
        if (file.Length >= 5 && char.ToLowerInvariant(file[0]) == 'c')
        {
            var value = file.AsSpan(1, 4);
            if (value[0] is >= '0' and <= '9' && value[1] is >= '0' and <= '9' && value[2] is >= '0' and <= '9' && value[3] is >= '0' and <= '9')
                return value.ToString();
        }
        throw new NotSupportedException($"RavaFit cannot determine the human race code for model path {gamePath}.");
    }

    private static string? TryResolveBodyModelSlot(string gamePath)
    {
        var path = gamePath.Replace('\\', '/');
        if (path.EndsWith("_top.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Chest;
        if (path.EndsWith("_dwn.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Legs;
        if (path.EndsWith("_glv.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Hands;
        if (path.EndsWith("_sho.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Feet;
        return null;
    }

    private static string ResolvePrimaryBodySlot(string gamePath, string? requestedPrimaryBodySlot)
    {
        var physical = TryResolveBodyModelSlot(gamePath);
        if (physical is not null) return physical;
        var accessory = AccessoryModelSlots.FromGamePath(gamePath);
        if (accessory is null)
            throw new NotSupportedException($"RavaFit cannot determine a supported equipment/accessory container for model path {gamePath}.");
        if (string.IsNullOrWhiteSpace(requestedPrimaryBodySlot) || !BodySlots.All.Contains(requestedPrimaryBodySlot, StringComparer.OrdinalIgnoreCase))
            throw new InvalidOperationException($"Accessory model {gamePath} needs a coverage-inferred Chest/Legs/Hands/Feet fitting region.");
        return BodySlots.All.First(slot => string.Equals(slot, requestedPrimaryBodySlot, StringComparison.OrdinalIgnoreCase));
    }

    private static (bool SourceContainsBody, bool TransplantTargetBody, bool FitOnly) ResolveBodyOutputPolicy(string gamePath, bool? requestedSourceContainsBody, bool? requestedTransplantTargetBody)
    {
        var fitOnly = AccessoryModelSlots.FromGamePath(gamePath) is not null;
        // Detecting embedded body geometry does not grant accessories body-transplant authority.
        var sourceContainsBody = requestedSourceContainsBody ?? !fitOnly;
        var transplantTargetBody = !fitOnly && (requestedTransplantTargetBody ?? sourceContainsBody);
        return (sourceContainsBody, transplantTargetBody, fitOnly);
    }

    private void RecordSolverWarnings(JsonElement reply)
    {
        if (!reply.TryGetProperty("warnings", out var warnings) || warnings.ValueKind != JsonValueKind.Array)
            return;
        foreach (var entry in warnings.EnumerateArray())
        {
            if (entry.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(entry.GetString()))
                continue;
            var warning = entry.GetString()!;
            _log.Warning("RavaFit conversion warning: {Warning}", warning);
        }
        foreach (var message in ConversionWarningSummary.Describe(reply))
            AddUserWarning(message);
    }

    private void AddUserWarning(string warning)
    {
        if (!LastWarning.Split('\n').Contains(warning, StringComparer.Ordinal))
            LastWarning = string.IsNullOrEmpty(LastWarning) ? warning : LastWarning + "\n" + warning;
    }

    private async Task FitPreparedOutfitAsync(IReadOnlyList<PreparedOutfitFit> fits, CancellationToken cancellationToken)
    {
        var specs = fits.Select(fit => fit.SpecPath).ToArray();
        var workers = _solver.FitWorkerCount(specs);
        SetProgress(ConversionStage.Fitting, 0.25f, $"Fitting {fits.Count} model(s) on {workers} CPU worker(s)");
        var replies = await _solver.ConvertBatchAsync(specs, workers,
            finished => SetProgress(ConversionStage.Fitting, 0.25f + 0.50f * finished / fits.Count,
                $"Fitting {finished}/{fits.Count} model(s) complete"), cancellationToken).ConfigureAwait(false);

        // Validate every original-input solver result before touching mod files.
        for (var index = 0; index < fits.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var reply = replies[index];
            RecordSolverWarnings(reply);
            if (!reply.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
                throw new InvalidOperationException($"Solver conversion did not complete successfully for {fits[index].FileName}.");
            if (!File.Exists(fits[index].SolvedGlb))
                throw new FileNotFoundException("Solver did not produce solved.glb.", fits[index].SolvedGlb);
        }
        for (var index = 0; index < fits.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SetProgress(ConversionStage.Building, 0.75f + 0.13f * index / fits.Count, fits[index].BuildDetail);
            await fits[index].BuildAsync(replies[index]).ConfigureAwait(false);
        }
    }

    private void SetProgress(ConversionStage stage, float progress, string detail)
    {
        Progress = new ConversionProgress(stage, Math.Clamp(progress, 0, 1), detail);
        ProgressChanged?.Invoke();
    }
}
