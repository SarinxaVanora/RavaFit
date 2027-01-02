using System.Security.Cryptography;
using System.Text.Json;
using RavaFit.Core.Conversion;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using RavaFit.ModelBridge;

namespace RavaFit.Services;

internal sealed partial class ConversionService
{
    private sealed record WeightWork(WornModelSource Source, string SourceGlb, string OutputGlb,
        string SourceMdl, string OutputMdl, byte[] OriginalHash, IReadOnlyList<string> Skeleton);

    internal async Task<string> CorrectWornWeightsAsync(QuickOutfitSnapshot snapshot,
        Func<Task<bool>> stillWearing, CancellationToken token)
    {
        await _conversionGate.WaitAsync(token).ConfigureAwait(false);
        var generated = new List<GeneratedModelFile>();
        var committed = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            LastError = string.Empty;
            LastWarning = string.Empty;
            RequireBridgeAvailable();
            if (!_solver.WeightRepairReady)
                throw new InvalidOperationException("Install the current RavaFit runtime to correct outfit weights.");
            if (snapshot.Race.Race == "Lalafell")
            {
                foreach (var group in snapshot.Models.GroupBy(m => m.Mod.Directory, StringComparer.OrdinalIgnoreCase))
                {
                    var guard = LalafellContentGuard.InspectOutfit(group.First().Mod,
                        group.Select(m => (m.GroupKey, m.OptionKey)).Distinct().ToArray(), []);
                    if (guard.Blocked)
                        throw new NotSupportedException("This outfit is not eligible for Lalafell weight correction.");
                }
            }
            if (!await stillWearing().ConfigureAwait(false))
                throw new InvalidOperationException("Your outfit changed. Try again.");
            SetProgress(ConversionStage.Preparing, 0.02f, "Reading current outfit");
            var root = CreateWorkDirectory("quick-weights");
            var work = new List<WeightWork>();
            for (int i = 0; i < snapshot.Models.Count; i++)
            {
                token.ThrowIfCancellationRequested();
                var item = snapshot.Models[i];
                var dir = Path.Combine(root, $"model-{i:D2}");
                Directory.CreateDirectory(dir);
                var native = Path.Combine(dir, "original.mdl");
                var original = await File.ReadAllBytesAsync(item.PhysicalPath, token).ConfigureAwait(false);
                await File.WriteAllBytesAsync(native, original, token).ConfigureAwait(false);
                var glb = Path.Combine(dir, "source.glb");
                var doc = PenumbraV4Document.Load(Path.Combine(item.Mod.ModRoot, "meta.json"));
                var est = doc.GetEstSkeletonOverrides(item.GroupKey, item.OptionKey, item.Model.GamePath,
                        snapshot.Settings[item.Mod.Directory])
                    .Select(x => new EstSkeletonOverride(x.Slot, x.Entry, x.Gender, x.Race, x.SetId, x.Source)).ToArray();
                var actorGamePath = CharacterRaceCatalog.RewriteHumanRaceCode(item.Model.GamePath, snapshot.Race.Code);
                var request = new ModelExportRequest(actorGamePath, native, glb, est);
                var skeleton = await _bridge.ResolveSourceRigAsync(request, snapshot.Race.Code, false, token).ConfigureAwait(false);
                await _bridge.ExportAsync(request with { SkeletonPathsOverride = skeleton }, token).ConfigureAwait(false);
                if (!File.Exists(glb)) throw new InvalidDataException("Could not read an equipped model.");
                work.Add(new WeightWork(item, glb, Path.Combine(dir, "corrected.glb"), native,
                    Path.Combine(dir, "corrected.mdl"), SHA256.HashData(original), skeleton));
                SetProgress(ConversionStage.Exporting, 0.05f + 0.20f * (i + 1) / snapshot.Models.Count, "Reading outfit models");
            }

            // Actual active body redirects are fallback support for bodyless
            // clothing, not replacement geometry. The runtime prefers native
            // skin already present in the outfit over these complete references.
            var bodyGlbs = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var baseRig = work.OrderByDescending(w => w.Skeleton.Count).First().Skeleton;
            foreach (var slot in BodySlots.All)
            {
                token.ThrowIfCancellationRequested();
                try
                {
                    var (path, payloadRace) = ResolveVanillaBodyGamePath(snapshot.Race.Code, slot);
                    // Native model path may be redirected by the player's active body mod.
                    var live = await _penumbra.ResolveActorPathAsync(path).ConfigureAwait(false);
                    var native = Path.Combine(root, $"body-{slot.ToLowerInvariant()}.mdl");
                    if (Path.IsPathRooted(live) && File.Exists(live)) File.Copy(live, native);
                    else if (!Path.IsPathRooted(live) &&
                        string.Equals(PenumbraV4Writer.NormalizeGamePath(live), PenumbraV4Writer.NormalizeGamePath(path), StringComparison.OrdinalIgnoreCase))
                    {
                        var data = _dataManager.GetFile(path);
                        if (data is null) continue;
                        await File.WriteAllBytesAsync(native, data.Data, token).ConfigureAwait(false);
                    }
                    else continue; // Unknown swap/source is not reliable anatomical evidence.
                    var glb = Path.Combine(root, $"body-{slot.ToLowerInvariant()}.glb");
                    var actorPath = CharacterRaceCatalog.RewriteHumanRaceCode(path, snapshot.Race.Code);
                    await _bridge.ExportAsync(new ModelExportRequest(actorPath, native, glb, SkeletonPathsOverride: baseRig), token).ConfigureAwait(false);
                    if (File.Exists(glb))
                    {
                        await AlignNativeSharedBodyAsync(native, glb, path, actorPath, payloadRace,
                            snapshot.Race.Code, [], baseRig, token).ConfigureAwait(false);
                        bodyGlbs[slot] = glb;
                    }
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    _log.Debug(ex, "Could not certify current body support for {Slot}", slot);
                }
            }
            var modelInputs = work.Select(w => (object)new
            {
                source_glb = w.SourceGlb, output_glb = w.OutputGlb, model_slot = w.Source.Slot,
                source_mdl = w.SourceMdl, output_mdl = w.OutputMdl,
            }).ToList();
            // Vanilla clothing is part of the motion/layer test, but never
            // changed or written to a mod. Read-only context uses the live model.
            foreach (var context in snapshot.Context)
            {
                token.ThrowIfCancellationRequested();
                var dir = Path.Combine(root, $"context-{modelInputs.Count:D2}");
                Directory.CreateDirectory(dir);
                var native = Path.Combine(dir, "original.mdl");
                if (Path.IsPathRooted(context.ActualPath) && File.Exists(context.ActualPath))
                    File.Copy(context.ActualPath, native);
                else
                {
                    var resource = _dataManager.GetFile(context.ActualPath)
                        ?? throw new InvalidOperationException("A worn reference model is unavailable. Redraw and try again.");
                    await File.WriteAllBytesAsync(native, resource.Data, token).ConfigureAwait(false);
                }
                var glb = Path.Combine(dir, "source.glb");
                var actorPath = CharacterRaceCatalog.RewriteHumanRaceCode(context.GamePath, snapshot.Race.Code);
                var request = new ModelExportRequest(actorPath, native, glb, SkeletonPathsOverride: baseRig);
                await _bridge.ExportAsync(request, token).ConfigureAwait(false);
                modelInputs.Add(new { source_glb = glb, output_glb = Path.Combine(dir, "untouched.glb"),
                    model_slot = context.Slot, read_only = true });
            }
            SetProgress(ConversionStage.Fitting, 0.30f, _solver.ContactRepairReady ? "Checking outfit fit and movement" : "Checking outfit movement");
            using var reply = await _solver.CallAsync("correct_outfit_weights", new
            {
                models = modelInputs,
                body_glbs = bodyGlbs,
                repair_contact = _solver.ContactRepairReady,
            }, token).ConfigureAwait(false);
            var response = reply.RootElement;
            if (!response.TryGetProperty("ok", out var ok) || !ok.GetBoolean())
                throw new InvalidOperationException("Weight correction could not complete. No mods were changed.");
            var status = response.GetProperty("status").GetString();
            if (status != "accepted")
            {
                _log.Information("RavaFit quick weight correction {Status}: {Report}", status ?? "unknown", response.GetRawText());
                SetProgress(ConversionStage.Complete, 1f, "Complete");
                return status == "no_improvement" ? "No safe fit or weight improvement was found. Your outfit is unchanged."
                    : "RavaFit couldn't verify this outfit's fit and movement. No mods were changed; see the log for details.";
            }
            if (!response.GetProperty("report").TryGetProperty("geometry_unchanged", out var geometry) ||
                geometry.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                throw new InvalidDataException("The repair result did not identify its geometry changes.");
            var contactCorrected = !geometry.GetBoolean();
            var changed = response.GetProperty("models").EnumerateArray().Where(m => m.GetProperty("changed").GetBoolean()).ToArray();
            if (changed.Length == 0) throw new InvalidDataException("No certified native outfit changes were returned.");
            var changes = new List<WeightWork>();
            var changedIndices = new HashSet<int>();
            foreach (var item in changed)
            {
                // The worker canonicalizes paths (including Windows short path aliases).
                // Use the request's validated model index and only read our own output path.
                var index = item.GetProperty("index").GetInt32();
                if (index < 0 || index >= work.Count || !changedIndices.Add(index)
                    || (item.TryGetProperty("read_only", out var readOnly) && readOnly.GetBoolean()))
                    throw new InvalidDataException("The outfit repair referenced an unexpected model.");
                var entry = work[index];
                var proof = item.GetProperty("native_verification");
                var untouched = proof.GetProperty("rest_and_non_skin_bytes_preserved").GetBoolean();
                var positionCertified = contactCorrected && proof.TryGetProperty("topology_and_other_bytes_preserved", out var unchanged)
                    && unchanged.GetBoolean() && proof.TryGetProperty("changed_native_positions", out var positions)
                    && positions.GetInt32() > 0;
                if ((!untouched && !positionCertified) || !File.Exists(entry.OutputMdl)
                    || new FileInfo(entry.OutputMdl).Length != new FileInfo(entry.SourceMdl).Length)
                    throw new InvalidDataException("Native model changes could not be verified. No mods were changed.");
                changes.Add(entry);
            }
            // Stale active files must not be modified after a long calculation.
            if (!await stillWearing().ConfigureAwait(false))
                throw new InvalidOperationException("Your outfit changed during weight correction. No mods were changed.");
            foreach (var entry in work)
                if (!SHA256.HashData(await File.ReadAllBytesAsync(entry.Source.PhysicalPath, token).ConfigureAwait(false)).AsSpan().SequenceEqual(entry.OriginalHash))
                    throw new InvalidOperationException("An original model changed during weight correction. No mods were changed.");
            SetProgress(ConversionStage.Building, 0.80f, "Saving reversible outfit corrections");
            var options = new List<(PenumbraModInfo Mod, WeightCorrectionOption Option)>();
            foreach (var mod in changes.GroupBy(w => w.Source.Mod.Directory, StringComparer.OrdinalIgnoreCase))
            {
                var redirects = new List<WeightCorrectionRedirect>();
                var owner = mod.First().Source.Mod;
                foreach (var entry in mod)
                {
                    var file = await _store.WriteAsync(owner.ModRoot, entry.Source.Model.GamePath,
                        contactCorrected ? "Corrected outfit fit" : "Corrected outfit weights", await File.ReadAllBytesAsync(entry.OutputMdl, token).ConfigureAwait(false), token).ConfigureAwait(false);
                    generated.Add(file);
                    redirects.Add(new WeightCorrectionRedirect(entry.Source.GroupKey, entry.Source.OptionKey, entry.Source.Model.GamePath,
                        entry.Source.Model.RelativePath, file.RelativePath));
                }
                var option = await _writer.AppendWeightCorrectionAsync(Path.Combine(owner.ModRoot, "meta.json"), redirects, token, contactCorrected).ConfigureAwait(false);
                foreach (var file in generated.Where(f => f.AbsolutePath.StartsWith(owner.ModRoot.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar,
                             StringComparison.OrdinalIgnoreCase))) committed.Add(file.AbsolutePath);
                options.Add((owner, option));
                var reload = await _penumbra.ReloadAsync(owner, token).ConfigureAwait(false);
                if (!reload.Success)
                    throw new InvalidOperationException("The outfit correction options were saved, but Penumbra could not reload the mod.");
            }
            if (!await stillWearing().ConfigureAwait(false))
                return "Outfit correction options were saved, but your outfit changed. Enable them manually in Penumbra.";
            foreach (var (mod, option) in options)
                await _penumbra.ApplyQuickSettingsAsync(snapshot.Actor.ActorIndex, snapshot.Actor.CollectionId, mod,
                    option.GroupName, [option.OptionName], token).ConfigureAwait(false);
            var blocked = 0;
            foreach (var file in generated)
            {
                var resolved = await _penumbra.ResolveActorPathAsync(file.GamePath).ConfigureAwait(false);
                if (!Path.IsPathRooted(resolved) || !string.Equals(Path.GetFullPath(resolved), file.AbsolutePath, StringComparison.OrdinalIgnoreCase)) blocked++;
            }
            await _penumbra.RedrawActorAsync(snapshot.Actor.ActorIndex).ConfigureAwait(false);
            SetProgress(ConversionStage.Complete, 1f, "Complete");
            _log.Information("RavaFit native outfit correction accepted: {Report}", response.GetRawText());
            return (blocked == 0
                ? (contactCorrected
                    ? $"Corrected local skin contact and/or weights on {changes.Count} outfit piece(s). Original files are unchanged. Switch off the correction in Penumbra to undo it."
                    : $"Corrected weights on {changes.Count} outfit piece(s). Rest geometry and original files are unchanged. Switch off the correction in Penumbra to undo it.")
                : $"Saved and selected outfit corrections, but {blocked} model redirect(s) are overridden by other active mods. Check Penumbra priorities. Original files are unchanged.");
        }
        catch (Exception ex)
        {
            foreach (var f in generated.Where(f => !committed.Contains(f.AbsolutePath))) DeleteUnreferencedGeneratedFile(f);
            LastError = ex.Message;
            SetProgress(ConversionStage.Failed, 1f, "Failed");
            _log.Error(ex, "RavaFit quick weight correction failed.");
            throw;
        }
        finally { _conversionGate.Release(); }
    }
}
