using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using RavaFit.Core.Animation;
using RavaFit.Core.Models;

namespace RavaFit.Services.Animation;

internal sealed record AnimationEditResult(string ModName, string ModRoot, int StartupsRemoved,
    int SkirtTracks, int TailTracks, int PhysicsFiles, int UnchangedPhysicsFiles, int SeamlessLoops = 0, int UnsupportedFiles = 0);

internal sealed partial class AnimationPortService
{
    public IReadOnlyList<AnimationEditPlan.Family> GetAnimationEditFamilies(PenumbraModInfo? mod)
        => mod is null ? [] : AnimationEditPlan.Families(Inspect(mod).GamePaths);

    /// <summary>Make a separate mod copy. Each edited PAP remains attached to
    /// its existing option; no original animation, sound or other asset is deleted.</summary>
    public async Task<AnimationEditResult> EditAnimationAsync(PenumbraModInfo sourceMod,
        IReadOnlyCollection<string> selectedGamePaths, bool removeStartup, SecondaryMotionOptions physics,
        CancellationToken cancellationToken = default, bool seamlessLoop = false)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        Busy = true;
        string? destinationRoot = null, workRoot = null;
        var created = false;
        var registered = false;
        try
        {
            LastError = string.Empty;
            if (!removeStartup && physics == SecondaryMotionOptions.None && !seamlessLoop)
                throw new InvalidOperationException("Choose at least one animation edit.");
            var root = ReadMeta(sourceMod);
            if (ReadInt(root, "FileVersion") != 4)
                throw new InvalidOperationException("Choose an installed animation mod.");
            bool Available(string path) => _skeletons.GameFileExists(path)
                && (_papLoadTable.Value?.Resolve(path) ?? path).Equals(path, StringComparison.OrdinalIgnoreCase);
            var availableSelection = selectedGamePaths.Where(Available).ToArray();
            if (availableSelection.Length == 0)
                throw new InvalidOperationException("This animation has no available game replacement to edit.");
            var edits = AnimationEditPlan.Build(root, availableSelection, removeStartup, physics != SecondaryMotionOptions.None, Available, seamlessLoop);
            var contentGuard = new Lazy<bool>(() => LalafellContentGuard.InspectAnimation(sourceMod).Blocked);
            foreach (var edit in edits)
            {
                var race = CharacterRaceCatalog.FromCode(AnimationPathPlan.RaceCode(edit.TargetPath))!;
                if ((LalafellContentGuard.IsLalafell(race)
                    || (_papLoadTable.Value is { } table && LoadsForLalafell(edit.TargetPath, table)))
                    && contentGuard.Value)
                    throw new InvalidOperationException("This animation cannot be edited for the selected character.");
            }

            var actions = new List<string>();
            if (removeStartup) actions.Add("No startup");
            if (seamlessLoop) actions.Add("Seamless loop");
            if (physics.HasFlag(SecondaryMotionOptions.Skirt)) actions.Add("Skirt physics");
            if (physics.HasFlag(SecondaryMotionOptions.Tail)) actions.Add("Tail physics");
            var suffix = " - " + string.Join(", ", actions);
            var destinationName = sourceMod.Name + suffix;
            var parent = Directory.GetParent(sourceMod.ModRoot)?.FullName
                ?? throw new InvalidOperationException("The selected mod has no parent folder.");
            destinationRoot = Path.Combine(parent, SanitizeDirectoryName(Path.GetFileName(sourceMod.ModRoot) + suffix));
            // Do not overwrite an earlier edited copy, even if it is disabled.
            if (Directory.Exists(destinationRoot))
            {
                var n = 2;
                while (Directory.Exists(destinationRoot + " (" + n + ")")) n++;
                destinationRoot += " (" + n + ")";
                destinationName += " (" + n + ")";
            }

            Progress = new(AnimationPortStage.Copying, 0.05f, "Copying original animation...");
            Directory.CreateDirectory(destinationRoot);
            created = true;
            CopyDirectory(sourceMod.ModRoot, destinationRoot, cancellationToken);
            workRoot = Path.Combine(Path.GetTempPath(), "RavaFit", "animation-edit", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(workRoot);

            var rigCache = new Dictionary<string, IReadOnlyList<AnimationSkeletonCandidate>>(StringComparer.OrdinalIgnoreCase);
            var currentRigCache = new Dictionary<string, IReadOnlyList<AnimationTargetSkeletonSnapshot>>(StringComparer.OrdinalIgnoreCase);
            var gameFiles = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var gameBytes = new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase);
            var edited = new Dictionary<(int, string), (string FullPath, IReadOnlyList<AnimationTargetSkeletonSnapshot> Rig)>();
            var generatedMappings = new List<(AnimationEditPlan.Edit Edit, string RelativePath, AnimationPapRewriteResult Result)>();
            var blocked = new Dictionary<AnimationEditPlan.Edit, string>();
            var skirtTracks = 0;
            var tailTracks = 0;
            var physicsFiles = 0;
            var unchangedPhysicsFiles = 0;
            var startups = 0;
            var seamlessLoops = 0;

            byte[] ReadGame(string path)
            {
                if (!gameBytes.TryGetValue(path, out var bytes))
                    gameBytes[path] = bytes = _skeletons.ReadGameFileBytes(path);
                return bytes;
            }
            async Task<string> Materialize(AnimationEditPlan.Mapping source)
            {
                if (!source.GameFile)
                {
                    var full = SafeResolve(destinationRoot, source.SourceReference);
                    if (!File.Exists(full)) throw new FileNotFoundException("An animation file is missing from the selected mod.", full);
                    return full;
                }
                var path = AnimationPathPlan.Normalize(source.SourceReference);
                if (AnimationPathPlan.RaceCode(path) is null)
                    throw new InvalidDataException("The selected mod uses an animation that cannot be edited.");
                if (gameFiles.TryGetValue(path, out var cached)) return cached;
                var targetFile = Path.Combine(workRoot, Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(path))) + ".pap");
                await File.WriteAllBytesAsync(targetFile, ReadGame(path), cancellationToken).ConfigureAwait(false);
                gameFiles[path] = targetFile;
                return targetFile;
            }

            for (var i = 0; i < edits.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var edit = edits[i];
                Progress = new(AnimationPortStage.Converting, 0.1f + 0.8f * i / edits.Count,
                    edit.Startup ? "Removing startup animation..." : seamlessLoop && AnimationEditPlan.IsLoop(edit.TargetPath) ? "Smoothing the loop..." : "Adding natural movement...");
                var targetBytes = ReadGame(edit.TargetPath);
                var targetHeader = PapTargetHeader.Read(targetBytes);
                var targetRace = CharacterRaceCatalog.FromCode(targetHeader.RaceCode)!;
                if (AnimationPathPlan.RaceCode(edit.TargetPath) != targetRace.Code)
                    throw new InvalidDataException("This animation is not compatible with its selected game replacement.");
                var mappedRace = CharacterRaceCatalog.FromCode(AnimationPathPlan.RaceCode(edit.Source.GamePath))!;
                var sourcePath = await Materialize(edit.Source).ConfigureAwait(false);
                IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig, targetRig;
                if (edit.Startup && AnimationEditPlan.FailedDependencies(edits, blocked.Keys).Contains(edit))
                {
                    blocked[edit] = "Its matching loop could not be edited.";
                    continue;
                }
                // Startup must hold the *edited loop* first pose if physics was
                // added to that option, not the old source clip or a game fallback.
                if (edit.Startup && edit.SourceContainerIndex is { } sourceIndex
                    && edited.TryGetValue((sourceIndex, edit.Source.GamePath), out var bakedLoop))
                {
                    sourcePath = bakedLoop.FullPath;
                    sourceRig = targetRig = bakedLoop.Rig;
                }
                else
                {
                    try
                    {
                        var pair = await GetAutomaticSkeletonPairAsync(sourcePath, mappedRace, targetRace,
                            rigCache, cancellationToken, vanillaSource: edit.Source.GameFile,
                            sameRigPhysics: !edit.Startup && !seamlessLoop ? physics : SecondaryMotionOptions.None,
                            sameRigPhysicsIsLoop: AnimationEditPlan.IsLoop(edit.TargetPath)).ConfigureAwait(false);
                        sourceRig = pair.Source;
                        targetRig = pair.Target;
                    }
                    catch (InvalidDataException ex)
                    {
                        _log.Warning("Animation variant left unchanged for {Path}: {Reason}", edit.TargetPath, ex.Message);
                        blocked[edit] = ex.Message;
                        continue;
                    }
                }

                var requestedMotion = edit.Startup ? SecondaryMotionOptions.None : physics;
                var smooth = seamlessLoop && !edit.Startup && AnimationEditPlan.IsLoop(edit.TargetPath);
                if (!edit.Startup)
                {
                    SecondaryMotionOptions chains;
                    try { chains = AnimationSkeletonService.GetSecondaryMotionChains(targetRig); }
                    catch (InvalidDataException ex)
                    {
                        _log.Warning("Animation variant left unchanged for {Path}: {Reason}", edit.TargetPath, ex.Message);
                        blocked[edit] = ex.Message;
                        continue;
                    }
                    // If this is the currently loaded character, its live rig
                    // may extend the original animation with custom physics
                    // bones. Require exact original index/local-bind parity:
                    // never substitute a merely similarly named rig.
                    if ((requestedMotion & ~chains) != SecondaryMotionOptions.None
                        && PapTargetHeader.Read(await File.ReadAllBytesAsync(sourcePath, cancellationToken).ConfigureAwait(false)).RaceCode == targetRace.Code
                        && _skeletons.GetChoices(targetRace).Any(choice => choice.Id == AnimationSkeletonService.CurrentChoiceId))
                    {
                        try
                        {
                            if (!currentRigCache.TryGetValue(targetRace.Code, out var currentRig))
                                currentRigCache[targetRace.Code] = currentRig = await _skeletons.LoadAsync(targetRace,
                                    AnimationSkeletonService.CurrentChoiceId, cancellationToken).ConfigureAwait(false);
                            var compatible = sourceRig.All(original => currentRig.Any(candidate =>
                                AnimationPapRetargeter.CanPreserveSourcePose(original, candidate)));
                            var currentChains = AnimationSkeletonService.GetSecondaryMotionChains(currentRig);
                            if (compatible && (currentChains & requestedMotion) != (chains & requestedMotion)
                                && (currentChains & chains & requestedMotion) == (chains & requestedMotion))
                            {
                                targetRig = currentRig;
                                chains = currentChains;
                            }
                        }
                        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException)
                        {
                            _log.Debug(ex, "Current character's extra motion bones could not be verified.");
                        }
                    }
                    // A tail-less variant must not prevent editing other variants
                    // that actually have a tail. Do not invent skeleton controls.
                    requestedMotion &= chains;
                    if (requestedMotion == SecondaryMotionOptions.None && !smooth)
                    {
                        unchangedPhysicsFiles++;
                        continue;
                    }
                }
                var identity = $"{edit.ContainerIndex}|{edit.TargetPath}|{edit.Source.SourceReference}|{edit.Startup}";
                var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(identity))).ToLowerInvariant();
                var relative = $"ravafit/animationedit/{hash[..24]}.pap";
                var output = SafeResolve(destinationRoot, relative);
                var result = await _retargeter.RewriteFileAsync(sourcePath, output, sourceRig, targetRig, targetHeader,
                    targetRace.Code, cancellationToken, requestedMotion, isUpperBodyOverlay: IsUpperBodyPap(edit.TargetPath),
                    isLoop: AnimationEditPlan.IsLoop(edit.TargetPath), startupTemplate: edit.Startup ? targetBytes : null, seamlessLoop: smooth).ConfigureAwait(false);
                if (result.Status == AnimationPapRewriteStatus.Blocked)
                {
                    _log.Warning("Animation edit blocked for {Path}: {Reason}", edit.TargetPath, result.Reason);
                    blocked[edit] = result.Reason;
                    if (File.Exists(output)) File.Delete(output);
                    continue;
                }
                if (!edit.Startup)
                {
                    if (result.SkirtTracks + result.TailTracks == 0 && !smooth)
                    {
                        unchangedPhysicsFiles++;
                        File.Delete(output);
                        continue; // Keep the authored PAP byte-for-byte when no motion was added.
                    }
                    edited[(edit.ContainerIndex, edit.TargetPath)] = (output, targetRig);
                }
                generatedMappings.Add((edit, relative, result));
            }

            // Keep startup/loop redirects atomic even when a later startup
            // fails. Delete only generated copies, never either original.
            var failed = AnimationEditPlan.FailedDependencies(edits, blocked.Keys);
            for (int i = generatedMappings.Count - 1; i >= 0; i--)
            {
                var generated = generatedMappings[i];
                if (failed.Contains(generated.Edit))
                {
                    File.Delete(SafeResolve(destinationRoot, generated.RelativePath));
                    generatedMappings.RemoveAt(i);
                    _log.Warning("Animation variant {Path} kept original with its unsupported startup/loop partner.", generated.Edit.TargetPath);
                    continue;
                }
                if (generated.Edit.Startup) startups++;
                else
                {
                    var result = generated.Result;
                    skirtTracks += result.SkirtTracks;
                    tailTracks += result.TailTracks;
                    if (seamlessLoop && AnimationEditPlan.IsLoop(generated.Edit.TargetPath)) seamlessLoops++;
                    if (result.SkirtTracks + result.TailTracks > 0) physicsFiles++;
                }
            }
            string UnsupportedReason() => blocked.Count == 0 ? "" :
                " " + string.Join(" ", blocked.Values.Distinct().Take(2));

            if (physics.HasFlag(SecondaryMotionOptions.Skirt) && skirtTracks == 0)
                throw new InvalidDataException("No natural skirt movement could be added to this animation." + UnsupportedReason());
            if (physics.HasFlag(SecondaryMotionOptions.Tail) && tailTracks == 0)
                throw new InvalidDataException("No natural tail movement could be added to this animation." + UnsupportedReason());
            if (seamlessLoop && seamlessLoops == 0)
                throw new InvalidDataException("No repeating animation could be smoothed." + UnsupportedReason());
            if (removeStartup && startups == 0)
                throw new InvalidDataException("No startup animation could be removed." + UnsupportedReason());
            foreach (var (edit, relative, _) in generatedMappings)
            {
                if (!File.Exists(SafeResolve(destinationRoot, relative)))
                    throw new InvalidDataException("An edited animation file was not written.");
                AnimationEditPlan.SetGenerated(edit, relative);
            }
            SetProperty(root, "Name", JsonValue.Create(destinationName));
            SetProperty(root, "Identifier", JsonValue.Create(Guid.NewGuid().ToString("D")));
            SetProperty(root, "LastWrite", JsonValue.Create(DateTimeOffset.UtcNow.ToString("O")));
            var existing = ReadString(root, "Description")?.Trim() ?? string.Empty;
            SetProperty(root, "Description", JsonValue.Create(existing + "\n\nRavaFit edited copy of '" + sourceMod.Name
                + "'. Original animation and creator credit retained. Check the original creator's permissions before sharing."));
            Progress = new(AnimationPortStage.Writing, 0.95f, "Saving edited animation...");
            var meta = Path.Combine(destinationRoot, "meta.json");
            var tempMeta = meta + ".ravafit-" + Guid.NewGuid().ToString("N") + ".tmp";
            await File.WriteAllTextAsync(tempMeta, root.ToJsonString(new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);
            _ = JsonNode.Parse(await File.ReadAllTextAsync(tempMeta, cancellationToken).ConfigureAwait(false))
                ?? throw new InvalidDataException("Edited mod metadata could not be checked.");
            File.Move(tempMeta, meta, true);
            var add = await _penumbra.AddModAsync(Path.GetFileName(destinationRoot), cancellationToken).ConfigureAwait(false);
            if (!add.Success) throw new InvalidOperationException("Penumbra could not add the edited animation.");
            registered = true;
            await _penumbra.RefreshAsync(cancellationToken).ConfigureAwait(false);
            Progress = new(AnimationPortStage.Complete, 1f, "Done");
            _log.Information("Edited animation copy {Mod}: {Startups} one-frame startups, {Skirt} skirt tracks, {Tail} tail tracks.", destinationName, startups, skirtTracks, tailTracks);
            return new(destinationName, destinationRoot, startups, skirtTracks, tailTracks, physicsFiles, unchangedPhysicsFiles, seamlessLoops, failed.Count);
        }
        catch (Exception ex)
        {
            LastError = ex.Message;
            Progress = new(AnimationPortStage.Failed, 1f, "Failed");
            _log.Error(ex, "RavaFit animation edit failed.");
            if (created && !registered && destinationRoot is not null)
            {
                try { Directory.Delete(destinationRoot, true); }
                catch (Exception cleanup) { _log.Warning(cleanup, "Could not remove incomplete edited animation copy."); }
            }
            throw;
        }
        finally
        {
            if (workRoot is not null)
                try { Directory.Delete(workRoot, true); } catch { }
            Busy = false;
            _gate.Release();
        }
    }
}
