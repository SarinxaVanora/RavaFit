using RavaFit.Core.Conversion;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;

namespace RavaFit.Services;

internal sealed record ReadOnlyWornContext(string GamePath, string ActualPath, string Slot);

internal sealed record QuickOutfitSnapshot(PenumbraService.ActorResourceSnapshot Actor,
    CharacterRaceIdentity Race, IReadOnlyList<WornModelSource> Models,
    IReadOnlyDictionary<string, IReadOnlyDictionary<string, IReadOnlyCollection<string>>> Settings,
    int UnresolvedModels, IReadOnlyList<ReadOnlyWornContext> Context);

internal sealed class QuickOutfitService(PenumbraService penumbra, ConversionService conversion, BodyLibraryService bodies)
{
    private static bool Within(string path, string root)
    {
        var prefix = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        return Path.GetFullPath(path).StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
    }

    public async Task<QuickOutfitSnapshot> CaptureAsync(ushort actorIndex, CharacterRaceIdentity race, CancellationToken token)
    {
        var actor = await penumbra.CaptureActorResourcesAsync(actorIndex, token).ConfigureAwait(false);
        var selected = new Dictionary<string, IReadOnlyDictionary<string, IReadOnlyCollection<string>>>(StringComparer.OrdinalIgnoreCase);
        var documents = new Dictionary<string, PenumbraV4Document>(StringComparer.OrdinalIgnoreCase);
        var found = new List<WornModelSource>();
        var context = new List<ReadOnlyWornContext>();
        int unresolved = 0;
        foreach (var (actual, games) in actor.Resources)
        {
            token.ThrowIfCancellationRequested();
            if (!actual.EndsWith(".mdl", StringComparison.OrdinalIgnoreCase)) continue;
            var paths = games.Where(g => QuickOutfitPlan.WornSlot(g) is not null && !QuickOutfitPlan.IsBaseBody(g)).ToArray();
            if (paths.Length == 0) continue;
            void AddContext()
            {
                var path = paths.FirstOrDefault(g => string.Equals(g, actual, StringComparison.OrdinalIgnoreCase))
                    ?? (paths.Length == 1 ? paths[0] : null);
                if (path is not null) context.Add(new ReadOnlyWornContext(path, actual, QuickOutfitPlan.WornSlot(path)!));
            }
            if (!Path.IsPathRooted(actual)) { AddContext(); continue; }
            // Never edit a file merely because it resembles an equipped asset.
            // Penumbra identifies the active physical resource and its owner.
            var owners = actor.Mods.Where(mod => Within(actual, mod.ModRoot)).ToArray();
            if (owners.Length != 1 || !File.Exists(actual)) { unresolved += paths.Length; AddContext(); continue; }
            var mod = owners[0];
            if (!selected.TryGetValue(mod.Directory, out var settings))
            {
                var current = await penumbra.GetActorModSettingsAsync(mod, actor.CollectionId).ConfigureAwait(false);
                if (current is null) { unresolved += paths.Length; AddContext(); continue; }
                selected[mod.Directory] = settings = current;
            }
            if (!documents.TryGetValue(mod.Directory, out var document))
            {
                try { documents[mod.Directory] = document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json")); }
                catch (IOException) { unresolved += paths.Length; AddContext(); continue; }
                catch (InvalidDataException) { unresolved += paths.Length; AddContext(); continue; }
            }
            foreach (var game in paths)
            {
                var source = QuickOutfitPlan.Resolve(mod, document, settings, game, actual);
                if (source is null) { unresolved++; context.Add(new ReadOnlyWornContext(game, actual, QuickOutfitPlan.WornSlot(game)!)); }
                else found.Add(source);
            }
        }
        var unique = new List<WornModelSource>();
        foreach (var group in found.GroupBy(m => PenumbraV4Writer.NormalizeGamePath(m.Model.GamePath), StringComparer.OrdinalIgnoreCase))
        {
            var candidates = group.DistinctBy(m => (m.Mod.Directory, m.GroupKey, m.OptionKey, m.PhysicalPath)).ToArray();
            if (candidates.Length == 1) unique.Add(candidates[0]);
            else unresolved++;
        }
        // A resolved native resource may list several game-path aliases. It is
        // one visible model, not several overlapping garments.
        var deduped = new List<WornModelSource>();
        foreach (var aliases in unique.GroupBy(m => (m.PhysicalPath.ToLowerInvariant(), m.Slot)))
        {
            var list = aliases.ToArray();
            var exact = list.Where(m => m.Model.FileName.StartsWith("c" + race.Code, StringComparison.OrdinalIgnoreCase)).ToArray();
            if (list.Length == 1) deduped.Add(list[0]);
            else if (exact.Length == 1) deduped.Add(exact[0]);
            else { unresolved += list.Length; context.Add(new ReadOnlyWornContext(list[0].Model.GamePath, list[0].PhysicalPath, list[0].Slot)); }
        }
        unique = deduped;
        if (unique.Count == 0) throw new InvalidOperationException("No supported modded outfit models are currently worn. Redraw your character or equip a mod first.");
        // Multiple redirects to one physical file may be deliberate. Preserve
        // every exact game-path binding instead of choosing an arbitrary alias.
        return new QuickOutfitSnapshot(actor, race, unique.OrderBy(m => m.Model.GamePath, StringComparer.OrdinalIgnoreCase).ToArray(),
            selected, unresolved, context.Where(c => !unique.Any(m => string.Equals(m.PhysicalPath, c.ActualPath, StringComparison.OrdinalIgnoreCase)))
                .DistinctBy(c => (c.GamePath, c.ActualPath)).ToArray());
    }

    public async Task<bool> StillWearingAsync(QuickOutfitSnapshot snapshot, CancellationToken token)
    {
        try
        {
            var now = await penumbra.CaptureActorResourcesAsync(snapshot.Actor.ActorIndex, token).ConfigureAwait(false);
            if (now.CollectionId != snapshot.Actor.CollectionId) return false;
            if (!snapshot.Models.All(model => now.Resources.Any(entry =>
                string.Equals(entry.Key, model.PhysicalPath, StringComparison.OrdinalIgnoreCase) &&
                entry.Value.Any(path => string.Equals(PenumbraV4Writer.NormalizeGamePath(path),
                    PenumbraV4Writer.NormalizeGamePath(model.Model.GamePath), StringComparison.OrdinalIgnoreCase))))
                || !snapshot.Context.All(c => now.Resources.Any(e => string.Equals(e.Key, c.ActualPath, StringComparison.OrdinalIgnoreCase)
                    && e.Value.Any(path => string.Equals(path, c.GamePath, StringComparison.OrdinalIgnoreCase))))) return false;
            // The resource tree can lag an unreloaded collection. Cross-check
            // current path resolution as well as the actor's actual draw object.
            foreach (var model in snapshot.Models)
            {
                var live = await penumbra.ResolveActorPathAsync(model.Model.GamePath).ConfigureAwait(false);
                if (!Path.IsPathRooted(live) || !string.Equals(Path.GetFullPath(live), model.PhysicalPath, StringComparison.OrdinalIgnoreCase))
                    return false;
            }
            return true;
        }
        catch (InvalidOperationException) { return false; }
    }

    public async Task<string> CorrectWeightsAsync(QuickOutfitSnapshot snapshot, CancellationToken token)
    {
        var result = await conversion.CorrectWornWeightsAsync(snapshot, () => StillWearingAsync(snapshot, token), token).ConfigureAwait(false);
        return result + (snapshot.UnresolvedModels > 0 ? $" {snapshot.UnresolvedModels} ambiguous mod redirect(s) were left untouched." : "");
    }

    public async Task<string> ConvertFamilyAsync(QuickOutfitSnapshot snapshot, string sourceBodyId, string targetBodyId, CancellationToken token)
    {
        string display = targetBodyId == "yab" ? "YAB" : "Rue";
        if (!bodies.Variants.Any(v => v.BodyId == sourceBodyId) || !bodies.Variants.Any(v => v.BodyId == targetBodyId))
            throw new InvalidOperationException("Enable Rue and YAB in Manage Bodies before using this shortcut.");
        var analysed = new List<(WornModelSource Model, GarmentCoverageResult Analysis)>();
        foreach (var worn in snapshot.Models)
        {
            token.ThrowIfCancellationRequested();
            if (worn.Slot == "Head") continue; // The unified fit has no independent head body region.
            var analysis = await conversion.AnalyseCoverageAsync(worn.Mod, worn.GroupKey, worn.OptionKey, worn.Model,
                token, restrictSourceBodyId: $"{sourceBodyId}|{targetBodyId}", collectionId: snapshot.Actor.CollectionId).ConfigureAwait(false);
            if (analysis.SourceMatches.TryGetValue(analysis.PrimarySlot, out var primaryMatch)
                && primaryMatch.Variant.BodyId == targetBodyId)
            {
                if (primaryMatch.Confidence >= .85f || primaryMatch.Reason.StartsWith("Penumbra selection name", StringComparison.OrdinalIgnoreCase))
                    continue; // Already fitted to the requested target, do not refit it.
                // Bodyless parts can be ambiguous between related families; the
                // chosen direction explicitly supplies the intended source family.
                analysis = await conversion.AnalyseCoverageAsync(worn.Mod, worn.GroupKey, worn.OptionKey, worn.Model,
                    token, restrictSourceBodyId: sourceBodyId, collectionId: snapshot.Actor.CollectionId).ConfigureAwait(false);
            }
            analysed.Add((worn, analysis));
        }
        // Use the best direct source evidence from every equipped part when a
        // garment is bodyless. Never guess another size or drop Yiggle/buff.
        var shared = new Dictionary<string, BodyVariantInfo>(StringComparer.OrdinalIgnoreCase);
        foreach (var region in BodySlots.All)
        {
            var matches = analysed.SelectMany(x => x.Analysis.SourceMatches.Values)
                .Where(m => m.Slot == region && m.Variant.BodyId == sourceBodyId)
                .OrderByDescending(m => m.Reason.StartsWith("Embedded body", StringComparison.OrdinalIgnoreCase))
                .ThenByDescending(m => m.Confidence).ToArray();
            if (matches.Length > 0) shared[region] = matches[0].Variant;
        }
        var requests = new List<(WornModelSource Model, ConversionRequest Request)>();
        foreach (var (worn, analysis) in analysed)
        {
            var fileName = worn.Model.FileName;
            if (fileName.Length < 5) continue;
            var modelRace = fileName.Substring(1, 4);
            var required = analysis.Slots.Values.Where(s => s.Primary || s.Recommended).Select(s => s.Slot)
                .Append(analysis.PrimarySlot).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
            var slots = new List<SlotConversionSelection>();
            foreach (var slot in required)
            {
                var inferred = analysis.SourceMatches.GetValueOrDefault(slot)?.Variant;
                var reference = inferred?.BodyId == sourceBodyId ? inferred : shared.GetValueOrDefault(slot);
                if (reference is null && inferred?.BodyId == targetBodyId)
                    reference = QuickOutfitPlan.Counterpart(inferred, sourceBodyId, modelRace, bodies.ForSlot(slot));
                if (reference is null)
                    throw new InvalidOperationException($"Couldn't identify the {slot.ToLowerInvariant()} source size for {worn.Mod.Name}. Use the normal Convert screen to select it.");
                var target = QuickOutfitPlan.Counterpart(reference, targetBodyId, modelRace, bodies.ForSlot(slot));
                if (target is null)
                    throw new InvalidOperationException($"No matching {display} {slot.ToLowerInvariant()} variant for {reference.DisplayVariantName}. Choose it in the normal Convert screen.");
                slots.Add(new SlotConversionSelection(slot, reference, target, modelRace));
            }
            var primary = slots.Single(s => s.Slot == analysis.PrimarySlot);
            var support = new Dictionary<string, FitSupportSelection>(StringComparer.OrdinalIgnoreCase);
            foreach (var (slot, reference) in shared)
            {
                var target = QuickOutfitPlan.Counterpart(reference, targetBodyId, modelRace, bodies.ForSlot(slot));
                if (target is not null) support[slot] = new FitSupportSelection(slot, reference, target);
            }
            foreach (var slot in slots) support[slot.Slot] = new FitSupportSelection(slot.Slot, slot.Source, slot.Target);
            string label = $"{display} {primary.Target.DisplayVariantName}";
            requests.Add((worn, new ConversionRequest(worn.Mod.Directory, worn.Mod.Name, worn.Mod.ModRoot,
                worn.GroupKey, worn.OptionKey, [worn.Model], slots, label,
                PrimaryBodySlot: analysis.PrimarySlot, SourceContainsBody: analysis.SourceContainsBody,
                TransplantTargetBody: analysis.SourceContainsBody && AccessoryModelSlots.FromGamePath(worn.Model.GamePath) is null,
                SupportContext: support.Values.ToArray())));
        }
        if (requests.Count == 0) return $"No changes needed, or no compatible {sourceBodyId.ToUpperInvariant()} pieces were identified.";
        if (!await StillWearingAsync(snapshot, token).ConfigureAwait(false))
            throw new InvalidOperationException("Your outfit changed before conversion. Try again.");

        // Keep option names unique and clone source groups transactionally per
        // mod. Existing selected files never get overwritten.
        var toActivate = new List<(PenumbraModInfo Mod, string GroupKey, string SourceOptionKey, Guid NewId)>();
        foreach (var modGroup in requests.GroupBy(x => x.Model.Mod.Directory, StringComparer.OrdinalIgnoreCase))
        {
            token.ThrowIfCancellationRequested();
            var mod = modGroup.First().Model.Mod;
            var document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            var actual = new List<ConversionRequest>();
            var keys = new List<(string Group, string Source)>();
            var namesPerGroup = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
            foreach (var batch in modGroup.GroupBy(x => (x.Request.GroupKey, x.Request.SourceOptionKey)))
            {
                var first = batch.First().Request;
                var group = document.GetGroup(first.GroupKey);
                if (!namesPerGroup.TryGetValue(first.GroupKey, out var names))
                    namesPerGroup[first.GroupKey] = names = group.Options.Select(o => o.Name).ToHashSet(StringComparer.OrdinalIgnoreCase);
                var baseName = batch.Select(x => x.Request.OutputOptionName).Distinct(StringComparer.OrdinalIgnoreCase).Count() == 1
                    ? first.OutputOptionName : $"{display} outfit";
                var name = baseName;
                for (int i = 2; !names.Add(name); i++) name = $"{baseName} ({i})";
                // Same option may redirect multiple slots. Pass each piece's
                // actual fitting support independently but use one output option.
                foreach (var row in batch) actual.Add(row.Request with { OutputOptionName = name });
                keys.Add((first.GroupKey, first.SourceOptionKey));
            }
            var results = await conversion.RunOutfitConversionAsync(actual, token, collectionId: snapshot.Actor.CollectionId).ConfigureAwait(false);
            if (results.Count != keys.Count) throw new InvalidDataException("Converted option count did not match the planned outfit.");
            for (int i = 0; i < results.Count; i++) toActivate.Add((mod, keys[i].Group, keys[i].Source, results[i].NewOptionId));
        }

        if (!await StillWearingAsync(snapshot, token).ConfigureAwait(false))
            return $"Created {display} options, but your outfit changed during conversion. Enable the saved options manually.";
        var expectedRedirects = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var modGroup in toActivate.GroupBy(a => a.Mod.Directory, StringComparer.OrdinalIgnoreCase))
        {
            var mod = modGroup.First().Mod;
            var document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            var current = await penumbra.GetActorModSettingsAsync(mod, snapshot.Actor.CollectionId).ConfigureAwait(false)
                ?? throw new InvalidOperationException("The converted options were saved; your current Penumbra settings could not be read.");
            foreach (var group in modGroup.GroupBy(a => a.GroupKey, StringComparer.OrdinalIgnoreCase))
            {
                var owner = document.GetGroup(group.Key);
                var replacements = group.Select(x => (Old: document.GetOption(owner, x.SourceOptionKey),
                    New: owner.Options.Single(o => o.Id == x.NewId))).ToArray();
                IReadOnlyList<string> names;
                if (owner.Type == "Single")
                {
                    if (replacements.Length != 1)
                        throw new InvalidOperationException("Multiple converted variants are ready. Choose the one you want in Penumbra.");
                    names = [replacements[0].New.Name];
                }
                else
                {
                    var selectedNames = current.FirstOrDefault(p => p.Key == owner.Name || p.Key == owner.StableKey).Value ?? [];
                    names = selectedNames.Where(n => !replacements.Any(r => n == r.Old.Name || n == r.Old.StableKey))
                        .Concat(replacements.Select(r => r.New.Name)).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
                }
                await penumbra.ApplyQuickSettingsAsync(snapshot.Actor.ActorIndex, snapshot.Actor.CollectionId, mod, owner.Name, names, token).ConfigureAwait(false);
                foreach (var pair in replacements)
                foreach (var redirect in document.GetOptionModelRedirects(owner.StableKey, pair.New.StableKey))
                    if (requests.Any(r => r.Model.Mod.Directory == mod.Directory &&
                        string.Equals(r.Model.Model.GamePath, redirect.GamePath, StringComparison.OrdinalIgnoreCase)))
                        expectedRedirects[redirect.GamePath] = document.ResolvePhysicalPath(redirect);
            }
        }
        var blocked = 0;
        foreach (var (gamePath, expected) in expectedRedirects)
        {
            var resolved = await penumbra.ResolveActorPathAsync(gamePath).ConfigureAwait(false);
            if (!Path.IsPathRooted(resolved) || !string.Equals(Path.GetFullPath(resolved), expected, StringComparison.OrdinalIgnoreCase)) blocked++;
        }
        await penumbra.RedrawActorAsync(snapshot.Actor.ActorIndex).ConfigureAwait(false);
        return (blocked == 0 ? $"Converted {requests.Count} outfit piece(s) to {display}. Original options preserved."
                : $"Created and selected {display} options. {blocked} model redirect(s) are still overridden by other active mods; check Penumbra priorities.")
            + (snapshot.UnresolvedModels > 0 ? $" {snapshot.UnresolvedModels} ambiguous redirects were left untouched." : "");
    }
}
