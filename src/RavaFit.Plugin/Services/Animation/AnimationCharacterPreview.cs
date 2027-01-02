using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Textures;
using Dalamud.Interface.Textures.TextureWraps;
using RavaFit.Core.Models;
using RavaFit.Core.Preview;
using RavaFit.ModelBridge;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Services.Animation;

/// <summary>Read-only snapshot of the player's actual loaded character. No game actor animation or mod is changed.</summary>
internal sealed class AnimationCharacterPreview : IDisposable
{
    private sealed record Snapshot(AnimatedPreviewModel[] Models, Dictionary<int, PreviewMaterial> Materials,
        Vector3 Centre, float Radius, string Description);
    private sealed record RenderKey(int Revision, PreviewCamera Camera, int Width, int Height);
    private readonly Plugin _plugin;
    private CancellationTokenSource _lifetime = new();
    private Task<Snapshot>? _preparing;
    private Snapshot? _snapshot;
    private Task<PreviewFrame>? _rendering;
    private RenderKey? _renderedKey, _pendingKey;
    private IDalamudTextureWrap? _texture;
    private float _yaw, _pitch, _zoom = 1f;
    private Vector2 _pan;
    private string? _error;
    private bool _disposed;
    public AnimationCharacterPreview(Plugin plugin) => _plugin = plugin;

    public Task PrepareAsync(CancellationToken token = default)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(AnimationCharacterPreview));
        Reset();
        _preparing = PrepareLinkedAsync(token, _lifetime.Token);
        return _preparing;
    }

    private async Task<Snapshot> PrepareLinkedAsync(CancellationToken external, CancellationToken lifetime)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(external, lifetime);
        var token = linked.Token;
        var actor = await Plugin.Framework.RunOnFrameworkThread(() =>
        {
            var player = Plugin.ObjectTable.LocalPlayer ?? throw new InvalidOperationException("Log into your character first.");
            var race = _plugin.CharacterRace.Current ?? throw new InvalidOperationException("Could not identify your character.");
            return (Index: player.ObjectIndex, Race: race);
        }).WaitAsync(token).ConfigureAwait(false);
        var captured = await _plugin.Penumbra.CaptureActorResourcesAsync(actor.Index, token).WaitAsync(token).ConfigureAwait(false);
        return await Task.Run(async () =>
        {
            var context = PreviewResourceContext.FromActorResources(captured.Resources);
            var models = new List<AnimatedPreviewModel>();
            var materials = new Dictionary<int, PreviewMaterial>();
            var failures = 0; var count = 0;
            var root = Path.Combine(Path.GetTempPath(), "RavaFit-preview-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                // Only resources the game says are actually loaded. No guessed body/gear fallback.
                var visible = captured.Resources.Select(pair => (Actual: pair.Key,
                    Game: pair.Value.Select(PreviewResourceContext.Normalize)
                        .Where(IsCharacterModel)
                        .OrderByDescending(p => p.Contains("c" + actor.Race.Code, StringComparison.OrdinalIgnoreCase))
                        .ThenBy(p => p, StringComparer.Ordinal).FirstOrDefault()))
                    .Where(p => p.Game is not null).DistinctBy(p => p.Actual, StringComparer.OrdinalIgnoreCase).ToArray();
                foreach (var model in visible)
                {
                    token.ThrowIfCancellationRequested();
                    var stem = Path.Combine(root, "model-" + count++);
                    try
                    {
                        var path = model.Game!;
                        var mdl = stem + ".mdl"; var glb = stem + ".glb";
                        if (Path.IsPathRooted(model.Actual) && File.Exists(model.Actual)) File.Copy(model.Actual, mdl);
                        else
                        {
                            var raw = Plugin.DataManager.GetFile(model.Actual)?.Data ?? throw new FileNotFoundException("Loaded model unavailable.");
                            await File.WriteAllBytesAsync(mdl, raw, token).ConfigureAwait(false);
                        }
                        var actorPath = CharacterRaceCatalog.RewriteHumanRaceCode(path, actor.Race.Code);
                        // Resolve the actual current base rig and all game-reported supplemental rigs,
                        // never select a different compatible-but-inactive skeleton.
                        var baseRequest = new ModelExportRequest(actorPath, mdl, glb);
                        var rig = await Plugin.Framework.RunOnFrameworkThread(() =>
                            _plugin.ModelBridge.ResolveSkeletonPaths(baseRequest)).WaitAsync(token).ConfigureAwait(false);
                        var extra = captured.Resources.Select(pair => (Actual: pair.Key, Game: pair.Value.FirstOrDefault(p =>
                            p.EndsWith(".sklb", StringComparison.OrdinalIgnoreCase) &&
                            p.Replace('\\','/').Contains("/skeleton/", StringComparison.OrdinalIgnoreCase) &&
                            !p.Replace('\\','/').Contains("/skeleton/base/", StringComparison.OrdinalIgnoreCase))))
                            .Where(x => x.Game is not null)
                            .Select(x => Path.IsPathRooted(x.Actual) ? x.Actual : RavaFit.Core.Skeletons.SkeletonLibrary.VanillaPathPrefix + x.Actual);
                        rig = rig.Concat(extra).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
                        await _plugin.ModelBridge.ExportAsync(baseRequest with { SkeletonPathsOverride = rig }, token).ConfigureAwait(false);
                        var parsed = AnimatedPreviewModel.Read(await File.ReadAllBytesAsync(glb, token).ConfigureAwait(false),
                            models.Sum(x => x.PartCount));
                        if (parsed.PartCount == 0) { failures++; continue; }
                        var loaded = _plugin.PreviewTextures.LoadActorMaterials(context, path, parsed.MaterialNames, token);
                        foreach (var entry in loaded) materials.Add(entry.Key, entry.Value);
                        models.Add(parsed);
                    }
                    catch (OperationCanceledException) { throw; }
                    catch (Exception ex)
                    {
                        failures++;
                        Plugin.Log.Debug(ex, "Animation preview could not export a loaded character model.");
                    }
                }
                if (models.Count == 0) throw new InvalidOperationException("Could not display your character's loaded models. Try refreshing.");
                // Confirm character and outfit haven't changed during export. Never display stale clothing
                // as if it were the current actor.
                var current = await _plugin.Penumbra.CaptureActorResourcesAsync(actor.Index, token).WaitAsync(token).ConfigureAwait(false);
                if (current.CollectionId != captured.CollectionId ||
                    !current.Resources.Where(p => p.Value.Any(IsCharacterModel)).Select(p => p.Key).ToHashSet(StringComparer.OrdinalIgnoreCase)
                    .SetEquals(captured.Resources.Where(p => p.Value.Any(IsCharacterModel)).Select(p => p.Key)))
                    throw new InvalidOperationException("Your character's outfit changed. Refresh the preview.");
                var min = new Vector3(float.PositiveInfinity); var max = new Vector3(float.NegativeInfinity);
                foreach (var mesh in models.SelectMany(x => x.RestMeshes))
                    foreach (var p in mesh.Positions) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
                var notice = failures > 0 ? $"Your character and outfit · {failures} model(s) unavailable" : "Your character and outfit";
                notice += " · approximate materials; live dyes, effects and visibility masks may differ";
                return new Snapshot(models.ToArray(), materials, (min + max) / 2, Math.Max(.001f, (max - min).Length() / 2), notice);
            }
            finally { try { Directory.Delete(root, true); } catch { } }
        }, token).ConfigureAwait(false);
    }

    private static bool IsCharacterModel(string path)
    {
        path = PreviewResourceContext.Normalize(path);
        return path.EndsWith(".mdl", StringComparison.Ordinal) &&
            (path.StartsWith("chara/human/") || path.StartsWith("chara/equipment/") || path.StartsWith("chara/accessory/"));
    }

    public void Draw(float height, IReadOnlyList<string> boneNames, IReadOnlyList<int> parentIndices,
        IReadOnlyList<Pose> referencePose, IReadOnlyList<Pose> sampledPose, int revision, bool playing = false)
    {
        if (_disposed) return;
        ImGui.PushID("RavaFitAnimationCharacterPreview");
        try
        {
            if (_preparing is { IsCompleted: true } ready)
            {
                try { _snapshot = ready.GetAwaiter().GetResult(); }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _error = ex.Message; }
                _preparing = null;
            }
            if (_snapshot is null && _preparing is null && _error is null) _ = PrepareAsync();
            if (ImGui.SmallButton("Refresh character")) _ = PrepareAsync();
            ImGui.SameLine();
            if (ImGui.SmallButton("Reset view")) { _yaw = _pitch = 0; _zoom = 1; _pan = default; }
            if (_snapshot is { } model) ImGui.TextWrapped(model.Description);
            else ImGui.TextWrapped(_error ?? "Loading your character's models…");
            var size = new Vector2(Math.Max(1, ImGui.GetContentRegionAvail().X), Math.Max(70, height));
            ImGui.InvisibleButton("##character", size);
            var min = ImGui.GetItemRectMin(); var max = ImGui.GetItemRectMax(); var hovered = ImGui.IsItemHovered();
            if (ImGui.IsItemActive() && ImGui.IsMouseDragging(ImGuiMouseButton.Left))
            {
                var delta = ImGui.GetIO().MouseDelta;
                _yaw += delta.X * .012f; _pitch = Math.Clamp(_pitch + delta.Y * .012f, -1.56f, 1.56f);
            }
            if (hovered && ImGui.IsMouseDragging(ImGuiMouseButton.Middle)) _pan += ImGui.GetIO().MouseDelta;
            if (hovered && Math.Abs(ImGui.GetIO().MouseWheel) > .001f)
                _zoom = Math.Clamp(_zoom * MathF.Pow(1.12f, ImGui.GetIO().MouseWheel), .2f, 8f);
            var draw = ImGui.GetWindowDrawList();
            draw.AddRectFilled(min, max, 0xFF19171C, 6f);
            if (_snapshot is null) return;
            var scale = Math.Min(1f, (playing ? 512f : 1000f) / Math.Max(size.X, size.Y));
            var camera = new PreviewCamera(_snapshot.Centre, _snapshot.Radius, _yaw, _pitch, _zoom, _pan * scale);
            var key = new RenderKey(revision, camera, Math.Max(1,(int)(size.X*scale)), Math.Max(1,(int)(size.Y*scale)));
            if (_rendering is { IsCompleted: true } finished)
            {
                try
                {
                    var frame = finished.GetAwaiter().GetResult();
                    var next = Plugin.TextureProvider.CreateFromRaw(RawImageSpecification.Bgra32(frame.Width, frame.Height), frame.Bgra, "Animation character preview");
                    _texture?.Dispose(); _texture = next; _renderedKey = _pendingKey;
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _error = ex.Message; }
                _rendering = null;
            }
            // Coalesce rapid seeks/playing into the most recent frame. Let a completed
            // texture display immediately rather than cancelling in-flight work each tick.
            if (_rendering is null && _renderedKey != key)
            {
                var modelSnapshot = _snapshot; var names = boneNames.ToArray();
                var rest = referencePose.ToArray(); var sampled = sampledPose.ToArray();
                var token = _lifetime.Token;
                _pendingKey = key;
                _rendering = Task.Run(() =>
                {
                    token.ThrowIfCancellationRequested();
                    var meshes = modelSnapshot.Models.SelectMany(x => x.Skin(names, rest, sampled)).ToArray();
                    return ModelPreviewRenderer.Render(meshes, modelSnapshot.Materials, camera, PreviewMode.Materials,
                        new HashSet<int>(), -1, false, false, key.Width, key.Height, token);
                }, token);
            }
            draw.PushClipRect(min, max, true);
            if (_texture != null) draw.AddImage(_texture.Handle, min, max);
            else draw.AddText(min + new Vector2(8), 0xFFCCCCCC, _error ?? "Rendering animation…");
            draw.PopClipRect();
        }
        finally { ImGui.PopID(); }
    }

    private void Reset()
    {
        _lifetime.Cancel(); _lifetime.Dispose(); _lifetime = new();
        _preparing = null; _rendering = null; _snapshot = null; _pendingKey = _renderedKey = null;
        _texture?.Dispose(); _texture = null; _error = null;
    }
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true; Reset(); _lifetime.Dispose();
    }
}
