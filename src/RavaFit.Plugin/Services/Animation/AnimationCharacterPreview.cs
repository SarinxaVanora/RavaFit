using System.Numerics;
using System.Text;
using FFXIVClientStructs.FFXIV.Client.Game.Character;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using FFXIVClientStructs.FFXIV.Shader;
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
        Vector3 Centre, float Radius, string Description, string Report, bool Incomplete);
    private sealed record RenderKey(int Revision, PreviewCamera Camera, int Width, int Height);
    private sealed record StudioRender(PreviewFrame Frame, StudioBone[] Bones);
    private sealed record NativeModel(int Slot,string Actual,string? GamePath,PreviewNativeVisibility Visibility,
        Dictionary<string,PreviewNativeMaterial> Materials,string[] Skeletons)
    {
        public string Identity => PreviewNativeVisibility.Identity(Actual);
        public string Signature => $"{Slot}:{Identity}:{Visibility.Mask:X8}:{Visibility.ShapeMask:X8}:"+
            string.Join('|',Skeletons)+":"+string.Join('|',Materials.OrderBy(x=>x.Key).Select(x=>$"{x.Key}={x.Value.Path}:{x.Value.Shader}:"+
                string.Join(';',x.Value.Textures.OrderBy(t=>t.Key).Select(t=>$"{t.Key}={t.Value}"))));
    }
    private sealed record NativeCharacter(NativeModel[] Models,PreviewAppearance? Appearance);
    private readonly Plugin _plugin;
    private CancellationTokenSource _lifetime = new();
    private Task<Snapshot>? _preparing;
    private Snapshot? _snapshot;
    private Task<StudioRender>? _rendering;
    private StudioBone[] _displayedBones=[];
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
        var native = await Plugin.Framework.RunOnFrameworkThread(() => CaptureNativeCharacter(actor.Index)).WaitAsync(token).ConfigureAwait(false);
        return await Task.Run(async () =>
        {
            var context = PreviewResourceContext.FromActorResources(captured.Resources);
            var models = new List<AnimatedPreviewModel>();
            var materials = new Dictionary<int, PreviewMaterial>();
            var failures = 0; var count = 0; var report=new StringBuilder();
            var root = Path.Combine(Path.GetTempPath(), "RavaFit-preview-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                // Penumbra's resource dictionary can contain aliased/retained resources.
                // Select only native instances in the actor's actual human draw-model slots.
                // Each instance supplies its own enabled attributes and shape keys.
                var reported=captured.Resources.Select(pair=>(Actual:pair.Key, Identity:PreviewNativeVisibility.Identity(pair.Key),
                    Game:pair.Value.Select(PreviewResourceContext.Normalize).Where(IsCharacterModel)
                        .OrderByDescending(p=>p.Contains("c"+actor.Race.Code,StringComparison.OrdinalIgnoreCase))
                        .ThenBy(p=>p,StringComparer.Ordinal).FirstOrDefault())).Where(x=>x.Game is not null).ToArray();
                var visible=native.Models.Select(m=>(Native:m,Report:reported.FirstOrDefault(r=>r.Identity==m.Identity)))
                    // Native model handles are authoritative even when IPC cannot reverse-resolve a game alias.
                    // Shared exact native resource + identical masks/material/rig draws the same geometry once.
                    .DistinctBy(x=>x.Native.Signature[(x.Native.Signature.IndexOf(':')+1)..],StringComparer.OrdinalIgnoreCase).ToArray();
                foreach (var model in visible)
                {
                    token.ThrowIfCancellationRequested();
                    var stem = Path.Combine(root, "model-" + count++);
                    try
                    {
                        var actual=model.Native.Actual;
                        var path = model.Native.GamePath ?? model.Report.Game ?? (IsCharacterModel(actual)?actual:Path.GetFileName(actual));
                        report.AppendLine($"Slot {model.Native.Slot}: {path}; loaded {Path.GetFileName(actual)}; attributes {model.Native.Visibility.Mask:X8}; shapes {model.Native.Visibility.ShapeMask:X8}");
                        report.AppendLine($"  Native skeletons: {string.Join(", ",model.Native.Skeletons.Select(Path.GetFileName))}");
                        if(model.Report.Game is null) report.AppendLine("  Native handle used directly; no IPC model alias.");
                        var mdl = stem + ".mdl"; var glb = stem + ".glb";
                        if (Path.IsPathRooted(actual) && File.Exists(actual)) File.Copy(actual, mdl);
                        else
                        {
                            var raw = Plugin.DataManager.GetFile(actual)?.Data ?? throw new FileNotFoundException("Loaded model unavailable.");
                            await File.WriteAllBytesAsync(mdl, raw, token).ConfigureAwait(false);
                        }
                        var actorPath = CharacterRaceCatalog.RewriteHumanRaceCode(path, actor.Race.Code);
                        var baseRequest = new ModelExportRequest(actorPath, mdl, glb);
                        // Use exactly the model's actual active native skeleton handles. The previous
                        // resource-wide collection lookup omitted face/hair rigs or could add unrelated rigs.
                        static string Pin(string p) => Path.IsPathRooted(p)?p:RavaFit.Core.Skeletons.SkeletonLibrary.VanillaPathPrefix+p;
                        IReadOnlyList<string> rig=model.Native.Skeletons.Select(Pin).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
                        if(rig.Count==0)
                        {
                            report.AppendLine("  Native rig unavailable; using resolved actor base and reported supplemental rigs.");
                            if(!IsCharacterModel(path)) throw new InvalidDataException("Native model has no available rig or game path.");
                            rig=await Plugin.Framework.RunOnFrameworkThread(()=>_plugin.ModelBridge.ResolveSkeletonPaths(baseRequest)).WaitAsync(token).ConfigureAwait(false);
                            var extra=captured.Resources.Where(p=>p.Value.Any(v=>PreviewResourceContext.Normalize(v).Contains("/skeleton/") &&
                                v.EndsWith(".sklb",StringComparison.OrdinalIgnoreCase) && !PreviewResourceContext.Normalize(v).Contains("/skeleton/base/")))
                                .Select(p=>Pin(PreviewNativeVisibility.HandlePath(p.Key)));
                            rig=rig.Concat(extra).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
                        }
                        await _plugin.ModelBridge.ExportAsync(baseRequest with { SkeletonPathsOverride = rig }, token).ConfigureAwait(false);
                        var parsed = AnimatedPreviewModel.Read(await File.ReadAllBytesAsync(glb, token).ConfigureAwait(false),
                            models.Sum(x => x.PartCount),model.Native.Visibility);
                        if (parsed.PartCount == 0) continue; // certified entirely hidden mesh
                        var loaded = _plugin.PreviewTextures.LoadActorMaterials(context, path, parsed.MaterialNames, token,
                            model.Native.Materials,native.Appearance);
                        foreach (var entry in loaded) materials.Add(entry.Key, entry.Value);
                        foreach(var mesh in parsed.RestMeshes)
                        {
                            loaded.TryGetValue(mesh.PartIndex,out var mat);
                            report.AppendLine($"  Part {mesh.PartIndex}: {mesh.Positions.Length} vertices, {mesh.Indices.Length/3} faces; {mat?.Name}; shader {mat?.NativeShader??mat?.Definition?.Shader??"unknown"}; {(mat?.AuxiliaryRenderPass==true?"excluded auxiliary pass":mat?.IsResolved==true?"resolved":"approximate")}; {mat?.Warning}");
                        }
                        models.Add(parsed);
                    }
                    catch (OperationCanceledException) { throw; }
                    catch (Exception ex)
                    {
                        failures++;
                        report.AppendLine($"  Unavailable: {ex.GetType().Name}; see Dalamud log for exact reason.");
                        Plugin.Log.Debug(ex, "Animation preview could not export loaded character model slot {Slot}.",model.Native.Slot);
                    }
                }
                if (models.Count == 0) throw new InvalidOperationException("Could not display your character's loaded models. Try refreshing.");
                // Confirm character and outfit haven't changed during export. Never display stale clothing
                // as if it were the current actor.
                var current = await _plugin.Penumbra.CaptureActorResourcesAsync(actor.Index, token).WaitAsync(token).ConfigureAwait(false);
                var nativeNow=await Plugin.Framework.RunOnFrameworkThread(()=>CaptureNativeCharacter(actor.Index)).WaitAsync(token).ConfigureAwait(false);
                if (current.CollectionId != captured.CollectionId || !native.Models.Select(m=>m.Signature).SequenceEqual(nativeNow.Models.Select(m=>m.Signature)) ||
                    !current.Resources.Where(p => p.Value.Any(IsCharacterModel)).Select(p => p.Key).ToHashSet(StringComparer.OrdinalIgnoreCase)
                    .SetEquals(captured.Resources.Where(p => p.Value.Any(IsCharacterModel)).Select(p => p.Key)))
                    throw new InvalidOperationException("Your character's outfit changed. Refresh the preview.");
                var min = new Vector3(float.PositiveInfinity); var max = new Vector3(float.NegativeInfinity);
                foreach (var mesh in models.SelectMany(x => x.RestMeshes))
                    if(!materials.TryGetValue(mesh.PartIndex,out var m)||!m.AuxiliaryRenderPass)
                        foreach (var p in mesh.Positions) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
                if(!float.IsFinite(min.X)||!float.IsFinite(max.X)) throw new InvalidOperationException("No visible character surfaces could be displayed.");
                var notice = failures > 0 ? $"Your character and outfit · {failures} model(s) unavailable" : "Your character and outfit";
                var unresolved = materials.Values.Count(m=>!m.AuxiliaryRenderPass&&!m.IsResolved);
                if (unresolved>0)notice+=$" · {unresolved} material(s) approximated";
                notice += " · active model visibility · approximate lighting/dyes/effects";
                Plugin.Log.Debug("Animation character preview: {Slots} live slots, {Models} rendered models, {HiddenOrOmitted} other slots, {Materials} unresolved materials.",
                    native.Models.Length,models.Count,native.Models.Length-models.Count,unresolved);
                var details=report.ToString();
                Plugin.Log.Debug("Animation preview model report:\n{Report}",details);
                return new Snapshot(models.ToArray(), materials, (min + max) / 2, Math.Max(.001f, (max - min).Length() / 2), notice,details,failures>0||unresolved>0);
            }
            finally { try { Directory.Delete(root, true); } catch { } }
        }, token).ConfigureAwait(false);
    }

    private static unsafe NativeCharacter CaptureNativeCharacter(ushort actorIndex)
    {
        var player=Plugin.ObjectTable.LocalPlayer;
        if(player is null || player.Address==nint.Zero || player.ObjectIndex!=actorIndex)
            throw new InvalidOperationException("Your character changed. Refresh the preview.");
        var actor=(Character*)player.Address;
        var draw=(CharacterBase*)actor->GameObject.DrawObject;
        if(draw==null || draw->GetModelType()!=CharacterBase.ModelType.Human || draw->SlotCount is <=0 or >64 || draw->Models==null)
            throw new InvalidOperationException("Your current character model is not loaded.");
        var result=new List<NativeModel>();
        for(int slot=0;slot<draw->SlotCount;slot++)
        {
            var m=draw->Models[slot];
            if(m==null || m->ModelResourceHandle==null)continue;
            var handle=m->ModelResourceHandle;
            var path=PreviewNativeVisibility.HandlePath(handle->FileName.ToString());
            if(!path.EndsWith(".mdl",StringComparison.OrdinalIgnoreCase))continue;
            var attrs=new Dictionary<string,int>(StringComparer.Ordinal);
            var shapes=new Dictionary<string,int>(StringComparer.Ordinal);
            if(handle->Attributes.Count is >=0 and <=32)
                foreach(var (name,index) in handle->Attributes)
                    if(index is >=0 and <32)attrs.TryAdd(Encoding.UTF8.GetString(name.AsSpan()),index);
            if(handle->Shapes.Count is >=0 and <=32)
                foreach(var (name,index) in handle->Shapes)
                    if(index is >=0 and <32)shapes.TryAdd(Encoding.UTF8.GetString(name.AsSpan()),index);
            var materials=new Dictionary<string,PreviewNativeMaterial>(StringComparer.OrdinalIgnoreCase);
            if(m->MaterialCount is >0 and <=128 && m->Materials!=null)
                for(int i=0;i<m->MaterialCount;i++)
                {
                    var mat=m->Materials[i];
                    if(mat==null || mat->MaterialResourceHandle==null)continue;
                    // Native material slot supplies exact loaded variant, not a guessed path or inactive mod option.
                    var name=Encoding.UTF8.GetString(handle->GetMaterialFileNameBySlot((uint)i).AsSpan());
                    var actual=PreviewNativeVisibility.HandlePath(mat->MaterialResourceHandle->FileName.ToString());
                    if(name.EndsWith(".mtrl",StringComparison.OrdinalIgnoreCase) && actual.EndsWith(".mtrl",StringComparison.OrdinalIgnoreCase))
                    {
                        var mh=mat->MaterialResourceHandle;
                        // Shader name from the material itself outranks the physical SHPK
                        // filename: a shader mod may rename the resource.
                        string? shader=mh->Strings!=null && mh->ShpkNameOffset<mh->TotalDataSize
                            ? Encoding.UTF8.GetString(mh->ShpkName.AsSpan()) : null;
                        if(string.IsNullOrEmpty(shader) && mh->ShaderPackageResourceHandle!=null)
                            shader=Path.GetFileName(PreviewNativeVisibility.HandlePath(mh->ShaderPackageResourceHandle->FileName.ToString()).Replace('\\','/'));
                        var textures=new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
                        if(mh->Textures!=null && mh->Strings!=null && mh->TextureCount<=64)
                            for(int t=0;t<mh->TextureCount;t++)
                            {
                                var th=mh->Textures[t].TextureResourceHandle;
                                if(th==null)continue;
                                var reference=Encoding.UTF8.GetString(mh->TexturePath(t).AsSpan());
                                var tex=PreviewNativeVisibility.HandlePath(th->FileName.ToString());
                                if(reference.EndsWith(".tex",StringComparison.OrdinalIgnoreCase) && tex.EndsWith(".tex",StringComparison.OrdinalIgnoreCase))
                                    textures.TryAdd(PreviewResourceContext.Normalize(reference),tex);
                            }
                        materials.TryAdd(PreviewResourceContext.Normalize(name),new(actual,shader,textures));
                    }
                }
            // Penumbra's official ResourceTree only uses native ResolveMdlPath for non-equipment
            // slots (EQDP-based equipment paths have different native rules). Use the same safe scope.
            string? gamePath=IsCharacterModel(path)?path:null;
            if(slot is >=10 and <16)
            {
                var resolved=draw->ResolveMdlPath((uint)slot);
                if(IsCharacterModel(resolved))gamePath=resolved;
            }
            var skeleton=m->Skeleton!=null?m->Skeleton:draw->Skeleton;
            var skeletons=new List<string>();
            if(skeleton!=null && skeleton->PartialSkeletonCount is >0 and <=32 && skeleton->SkeletonResourceHandles!=null)
                for(int r=0;r<skeleton->PartialSkeletonCount;r++)
                {
                    var sh=skeleton->SkeletonResourceHandles[r];
                    if(sh==null)continue;
                    var sp=PreviewNativeVisibility.HandlePath(sh->FileName.ToString());
                    if(sp.EndsWith(".sklb",StringComparison.OrdinalIgnoreCase))skeletons.Add(sp);
                }
            result.Add(new(slot,path,gamePath,new(attrs,m->EnabledAttributeIndexMask,shapes,m->EnabledShapeKeyIndexMask),materials,skeletons.Distinct(StringComparer.OrdinalIgnoreCase).ToArray()));
        }
        PreviewAppearance? appearance=null;
        var human=(Human*)draw;
        // TryGetBuffer reads only already available CPU-side shader data. Never map or write the game's GPU buffer.
        if(human->CustomizeParameterCBuffer!=null)
        {
            var values=human->CustomizeParameterCBuffer->TryGetBuffer<CustomizeParameter>();
            if(values.Length>0)
            {
                var v=values[0];
                var skin=new Vector3(v.SkinColor.X,v.SkinColor.Y,v.SkinColor.Z);
                var hair=new Vector3(v.MainColor.X,v.MainColor.Y,v.MainColor.Z);
                var highlight=new Vector3(v.MeshColor.X,v.MeshColor.Y,v.MeshColor.Z);
                static bool Valid(Vector3 x)=>float.IsFinite(x.X)&&float.IsFinite(x.Y)&&float.IsFinite(x.Z)&&
                    x.X>=0&&x.Y>=0&&x.Z>=0&&x.X<=4&&x.Y<=4&&x.Z<=4;
                if(Valid(skin)&&Valid(hair)&&Valid(highlight))appearance=new(skin,hair,highlight);
            }
        }
        return new(result.ToArray(),appearance);
    }

    private static bool IsCharacterModel(string path)
    {
        path = PreviewResourceContext.Normalize(path);
        return path.EndsWith(".mdl", StringComparison.Ordinal) &&
            (path.StartsWith("chara/human/") || path.StartsWith("chara/equipment/") || path.StartsWith("chara/accessory/"));
    }

    public void Draw(float height, IReadOnlyList<string> boneNames, IReadOnlyList<int> parentIndices,
        IReadOnlyList<Pose> referencePose, IReadOnlyList<Pose> sampledPose, int revision, bool playing = false, Func<StudioViewport,bool>? overlay = null)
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
            if (_snapshot is { } model)
            {
                ImGui.SameLine();
                if(ImGui.SmallButton(model.Incomplete?"Preview details *":"Preview details"))ImGui.SetClipboardText(model.Report);
                if(ImGui.IsItemHovered())ImGui.SetTooltip(model.Description+"\nClick to copy the model report for troubleshooting.");
            }
            else ImGui.TextWrapped(_error ?? "Loading your character's models…");
            var size = new Vector2(Math.Max(1, ImGui.GetContentRegionAvail().X), Math.Max(70, height));
            // A non-scrollable child owns wheel input when hovered. Dear ImGui only
            // forwards child wheel events to parents when NoScrollbar is NOT also set.
            ImGui.PushStyleVar(ImGuiStyleVar.WindowPadding, Vector2.Zero);
            ImGui.BeginChild("##character-viewport",size,false,ImGuiWindowFlags.NoScrollbar | ImGuiWindowFlags.NoScrollWithMouse);
            try
            {
            size=ImGui.GetContentRegionAvail();size=Vector2.Max(size,Vector2.One);
            ImGui.InvisibleButton("##character", size,ImGuiButtonFlags.MouseButtonLeft | ImGuiButtonFlags.MouseButtonRight | ImGuiButtonFlags.MouseButtonMiddle);
            var min = ImGui.GetItemRectMin(); var max = ImGui.GetItemRectMax(); var hovered = ImGui.IsItemHovered();
            var active=ImGui.IsItemActive();
            if(hovered||active) ImGuiP.SetItemUsingMouseWheel();
            var draw = ImGui.GetWindowDrawList();
            draw.AddRectFilled(min, max, 0xFF19171C, 6f);
            if (_snapshot is null) return;
            if(hovered && (Math.Abs(ImGui.GetIO().MouseWheel)>.001f || ImGui.IsMouseClicked(ImGuiMouseButton.Left) || ImGui.IsMouseClicked(ImGuiMouseButton.Right))) ImGui.SetWindowFocus();
            // Aspect-aware raster budget: the old longest-edge 512 cap reduced a wide
            // viewport to ~190 vertical pixels and stretched it to full height.
            // Keep a sensible actual character height while bounding playback CPU work.
            var scale=Math.Min(1f,Math.Min(playing?1600f/size.X:2048f/size.X,
                Math.Min(playing?720f/size.Y:1300f/size.Y,MathF.Sqrt((playing?400000f:1400000f)/(size.X*size.Y)))));
            if (_rendering is { IsCompleted: true } finished)
            {
                try
                {
                    var rendered = finished.GetAwaiter().GetResult();
                    var frame=rendered.Frame;
                    var next = Plugin.TextureProvider.CreateFromRaw(RawImageSpecification.Bgra32(frame.Width, frame.Height), frame.Bgra, "Animation character preview");
                    _texture?.Dispose(); _texture = next; _renderedKey = _pendingKey; _displayedBones=rendered.Bones;
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _error = ex.Message; }
                _rendering = null;
            }
            draw.PushClipRect(min, max, true);
            bool consumed=false;
            try
            {
                if (_texture != null)
                {
                    draw.AddImage(_texture.Handle, min, max);
                    if(overlay is not null && _renderedKey is { } displayed && _displayedBones.Length>0)
                        consumed=overlay(new StudioViewport(min,max,displayed.Camera,displayed.Width,displayed.Height,
                            _displayedBones,hovered,displayed.Revision));
                }
                else draw.AddText(min + new Vector2(8), 0xFFCCCCCC, _error ?? "Rendering animation…");
            }
            finally { draw.PopClipRect(); }
            // Left drag is owned by the edit handles when consumed; right drag always orbits.
            if(active && !consumed && (ImGui.IsMouseDragging(ImGuiMouseButton.Right) ||
                (overlay is null && ImGui.IsMouseDragging(ImGuiMouseButton.Left))))
            {
                var delta=ImGui.GetIO().MouseDelta;
                _yaw+=delta.X*.012f;_pitch=Math.Clamp(_pitch+delta.Y*.012f,-1.56f,1.56f);
            }
            if(active && !consumed && ImGui.IsMouseDragging(ImGuiMouseButton.Middle))_pan+=ImGui.GetIO().MouseDelta;
            if(hovered && !consumed && Math.Abs(ImGui.GetIO().MouseWheel)>.001f)
                _zoom=Math.Clamp(_zoom*MathF.Pow(1.12f,ImGui.GetIO().MouseWheel),.2f,8f);
            var camera=new PreviewCamera(_snapshot.Centre,_snapshot.Radius,_yaw,_pitch,_zoom,_pan*scale);
            var key=new RenderKey(revision,camera,Math.Max(1,(int)(size.X*scale)),Math.Max(1,(int)(size.Y*scale)));
            // Coalesce rapid seeks/playing into the most recent frame; overlay coordinates
            // follow the displayed texture and are never taken from the pending frame.
            if (_rendering is null && _renderedKey != key)
            {
                var modelSnapshot = _snapshot; var names = boneNames.ToArray();
                var rest = referencePose.ToArray(); var sampled = sampledPose.ToArray();
                var token = _lifetime.Token;
                _pendingKey = key;
                _rendering = Task.Run(() =>
                {
                    token.ThrowIfCancellationRequested();
                    var bones=new List<StudioBone>();
                    var meshes=modelSnapshot.Models.SelectMany(x=>x.Skin(names,rest,sampled,bones)).ToArray();
                    var frame=ModelPreviewRenderer.Render(meshes,modelSnapshot.Materials,camera,PreviewMode.Materials,
                        new HashSet<int>(),-1,false,false,key.Width,key.Height,token);
                    return new StudioRender(frame,bones.DistinctBy(b=>b.Name,StringComparer.Ordinal).ToArray());
                },token);
            }
            }
            finally { ImGui.EndChild(); ImGui.PopStyleVar(); }
        }
        finally { ImGui.PopID(); }
    }

    private void Reset()
    {
        _lifetime.Cancel(); _lifetime.Dispose(); _lifetime = new();
        _preparing = null; _rendering = null; _snapshot = null; _pendingKey = _renderedKey = null; _displayedBones=[];
        _texture?.Dispose(); _texture = null; _error = null;
    }
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true; Reset(); _lifetime.Dispose();
    }
}
