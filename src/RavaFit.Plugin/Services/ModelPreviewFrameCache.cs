using Dalamud.Interface.Textures;
using Dalamud.Interface.Textures.TextureWraps;
using Dalamud.Plugin.Services;
using RavaFit.Core.Preview;

namespace RavaFit.Services;

/// <summary>Keep one raster task and one UI texture; redraw only when the preview inputs change.</summary>
internal sealed class ModelPreviewFrameCache : IDisposable
{
    internal sealed record Key(int Revision, PreviewCamera Camera, PreviewMode Mode, int Width, int Height,
        string Selection, int Hovered, bool Dim, bool OnlySelected);

    private Key? _rendered;
    private Key? _pendingKey;
    private Task<(PreviewFrame? Frame, string? Error)>? _pending;
    private CancellationTokenSource? _cancellation;
    private IDalamudTextureWrap? _texture;
    public string? Error { get; private set; }
    public bool Busy => _pending is not null;

    public IDalamudTextureWrap? Get(ITextureProvider textures, Key key, IReadOnlyList<PreviewMesh> meshes,
        IReadOnlyDictionary<int, PreviewMaterial> materials, IReadOnlySet<int> selected)
    {
        if (_pending is { IsCompleted: false } && _pendingKey is { } pending &&
            (pending.Revision != key.Revision || key.Width < pending.Width * .8f))
            _cancellation?.Cancel();
        if (_pending is { IsCompleted: true } finished)
        {
            var result = finished.GetAwaiter().GetResult();
            _pending = null;
            var finishedKey = _pendingKey;
            _pendingKey = null;
            _cancellation?.Dispose(); _cancellation = null;
            if (finishedKey?.Revision == key.Revision)
            {
                // Camera can move during a render. Keep completed images as a live
                // preview, then launch the latest request; never upload another model.
                _rendered = finishedKey;
                Error = result.Error;
                if (result.Frame is { } frame)
                {
                    try
                    {
                        var next = textures.CreateFromRaw(RawImageSpecification.Bgra32(frame.Width, frame.Height), frame.Bgra, "RavaFit model preview");
                        _texture?.Dispose();
                        _texture = next;
                    }
                    catch (Exception ex) { Error = ex.Message; }
                }
            }
        }
        if (_pending is null && _rendered != key)
        {
            _pendingKey = key;
            _cancellation = new CancellationTokenSource();
            var token = _cancellation.Token;
            // All arrays/materials are immutable for this model. Snapshot the
            // mutable selection before dispatching raster work off the UI thread.
            var selection = selected.ToHashSet();
            _pending = Task.Run(() =>
            {
                try
                {
                    return (ModelPreviewRenderer.Render(meshes, materials, key.Camera, key.Mode, selection,
                        key.Hovered, key.Dim, key.OnlySelected, key.Width, key.Height, token), (string?)null);
                }
                catch (OperationCanceledException) { return ((PreviewFrame?)null, (string?)null); }
                catch (Exception ex) { return ((PreviewFrame?)null, ex.Message); }
            });
        }
        return _texture;
    }

    public void Reset()
    {
        _cancellation?.Cancel();
        _cancellation?.Dispose();
        _cancellation = null;
        _pending = null; _pendingKey = null; _rendered = null;
        _texture?.Dispose(); _texture = null;
        Error = null;
    }

    public void Dispose() => Reset();
}
