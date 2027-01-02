using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using Penumbra.Api.Enums;
using Penumbra.Api.IpcSubscribers;
using Penumbra.Api.Helpers;
using RavaFit.Core.Models;

namespace RavaFit.Services;

internal sealed class PenumbraService : IDisposable
{
    private readonly IPluginLog _log;
    private readonly IFramework _framework;
    private readonly ApiVersion _apiVersion;
    private readonly GetEnabledState _enabled;
    private readonly GetModList _getModList;
    private readonly GetModDirectory _getModDirectory;
    private readonly AddMod _addMod;
    private readonly ReloadMod _reloadMod;
    private readonly GetCollection _getCollection;
    private readonly GetCollectionForObject _getCollectionForObject;
    private readonly GetGameObjectResourcePaths _getGameObjectResources;
    private readonly TrySetModSettings _setModSettings;
    private readonly RedrawObject _redrawObject;
    private readonly GetCurrentModSettings _getCurrentModSettings;
    private readonly EventSubscriber _initialized;
    private readonly EventSubscriber _disposed;
    private readonly EventSubscriber<string, bool> _modDirectoryChanged;
    private readonly EventSubscriber<string> _modAdded;
    private readonly EventSubscriber<string> _modDeleted;
    private readonly EventSubscriber<string, string> _modMoved;
    private readonly Func<string, string> _resolvePlayerPath;
    private readonly CancellationTokenSource _disposeCts = new();
    private readonly CancellationToken _disposeToken;
    private readonly SemaphoreSlim _mutationGate = new(1, 1);
    private int _refreshRevision;
    private int _refreshWorkerRunning;

    private sealed record PenumbraSnapshot((int Breaking, int Features) Version, bool ModsEnabled, string ModDirectory, IReadOnlyList<(string Directory, string Name)> Mods);
    private sealed record PenumbraRefreshState((int Breaking, int Features) Version, bool ModsEnabled, string ModDirectoryRoot, IReadOnlyList<PenumbraModInfo> Mods);

    public PenumbraService(IDalamudPluginInterface pi, IFramework framework, IPluginLog log)
    {
        _log = log;
        _framework = framework;
        _disposeToken = _disposeCts.Token;
        _apiVersion = new ApiVersion(pi);
        _enabled = new GetEnabledState(pi);
        _getModList = new GetModList(pi);
        _getModDirectory = new GetModDirectory(pi);
        _addMod = new AddMod(pi);
        _reloadMod = new ReloadMod(pi);
        _getCollection = new GetCollection(pi);
        _getCollectionForObject = new GetCollectionForObject(pi);
        _getGameObjectResources = new GetGameObjectResourcePaths(pi);
        _setModSettings = new TrySetModSettings(pi);
        _redrawObject = new RedrawObject(pi);
        _getCurrentModSettings = new GetCurrentModSettings(pi);
        var resolvePlayerPath = pi.GetIpcSubscriber<string, string>("Penumbra.ResolvePlayerPath");
        _resolvePlayerPath = resolvePlayerPath.InvokeFunc;
        _initialized = Initialized.Subscriber(pi, QueueRefresh);
        _disposed = Disposed.Subscriber(pi, QueueRefresh);
        _modDirectoryChanged = ModDirectoryChanged.Subscriber(pi, (_, _) => QueueRefresh());
        _modAdded = ModAdded.Subscriber(pi, _ => QueueRefresh());
        _modDeleted = ModDeleted.Subscriber(pi, _ => QueueRefresh());
        _modMoved = ModMoved.Subscriber(pi, (_, _) => QueueRefresh());
    }

    public bool Available { get; private set; }
    public bool ModsEnabled { get; private set; }
    public (int Breaking, int Features)? Version { get; private set; }
    public string LastError { get; private set; } = string.Empty;
    public string ModDirectoryRoot { get; private set; } = string.Empty;
    public IReadOnlyList<PenumbraModInfo> Mods { get; private set; } = [];

    public void Refresh()
    {
        try
        {
            ApplyRefreshState(BuildRefreshState(CaptureSnapshot()));
        }
        catch (Exception ex)
        {
            ApplyRefreshFailure(ex);
        }
    }

    private PenumbraSnapshot CaptureSnapshot()
    {
        var version = _apiVersion.Invoke();
        var modsEnabled = _enabled.Invoke();
        var modDirectory = _getModDirectory.Invoke();
        if (string.IsNullOrWhiteSpace(modDirectory))
            throw new DirectoryNotFoundException("Penumbra did not provide its mod directory.");

        var mods = _getModList.Invoke().Select(pair => (pair.Key, pair.Value)).ToArray();
        return new PenumbraSnapshot(version, modsEnabled, modDirectory, mods);
    }

    private PenumbraRefreshState BuildRefreshState(PenumbraSnapshot snapshot)
    {
        var modDirectoryRoot = Path.GetFullPath(snapshot.ModDirectory);
        if (!Directory.Exists(modDirectoryRoot))
            throw new DirectoryNotFoundException($"Penumbra mod directory does not exist: {modDirectoryRoot}");

        var list = new List<PenumbraModInfo>(snapshot.Mods.Count);
        foreach (var (directory, name) in snapshot.Mods)
        {
            try
            {
                var modRoot = ResolvePhysicalModRoot(modDirectoryRoot, directory);
                if (!Directory.Exists(modRoot))
                {
                    _log.Debug("Penumbra listed {Mod} at {Directory}, but the physical directory does not exist: {ModRoot}", name, directory, modRoot);
                    continue;
                }

                list.Add(new PenumbraModInfo(directory, name, modRoot));
            }
            catch (Exception ex)
            {
                _log.Debug(ex, "Could not resolve physical Penumbra mod directory for {Directory}", directory);
            }
        }

        return new PenumbraRefreshState(snapshot.Version, snapshot.ModsEnabled, modDirectoryRoot, list.OrderBy(m => m.Name, StringComparer.OrdinalIgnoreCase).ToArray());
    }

    private void ApplyRefreshState(PenumbraRefreshState state)
    {
        Version = state.Version;
        ModsEnabled = state.ModsEnabled;
        Mods = state.Mods;
        ModDirectoryRoot = state.ModDirectoryRoot;
        Available = true;
        LastError = string.Empty;
    }

    private void ApplyRefreshFailure(Exception ex)
    {
        Available = false;
        ModsEnabled = false;
        Version = null;
        ModDirectoryRoot = string.Empty;
        Mods = [];
        LastError = ex.Message;
    }

    private void QueueRefresh()
    {
        Interlocked.Increment(ref _refreshRevision);
        EnsureRefreshWorker();
    }

    private void EnsureRefreshWorker()
    {
        if (_disposeToken.IsCancellationRequested || Interlocked.CompareExchange(ref _refreshWorkerRunning, 1, 0) != 0)
            return;
        _ = Task.Run(ProcessQueuedRefreshAsync);
    }

    private async Task ProcessQueuedRefreshAsync()
    {
        var processedRevision = -1;
        try
        {
            while (!_disposeToken.IsCancellationRequested)
            {
                var revision = Volatile.Read(ref _refreshRevision);
                await Task.Delay(120, _disposeToken).ConfigureAwait(false);
                if (revision != Volatile.Read(ref _refreshRevision))
                    continue;

                try
                {
                    // Penumbra IPC stays on the framework thread; filesystem validation/sorting does not.
                    var snapshot = await _framework.RunOnFrameworkThread(CaptureSnapshot).ConfigureAwait(false);
                    var state = await Task.Run(() => BuildRefreshState(snapshot), _disposeToken).ConfigureAwait(false);
                    await _framework.RunOnFrameworkThread(() =>
                    {
                        ApplyRefreshState(state);
                        return true;
                    }).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (_disposeToken.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    ApplyRefreshFailure(ex);
                    _log.Debug(ex, "Queued Penumbra mod-list refresh failed.");
                }

                processedRevision = revision;
                if (processedRevision == Volatile.Read(ref _refreshRevision))
                    break;
            }
        }
        catch (OperationCanceledException) when (_disposeToken.IsCancellationRequested)
        {
        }
        finally
        {
            Interlocked.Exchange(ref _refreshWorkerRunning, 0);
            if (!_disposeToken.IsCancellationRequested && processedRevision != Volatile.Read(ref _refreshRevision))
                EnsureRefreshWorker();
        }
    }

    public IReadOnlyDictionary<string, IReadOnlyCollection<string>>? GetCurrentOptionSettings(PenumbraModInfo mod, Guid? collectionOverride = null)
    {
        try
        {
            var collection = collectionOverride ?? _getCollection.Invoke(ApiCollectionType.Yourself)?.Id;
            if (collection is null || collection.Value == Guid.Empty)
                return null;

            var (ec, settings) = _getCurrentModSettings.Invoke(collection.Value, mod.Directory, mod.Name, false);
            if (ec != PenumbraApiEc.Success || settings is null)
            {
                _log.Debug("Could not read current Penumbra settings for {Mod}: {Error}", mod.Name, ec);
                return null;
            }

            var selected = settings.Value.Item3;
            return selected.ToDictionary(
                x => x.Key,
                x => (IReadOnlyCollection<string>)x.Value.ToArray(),
                StringComparer.OrdinalIgnoreCase);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Could not read current Penumbra option settings for {Mod}.", mod.Name);
            return null;
        }
    }

    internal sealed record ActorResourceSnapshot(ushort ActorIndex, Guid CollectionId, string CollectionName,
        Dictionary<string, HashSet<string>> Resources, IReadOnlyList<PenumbraModInfo> Mods);

    public Task<ActorResourceSnapshot> CaptureActorResourcesAsync(ushort actorIndex, CancellationToken token = default)
        => _framework.RunOnFrameworkThread(() =>
        {
            token.ThrowIfCancellationRequested();
            if (Plugin.ObjectTable.LocalPlayer?.ObjectIndex != actorIndex)
                throw new InvalidOperationException("Your character changed. Try again.");
            var collection = _getCollectionForObject.Invoke(actorIndex);
            if (!collection.ObjectValid || collection.EffectiveCollection.Id == Guid.Empty)
                throw new InvalidOperationException("No active Penumbra collection for your character.");
            var resources = _getGameObjectResources.Invoke(actorIndex).SingleOrDefault()
                ?? throw new InvalidOperationException("Penumbra could not read your visible outfit. Redraw your character and try again.");
            return new ActorResourceSnapshot(actorIndex, collection.EffectiveCollection.Id,
                collection.EffectiveCollection.Name, resources, Mods.ToArray());
        });

    public Task<IReadOnlyDictionary<string, IReadOnlyCollection<string>>?> GetActorModSettingsAsync(PenumbraModInfo mod,
        Guid collectionId) => _framework.RunOnFrameworkThread(() => GetCurrentOptionSettings(mod, collectionId));

    public Task<string> ResolveActorPathAsync(string gamePath)
        => _framework.RunOnFrameworkThread(() => ResolvePlayerPath(gamePath));

    public Task ApplyQuickSettingsAsync(ushort actorIndex, Guid collectionId, PenumbraModInfo mod,
        string groupName, IReadOnlyList<string> names, CancellationToken token = default)
        => _framework.RunOnFrameworkThread(() =>
        {
            token.ThrowIfCancellationRequested();
            if (Plugin.ObjectTable.LocalPlayer?.ObjectIndex != actorIndex)
                throw new InvalidOperationException("Your character changed. The new options were saved but not enabled.");
            var current = _getCollectionForObject.Invoke(actorIndex);
            if (!current.ObjectValid || current.EffectiveCollection.Id != collectionId)
                throw new InvalidOperationException("Your active Penumbra collection changed while converting. The generated options were saved but not enabled.");
            var result = _setModSettings.Invoke(collectionId, mod.Directory, groupName, names, mod.Name);
            if (result != PenumbraApiEc.Success && result != PenumbraApiEc.NothingChanged)
                throw new InvalidOperationException($"Penumbra could not enable the new option for {mod.Name}. It was saved, so you can select it manually.");
            var live = GetCurrentOptionSettings(mod, collectionId);
            var document = Core.Penumbra.PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            var group = document.GetGroup(groupName);
            var actual = live?.FirstOrDefault(p => string.Equals(p.Key, groupName, StringComparison.OrdinalIgnoreCase)
                || string.Equals(p.Key, group.StableKey, StringComparison.OrdinalIgnoreCase)).Value;
            var expected = names.Select(n => document.GetOption(group, n).StableKey).ToHashSet(StringComparer.OrdinalIgnoreCase);
            if (actual is null || !actual.Select(n => document.GetOption(group, n).StableKey).ToHashSet(StringComparer.OrdinalIgnoreCase).SetEquals(expected))
                throw new InvalidOperationException($"The new option for {mod.Name} was saved, but Penumbra did not confirm the selection. Check the option manually.");
        });

    public Task RedrawActorAsync(ushort actorIndex)
        => _framework.RunOnFrameworkThread(() => _redrawObject.Invoke(actorIndex, RedrawType.Redraw));

    public string ResolvePlayerPath(string gamePath)
    {
        try
        {
            return _resolvePlayerPath(gamePath);
        }
        catch (Exception ex)
        {
            _log.Debug(ex, "Penumbra ResolvePlayerPath failed for {GamePath}; using the game path.", gamePath);
            return gamePath;
        }
    }

    private bool AddModOnFrameworkThread(string directory, out string error)
    {
        try
        {
            var ec = _addMod.Invoke(directory);
            if (ec == PenumbraApiEc.Success)
            {
                error = string.Empty;
                return true;
            }
            error = $"Penumbra AddMod returned {ec}.";
            return false;
        }
        catch (Exception ex)
        {
            error = DescribeIpcFailure(ex);
            _log.Error(ex, "Penumbra add-mod failed for {ModDirectory}", directory);
            return false;
        }
    }

    public async Task<(bool Success, string Error)> AddModAsync(string directory, CancellationToken cancellationToken = default)
    {
        await _mutationGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await _framework.RunOnTick(() =>
            {
                var success = AddModOnFrameworkThread(directory, out var error);
                return (success, error);
            }, delayTicks: 2, cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            var error = DescribeIpcFailure(ex);
            _log.Error(ex, "Penumbra add-mod dispatch failed for {ModDirectory}", directory);
            return (false, error);
        }
        finally
        {
            _mutationGate.Release();
        }
    }

    private bool ReloadOnFrameworkThread(PenumbraModInfo mod, out string error)
    {
        try
        {
            var ec = _reloadMod.Invoke(mod.Directory, mod.Name);
            if (ec == PenumbraApiEc.Success)
            {
                error = string.Empty;
                return true;
            }
            error = $"Penumbra ReloadMod returned {ec}.";
            return false;
        }
        catch (Exception ex)
        {
            error = DescribeIpcFailure(ex);
            _log.Error(ex, "Penumbra reload failed for {Mod}", mod.Name);
            return false;
        }
    }

    public async Task<(bool Success, string Error)> ReloadAsync(PenumbraModInfo mod, CancellationToken cancellationToken = default)
    {
        await _mutationGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await _framework.RunOnTick(() =>
            {
                var success = ReloadOnFrameworkThread(mod, out var error);
                return (success, error);
            }, delayTicks: 2, cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            var error = DescribeIpcFailure(ex);
            _log.Error(ex, "Penumbra reload dispatch failed for {Mod}", mod.Name);
            return (false, error);
        }
        finally
        {
            _mutationGate.Release();
        }
    }

    public async Task RefreshAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            var snapshot = await _framework.RunOnFrameworkThread(CaptureSnapshot).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            var state = await Task.Run(() => BuildRefreshState(snapshot), cancellationToken).ConfigureAwait(false);
            await _framework.RunOnFrameworkThread(() =>
            {
                ApplyRefreshState(state);
                return true;
            }).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            ApplyRefreshFailure(ex);
            _log.Debug(ex, "Penumbra refresh failed.");
        }
    }

    private static string DescribeIpcFailure(Exception ex)
    {
        var current = ex;
        while (current.InnerException is not null) current = current.InnerException;
        return string.IsNullOrWhiteSpace(current.Message) ? ex.Message : current.Message;
    }

    private static string ResolvePhysicalModRoot(string modDirectoryRoot, string modDirectoryName)
    {
        if (string.IsNullOrWhiteSpace(modDirectoryName))
            throw new ArgumentException("Penumbra returned an empty mod directory name.", nameof(modDirectoryName));

        var root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(modDirectoryRoot));
        var candidate = Path.GetFullPath(Path.Combine(root, modDirectoryName));
        var relative = Path.GetRelativePath(root, candidate);
        if (relative == ".." || relative.StartsWith($"..{Path.DirectorySeparatorChar}", StringComparison.Ordinal) || Path.IsPathRooted(relative))
            throw new InvalidDataException($"Penumbra mod directory escaped the configured mod root: {modDirectoryName}");

        return candidate;
    }

    public void Dispose()
    {
        _disposeCts.Cancel();
        _initialized.Dispose();
        _disposed.Dispose();
        _modDirectoryChanged.Dispose();
        _modAdded.Dispose();
        _modDeleted.Dispose();
        _modMoved.Dispose();
        _disposeCts.Dispose();
    }
}
