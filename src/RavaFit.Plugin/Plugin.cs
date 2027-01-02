using Dalamud.Game.Command;
using Dalamud.Interface.Windowing;
using Dalamud.IoC;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using RavaFit.Services;
using RavaFit.Core.Skeletons;
using RavaFit.Services.Animation;
using RavaFit.Windows;

namespace RavaFit;

public sealed class Plugin : IDalamudPlugin
{
    private const string CommandName = "/ravafit";

    [PluginService] internal static IDalamudPluginInterface PluginInterface { get; private set; } = null!;
    [PluginService] internal static ICommandManager CommandManager { get; private set; } = null!;
    [PluginService] internal static IPluginLog Log { get; private set; } = null!;
    [PluginService] internal static IFramework Framework { get; private set; } = null!;
    [PluginService] internal static IDataManager DataManager { get; private set; } = null!;
    [PluginService] internal static IObjectTable ObjectTable { get; private set; } = null!;
    [PluginService] internal static ISigScanner SigScanner { get; private set; } = null!;
    [PluginService] internal static ITextureProvider TextureProvider { get; private set; } = null!;

    internal Configuration Configuration { get; }
    internal WindowSystem WindowSystem { get; } = new("RavaFit");
    internal RavaFitAssetService Assets { get; }
    internal PenumbraService Penumbra { get; }
    internal BodyLibraryService Bodies { get; }
    internal SolverHostService Solver { get; }
    internal ModelBridgeService ModelBridge { get; }
    internal ConversionService Conversion { get; }
    internal QuickOutfitService QuickOutfit { get; }
    internal CustomiseModService Customise { get; }
    internal ModCleanupService Cleanup { get; }
    internal VanillaAssetService VanillaAssets { get; }
    internal ModelPreviewTextureService PreviewTextures { get; }
    internal CharacterRaceService CharacterRace { get; }
    internal AnimationSkeletonService AnimationSkeletons { get; }
    internal SkeletonLibrary Skeletons { get; }
    internal AnimationPortService AnimationPort { get; }

    private MainWindow MainWindow { get; }
    private volatile bool _disposed;

    public Plugin()
    {
        Configuration = PluginInterface.GetPluginConfig() as Configuration ?? new Configuration();
        var pluginRoot = PluginInterface.AssemblyLocation.DirectoryName
            ?? throw new InvalidOperationException("Dalamud did not provide the RavaFit plugin assembly directory.");
        var localRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RavaFit");
        var legacyUserBodies = Path.Combine(localRoot, "UserBodies");
        var userBodies = PluginInterface.ConfigDirectory.FullName;

        // Runtime and body assets are installed separately from GitHub.
        Assets = new RavaFitAssetService(localRoot, Log);
        Assets.ApplyInstalledState(Configuration);
        Assets.ActivationReady += OnAssetActivationReady;
        Configuration.Version = Math.Max(Configuration.Version, 3);

        // Keep developer runtime overrides outside the live plugin directory.
        if (!string.IsNullOrWhiteSpace(Configuration.DeveloperPythonPath) && IsWithinDirectory(Configuration.DeveloperPythonPath, pluginRoot))
        {
            Log.Warning("RavaFit cleared DeveloperPythonPath because it points inside the live plugin directory: {Path}", Configuration.DeveloperPythonPath);
            Configuration.DeveloperPythonPath = string.Empty;
        }

        TryMigrateLegacyUserBodies(legacyUserBodies, userBodies);

        Solver = new SolverHostService(Configuration, Log);
        Penumbra = new PenumbraService(PluginInterface, Framework, Log);
        Bodies = new BodyLibraryService(Configuration.BodyLibraryDirectory, userBodies, Solver, Log, Configuration.DisabledBodyKeys);
        Skeletons = new SkeletonLibrary(Path.Combine(userBodies, "Skeletons"));
        Skeletons.SetBuiltInDirectory(Assets.InstalledSkeletonDirectory);
        ModelBridge = new ModelBridgeService(Framework, DataManager, Penumbra, Skeletons, Log);
        Conversion = new ConversionService(Penumbra, DataManager, Solver, ModelBridge, Bodies, Log);
        QuickOutfit = new QuickOutfitService(Penumbra, Conversion, Bodies);
        Customise = new CustomiseModService(Penumbra, DataManager, Solver, ModelBridge, Bodies, Conversion, Log);
        Cleanup = new ModCleanupService(Penumbra, Log);
        VanillaAssets = new VanillaAssetService(DataManager, Penumbra);
        PreviewTextures = new ModelPreviewTextureService(DataManager, TextureProvider, Penumbra, Log);
        CharacterRace = new CharacterRaceService(ObjectTable);
        AnimationSkeletons = new AnimationSkeletonService(Framework, DataManager, ObjectTable, CharacterRace, Skeletons, Log);
        var animationRetargeter = new AnimationPapRetargeter(Framework, Log, SigScanner);
        AnimationPort = new AnimationPortService(Penumbra, AnimationSkeletons, animationRetargeter, Log);

        Bodies.Refresh();
        Penumbra.Refresh();
        _ = Solver.ProbeAsync();
        _ = ModelBridge.ProbeAsync();

        MainWindow = new MainWindow(this);
        WindowSystem.AddWindow(MainWindow);

        CommandManager.AddHandler(CommandName, new CommandInfo((_, _) => MainWindow.Toggle())
        {
            HelpMessage = "Open RavaFit.",
        });
        PluginInterface.UiBuilder.Draw += WindowSystem.Draw;
        PluginInterface.UiBuilder.OpenMainUi += ToggleMainUi;
        PluginInterface.UiBuilder.OpenConfigUi += ToggleMainUi;
        PluginInterface.SavePluginConfig(Configuration);
        Assets.StartMonitoring();
    }

    private async Task OnAssetActivationReady(RavaFitAssetActivation activation, CancellationToken cancellationToken)
    {
        var oldRuntime = Configuration.RuntimeDirectory;
        var oldRevision = Configuration.RuntimeProductionRevision;
        var oldBodies = Configuration.BodyLibraryDirectory;
        var oldSkeletons = Assets.InstalledSkeletonDirectory;
        var oldWorkerReady = Solver.Ready && Solver.ConversionReady;
        var changed = false;
        try
        {
            if (activation.RestartWorker)
            {
                var applied = await Framework.RunOnFrameworkThread(() =>
                {
                    if (_disposed || cancellationToken.IsCancellationRequested) return false;
                    changed = true;
                    Configuration.RuntimeDirectory = activation.RuntimeDirectory;
                    Configuration.RuntimeProductionRevision = activation.RuntimeProductionRevision;
                    return true;
                }).WaitAsync(cancellationToken).ConfigureAwait(false);
                if (!applied) throw new OperationCanceledException(cancellationToken);
                // The previous body catalogue and selection remain active
                // until the candidate worker actually reports ready.
                await Solver.RestartAsync(cancellationToken).ConfigureAwait(false);
                cancellationToken.ThrowIfCancellationRequested();
                if (!Solver.Ready || !Solver.ConversionReady)
                    throw new InvalidOperationException("The downloaded solver worker could not activate: " + Solver.LastError);
            }

            var committed = await Framework.RunOnFrameworkThread(() =>
            {
                if (_disposed || cancellationToken.IsCancellationRequested) return false;
                changed = true;
                Configuration.BodyLibraryDirectory = activation.BodyLibraryDirectory;
                Bodies.SetDirectory(activation.BodyLibraryDirectory);
                Skeletons.SetBuiltInDirectory(activation.SkeletonDirectory);
                Conversion.InvalidateCoverageCache();
                PluginInterface.SavePluginConfig(Configuration);
                MainWindow.OnAssetsActivated();
                return true;
            }).WaitAsync(cancellationToken).ConfigureAwait(false);
            if (!committed) throw new OperationCanceledException(cancellationToken);

            Log.Information("RavaFit activated GitHub assets. Runtime={RuntimeVersion}, Bodies={BodiesVersion}, Skeletons={Count}",
                activation.RuntimeVersion, activation.BodiesVersion, Skeletons.BuiltInCount);
        }
        catch
        {
            // A cancelled installation (except plugin disposal) must also
            // restore the former live worker and catalogue. Do not reuse the
            // cancelled installation token for the rollback.
            if (changed && !_disposed)
            {
                try
                {
                    var restored = await Framework.RunOnFrameworkThread(() =>
                    {
                        if (_disposed) return false;
                        Configuration.RuntimeDirectory = oldRuntime;
                        Configuration.RuntimeProductionRevision = oldRevision;
                        Configuration.BodyLibraryDirectory = oldBodies;
                        Bodies.SetDirectory(oldBodies);
                        Skeletons.SetBuiltInDirectory(oldSkeletons);
                        Conversion.InvalidateCoverageCache();
                        PluginInterface.SavePluginConfig(Configuration);
                        MainWindow.OnAssetsActivated();
                        return true;
                    }).ConfigureAwait(false);
                    if (restored && activation.RestartWorker && !_disposed)
                    {
                        await Solver.RestartAsync().ConfigureAwait(false);
                        if (oldWorkerReady && (!Solver.Ready || !Solver.ConversionReady))
                            Log.Error("RavaFit restored the previous configuration but its solver worker is unavailable: {Error}", Solver.LastError);
                    }
                }
                catch (Exception restoreError)
                {
                    Log.Error(restoreError, "RavaFit could not completely restore the previous asset activation.");
                }
            }
            throw;
        }
    }

    public void Dispose()
    {
        _disposed = true;
        PluginInterface.UiBuilder.Draw -= WindowSystem.Draw;
        PluginInterface.UiBuilder.OpenMainUi -= ToggleMainUi;
        PluginInterface.UiBuilder.OpenConfigUi -= ToggleMainUi;
        CommandManager.RemoveHandler(CommandName);
        Assets.ActivationReady -= OnAssetActivationReady;
        Assets.Dispose();
        Solver.Dispose();
        WindowSystem.RemoveAllWindows();
        MainWindow.Dispose();
        ModelBridge.Dispose();
        Penumbra.Dispose();
    }

    private static void TryMigrateLegacyUserBodies(string legacyDirectory, string configDirectory)
    {
        try
        {
            var legacyPath = Path.Combine(legacyDirectory, "UserBodies.rbody");
            var configPath = Path.Combine(configDirectory, "UserBodies.rbody");
            if (!File.Exists(legacyPath) || File.Exists(configPath))
                return;

            Directory.CreateDirectory(configDirectory);
            File.Copy(legacyPath, configPath, overwrite: false);
            Log.Information("RavaFit migrated the custom body catalogue into Dalamud PluginConfigs: {Path}", configPath);
        }
        catch (Exception ex)
        {
            Log.Warning(ex, "RavaFit could not migrate the legacy custom body catalogue into Dalamud PluginConfigs. The old catalogue was left untouched.");
        }
    }

    private static bool IsWithinDirectory(string candidate, string directory)
    {
        try
        {
            var root = Path.GetFullPath(directory).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
            var path = Path.GetFullPath(candidate);
            return path.StartsWith(root, StringComparison.OrdinalIgnoreCase);
        }
        catch { return false; }
    }

    internal bool AssetUpdateSafe
        => !Conversion.Busy && !Customise.Busy && !Cleanup.Busy && !AnimationPort.Busy && !MainWindow.AssetDependentOperationInProgress;

    internal void SaveConfiguration() => PluginInterface.SavePluginConfig(Configuration);
    internal void ToggleMainUi() => MainWindow.Toggle();
}
