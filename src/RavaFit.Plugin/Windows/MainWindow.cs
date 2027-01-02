using System.Collections.Concurrent;
using System.Numerics;
using System.Text.Json.Nodes;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.ImGuiFileDialog;
using Dalamud.Interface.Textures.TextureWraps;
using Dalamud.Interface.Utility.Raii;
using Dalamud.Interface.Windowing;
using RavaFit.Core.Models;
using RavaFit.Core.Conversion;
using RavaFit.Core.Animation;
using RavaFit.Core.Skeletons;
using RavaFit.Core.Customise;
using RavaFit.Core.Preview;
using RavaFit.Core.Penumbra;
using RavaFit.Services;
using RavaFit.Services.Animation;

namespace RavaFit.Windows;

internal sealed partial class MainWindow : Window, IDisposable
{
    private enum MainTab
    {
        Convert,
        Customise,
        RaceSwap,
        AnimationPort,
        BodyCatalogue,
    }

    private enum CustomiseSubTab
    {
        Piercings,
        Visibility,
        SplitAccessory,
        RemoveOptions,
    }

    private enum AnimationSubTab
    {
        Port,
        Cleanup,
    }

    private enum VisibilityCreationMode
    {
        Separate,
        Combined,
    }

    private enum PreviewDisplayMode
    {
        Textured,
        Shaded,
        Flat,
        Wireframe,
    }

    private sealed record OutfitModelChoice(V4GroupInfo Group, V4OptionInfo Option, ModelRedirect Model, string Label)
    {
        public string Identity => $"{Group.StableKey}|{Option.StableKey}|{Model.GamePath}";
    }

    private sealed record BodyImportModelChoice(ModelRedirect Model, string Slot, string RaceCode, string PhysicalPath);
    private sealed record BodyImportChoice(V4GroupInfo Group, V4OptionInfo Option, IReadOnlyList<BodyImportModelChoice> Models, string Label)
    {
        public string Identity => $"{Group.StableKey}|{Option.StableKey}";
    }

    private sealed class OutfitRowState
    {
        public OutfitRowState(string slot) => Slot = slot;

        public string Slot { get; }
        public bool Enabled { get; set; }
        public OutfitModelChoice? Selection { get; set; }
        public BodyVariantInfo? Source { get; set; }
        public BodyVariantInfo? Target { get; set; }
        public GarmentCoverageResult? Analysis { get; set; }
        public bool Analysing { get; set; }
        public bool SourceUserOverride { get; set; }
        public bool SourceInferred { get; set; }
        public int SourceAutoPriority { get; set; }
        public int Revision { get; set; }
        public CancellationTokenSource? Cancellation { get; set; }
        public string Status { get; set; } = string.Empty;
    }

    private sealed class AccessoryOutfitRowState
    {
        public AccessoryOutfitRowState(string slot)
        {
            Slot = slot;
            Sources = BodySlots.All.ToDictionary(bodySlot => bodySlot, _ => (BodyVariantInfo?)null, StringComparer.OrdinalIgnoreCase);
            Targets = BodySlots.All.ToDictionary(bodySlot => bodySlot, _ => (BodyVariantInfo?)null, StringComparer.OrdinalIgnoreCase);
        }

        public string Slot { get; }
        public bool Enabled { get; set; }
        public OutfitModelChoice? Selection { get; set; }
        public GarmentCoverageResult? Analysis { get; set; }
        public bool Analysing { get; set; }
        public int Revision { get; set; }
        public CancellationTokenSource? Cancellation { get; set; }
        public string Status { get; set; } = string.Empty;
        public Dictionary<string, BodyVariantInfo?> Sources { get; }
        public Dictionary<string, BodyVariantInfo?> Targets { get; }
        public HashSet<string> SourceUserOverrides { get; } = new(StringComparer.OrdinalIgnoreCase);
    }

    private static readonly Vector4 SuccessColour = new(0.32f, 0.88f, 0.56f, 1f);
    private static readonly Vector4 WarningColour = new(0.96f, 0.67f, 0.30f, 1f);
    private static readonly Vector4 ErrorColour = new(1.00f, 0.38f, 0.38f, 1f);

    private readonly Plugin _plugin;
    private PenumbraModInfo? _selectedMod;
    private PenumbraV4Document? _document;
    private MainTab _currentTab = MainTab.Convert;
    private string _modFilter = string.Empty;
    private string _bodyFilter = string.Empty;
    private string _bodyFilterOwner = string.Empty;
    private string _uiMessage = string.Empty;
    private bool _uiMessageError;
    private readonly ConcurrentQueue<Action> _uiActions = new();
    private readonly Dictionary<string, OutfitRowState> _outfitRows = BodySlots.All.ToDictionary(slot => slot, slot => new OutfitRowState(slot), StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, OutfitRowState> _swapRows = BodySlots.All.ToDictionary(slot => slot, slot => new OutfitRowState(slot), StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, AccessoryOutfitRowState> _accessoryRows = AccessoryModelSlots.All.ToDictionary(slot => slot, slot => new AccessoryOutfitRowState(slot), StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, AccessoryOutfitRowState> _swapAccessoryRows = AccessoryModelSlots.All.ToDictionary(slot => slot, slot => new AccessoryOutfitRowState(slot), StringComparer.OrdinalIgnoreCase);
    private string? _swapTargetRaceOverride;
    private string? _animationSourceRaceOverride;
    private string? _animationTargetRaceOverride;
    private string _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
    private bool _animationSkirtPhysics;
    private bool _animationTailPhysics;
    private string? _animationPhysicsRigKey;
    private Task<(SecondaryMotionOptions Chains, string? Error)>? _animationPhysicsRigCheck;
    private bool _animationPhysicsRigCheckRequested;

    private string _animationSourceSkeletonId = AnimationSkeletonService.StandardChoiceId;
    private string _rigImportPath = string.Empty;
    private bool _rigImportBusy;
    private readonly FileDialogManager _rigFileDialog = new();
    private VanillaAnimationAsset? _animationTargetFamily;
    private string _animationTargetFamilyFilter = string.Empty;
    private string? _animationTargetChoicesKey;
    private AnimationReplacementChoices? _animationTargetChoices;
    private string? _animationTargetChoicesError;
    private CancellationTokenSource? _animationTargetChoicesCancellation;
    private readonly Dictionary<string, List<OutfitModelChoice>> _outfitChoices = BodySlots.All.ToDictionary(slot => slot, _ => new List<OutfitModelChoice>(), StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, List<OutfitModelChoice>> _accessoryChoices = AccessoryModelSlots.All.ToDictionary(slot => slot, _ => new List<OutfitModelChoice>(), StringComparer.OrdinalIgnoreCase);
    private string _selectionFilter = string.Empty;
    private PenumbraModInfo? _bodyImportMod;
    private PenumbraV4Document? _bodyImportDocument;
    private readonly List<BodyImportChoice> _bodyImportChoices = [];
    private BodyImportChoice? _bodyImportChoice;
    private string _bodyImportModFilter = string.Empty;
    private string _bodyImportChoiceFilter = string.Empty;
    private OutfitModelChoice? _customiseSelection;
    private BodyVariantInfo? _customisePiercingBody;
    private IReadOnlyList<BodyVariantInfo> _customisePiercingBodies = [];
    private bool _customisePiercingBodiesLoading;
    private string _customisePiercingBodiesKey = string.Empty;
    private IReadOnlyList<CustomiseModelPart> _customiseParts = [];
    private IReadOnlyList<PreviewMesh> _customisePreviewMeshes = [];
    private IReadOnlyDictionary<int, PreviewMaterial> _customiseMaterials = new Dictionary<int, PreviewMaterial>();
    private readonly ModelPreviewFrameCache _customiseFrame = new();
    private int _customisePreviewRevision;
    private CancellationTokenSource? _customisePreviewCts;
    private bool _customiseMaterialLoading;
    private Vector3 _customisePreviewMin = Vector3.Zero;
    private Vector3 _customisePreviewMax = Vector3.One;
    private readonly HashSet<int> _customiseSelectedParts = [];
    private readonly Dictionary<int, string> _customisePartToggleNames = [];
    private readonly Dictionary<int, int> _customisePartColourSlots = [];
    private int _customiseNextColourSlot;
    private int _customiseHoveredPart = -1;
    private float _customisePreviewYaw = 0.35f;
    private float _customisePreviewPitch = -0.08f;
    private float _customisePreviewZoom = 1f;
    private Vector2 _customisePreviewPan = Vector2.Zero;
    private Vector3? _customisePreviewFocusCentre;
    private float? _customisePreviewFocusRadius;
    private bool _customisePreviewDimOthers;
    private bool _customisePreviewOnlySelected;
    private PreviewDisplayMode _customisePreviewMode = PreviewDisplayMode.Textured;
    private string _customiseFilter = string.Empty;
    private string _customisePiercingFilter = string.Empty;
    private string _customiseCombinedToggleName = string.Empty;
    private AccessorySplitTarget? _customiseAccessoryTarget;
    private IReadOnlyList<AccessorySplitTarget> _customiseAccessoryAssets = [];
    private CancellationTokenSource? _customiseAccessoryCts;
    private bool _customiseAccessoryTargetsLoading;
    private bool _customiseAccessoryTargetsLoaded;
    private string? _customiseAccessoryTargetsError;
    private string _customiseAccessoryFilter = string.Empty;
    private string _customiseAccessoryOptionName = string.Empty;
    private CustomiseSubTab _customiseSubTab = CustomiseSubTab.Piercings;
    private AnimationSubTab _animationSubTab = AnimationSubTab.Port;
    private VisibilityCreationMode _customiseVisibilityMode = VisibilityCreationMode.Separate;
    private IReadOnlyList<ModOptionCleanupCandidate> _cleanupCandidates = [];
    private readonly HashSet<string> _customiseCleanupSelected = [];
    private readonly HashSet<string> _animationCleanupSelected = [];
    private string _customiseCleanupFilter = string.Empty;
    private string _cleanupFamilyFilter = string.Empty;
    private string _cleanupVisibleSignature = string.Empty;
    private ModOptionCategory? _customiseCleanupCategory;
    private string _animationCleanupFilter = string.Empty;
    private bool _convertUseVanilla;
    private VanillaOutfitAsset? _vanillaOutfit;
    private IReadOnlyList<VanillaOutfitAsset> _vanillaOutfitAssets = [];
    private bool _vanillaOutfitLoading;
    private bool _vanillaOutfitLoadStarted;
    private string _vanillaOutfitFilter = string.Empty;
    private string? _vanillaOutfitRaceOverride;
    private bool _convertVanillaReady;
    private string _vanillaSourceDisplay = "Vanilla body (from XIV)";
    private VanillaAnimationAsset? _vanillaAnimation;
    private IReadOnlyList<VanillaAnimationAsset> _vanillaAnimationAssets = [];
    private string _vanillaAnimationFilter = string.Empty;
    private bool _vanillaAnimationLoading;
    private bool _vanillaAnimationLoadStarted;
    private bool _animationUseVanilla;
    private bool _customiseInspecting;
    private bool _customiseInspectionComplete;
    private string _bodyImportBodyName = string.Empty;
    private string _bodyImportVariantName = string.Empty;
    private bool _bodyImportBusy;
    private bool _quickOutfitBusy;
    private CancellationTokenSource? _quickOutfitCancellation;
    private bool _resetScrollNextFrame = true;
    private bool _resetScrollThisFrame;
    private double _conversionBusyStartedAt = -1d;

    internal bool AssetDependentOperationInProgress => _bodyImportBusy || _rigImportBusy || _quickOutfitBusy
        || _customiseInspecting || _customisePiercingBodiesLoading
        || _outfitRows.Values.Concat(_swapRows.Values).Any(row => row.Analysing)
        || _accessoryRows.Values.Concat(_swapAccessoryRows.Values).Any(row => row.Analysing);

    public MainWindow(Plugin plugin)
        : base("RavaFit##MainWindow")
    {
        _plugin = plugin;
        SizeConstraints = new WindowSizeConstraints
        {
            MinimumSize = new Vector2(420, 300),
            MaximumSize = new Vector2(float.MaxValue, float.MaxValue),
        };
    }

    public void Dispose()
    {
        _quickOutfitCancellation?.Cancel();
        _rigFileDialog.Reset();
        CancelAnimationTargetChoices();
        ResetCustomisePreviewData();
        _customiseFrame.Dispose();
        foreach (var row in _outfitRows.Values.Concat(_swapRows.Values))
        {
            row.Cancellation?.Cancel(); row.Cancellation?.Dispose(); row.Cancellation = null;
        }
        foreach (var row in _accessoryRows.Values.Concat(_swapAccessoryRows.Values))
        {
            row.Cancellation?.Cancel(); row.Cancellation?.Dispose(); row.Cancellation = null;
        }
    }

    public override void Draw()
    {
        while (_uiActions.TryDequeue(out var uiAction))
            uiAction();

        // An asset check does not block ordinary operations. During actual
        // installation, don't launch fresh analysis/preview work.
        if (!_plugin.Assets.GetStatus().Busy)
        {
            ReconcileSelectedPenumbraMod();
            if (_plugin.Solver.Ready) RefreshBodyAnalyses(_currentTab);
        }
        _resetScrollThisFrame = _resetScrollNextFrame;
        _resetScrollNextFrame = false;
        if (_plugin.Conversion.Busy)
        {
            if (_conversionBusyStartedAt < 0d) _conversionBusyStartedAt = ImGui.GetTime();
        }
        else
        {
            _conversionBusyStartedAt = -1d;
        }

        using var chrome = RavaFitUiChrome.BeginScope();
        // Keep navigation pinned on ordinary windows. On very small/high-DPI
        // windows it joins the scrollable page rather than consuming the viewport.
        var pinnedNavigation = ImGui.GetContentRegionAvail().Y >= 430f * ImGuiHelpers.GlobalScale
            && ImGui.GetContentRegionAvail().X >= 480f * ImGuiHelpers.GlobalScale;
        if (pinnedNavigation)
        {
            DrawHeader();
            using (ImRaii.Disabled(_quickOutfitBusy)) DrawNavigation();
        }
        if (ImGui.BeginChild("##RavaFitMainContent", new Vector2(0f, 0f), false, ImGuiWindowFlags.None))
        {
            if (_resetScrollThisFrame) ImGui.SetScrollY(0f);
            if (!pinnedNavigation)
            {
                DrawHeader();
                using (ImRaii.Disabled(_quickOutfitBusy)) DrawNavigation();
            }
            DrawAssetPanel();
            if (!_plugin.Assets.GetStatus().Busy) switch (_currentTab)
            {
                case MainTab.Convert:
                    DrawConvertTab();
                    break;
                case MainTab.Customise:
                    DrawCustomiseTab();
                    break;
                case MainTab.RaceSwap:
                    DrawRaceSwapTab();
                    break;
                case MainTab.AnimationPort:
                    DrawAnimationPortTab();
                    break;
                case MainTab.BodyCatalogue:
                    DrawBodyCatalogueTab();
                    break;
            }
        }
        ImGui.EndChild();
        _rigFileDialog.Draw();
    }

    private void RequestScrollTop() => _resetScrollNextFrame = true;

    private void ActivateMainTab(MainTab tab)
    {
        if (_currentTab == tab) return;
        _currentTab = tab;
        RequestScrollTop();
        if (!_plugin.Assets.GetStatus().Busy && _plugin.Solver.Ready) RefreshBodyAnalyses(tab);
    }

    private void ActivateCustomiseSubTab(CustomiseSubTab tab)
    {
        if (_customiseSubTab == tab) return;
        _customiseSubTab = tab;
        RequestScrollTop();
        if (tab is CustomiseSubTab.Visibility or CustomiseSubTab.SplitAccessory) EnsureCustomiseInspection();
    }

    private void ActivateAnimationSubTab(AnimationSubTab tab)
    {
        if (_animationSubTab == tab) return;
        _animationSubTab = tab;
        RequestScrollTop();
    }

    private void DrawHeader()
    {
        var (status, colour) = GetOverallStatus();
        RavaFitUiChrome.DrawHero(
            "RavaFit",
            _currentTab switch
            {
                MainTab.AnimationPort => "Port animations",
                MainTab.Customise => "Edit a mod",
                MainTab.BodyCatalogue => "Manage available bodies",
                _ => "Port outfits",
            },
            status,
            colour);
    }

    private (string Status, Vector4 Colour) GetOverallStatus()
    {
        var assets = _plugin.Assets.GetStatus();
        if (assets.Busy)
            return ("Preparing assets", WarningColour);
        if (!assets.Ready)
            return ("Setup required", WarningColour);
        if (_currentTab == MainTab.AnimationPort)
            return _plugin.Penumbra.Available ? ("Ready", SuccessColour) : ("Penumbra unavailable", ErrorColour);
        if (_currentTab == MainTab.BodyCatalogue)
        {
            if (!_plugin.Penumbra.Available)
                return ("Penumbra unavailable", ErrorColour);
            if (!_plugin.Solver.Ready)
                return ("Setup required", WarningColour);
            return ("Ready", SuccessColour);
        }
        if (!_plugin.Penumbra.Available || !_plugin.Penumbra.ModsEnabled)
            return ("Penumbra unavailable", ErrorColour);
        if (!_plugin.Bodies.Ready || !_plugin.Solver.Ready || !_plugin.Solver.ConversionReady)
            return ("Setup required", WarningColour);
        if (!_plugin.ModelBridge.Status.Available)
            return ("Model tools unavailable", ErrorColour);
        return ("Ready", SuccessColour);
    }

    private void DrawAssetPanel()
    {
        var assets = _plugin.Assets.GetStatus();
        if (assets.Ready && !assets.Busy && !assets.UpdateAvailable && string.IsNullOrWhiteSpace(assets.LastError))
        {
            using (ImRaii.Disabled(assets.Checking || !RavaFitDistribution.IsConfigured))
            {
                if (ImGui.SmallButton(assets.Checking ? "Checking for asset updates..." : "Check for asset updates"))
                    _ = _plugin.Assets.RefreshManifestAsync();
            }
            ImGuiHelpers.ScaledDummy(3f);
            return;
        }

        using (RavaFitUiChrome.BeginCard("##RavaFitAssetSetupCard"))
        {
            ImGui.TextUnformatted(assets.Checking ? "Checking GitHub..." : assets.Stage);
            if (!string.IsNullOrWhiteSpace(assets.Detail))
                RavaFitUiChrome.DrawMutedWrappedText(assets.Detail);

            if (assets.Busy)
            {
                ImGuiHelpers.ScaledDummy(6f);
                ImGui.ProgressBar((float)Math.Clamp(assets.Progress, 0d, 1d), new Vector2(-1f, 18f * ImGuiHelpers.GlobalScale));
            }

            if (!string.IsNullOrWhiteSpace(assets.RuntimeVersion) || !string.IsNullOrWhiteSpace(assets.BodiesVersion) || !string.IsNullOrWhiteSpace(assets.RemoteRuntimeVersion))
            {
                ImGuiHelpers.ScaledDummy(5f);
                if (!string.IsNullOrWhiteSpace(assets.RuntimeVersion)) RavaFitUiChrome.DrawMutedText($"Installed runtime: {assets.RuntimeVersion}");
                if (!string.IsNullOrWhiteSpace(assets.BodiesVersion)) RavaFitUiChrome.DrawMutedText($"Installed bodies: {assets.BodiesVersion}");
                if (!string.IsNullOrWhiteSpace(assets.SkeletonsVersion)) RavaFitUiChrome.DrawMutedText($"Installed skeletons: {assets.SkeletonsVersion}");
                if (!string.IsNullOrWhiteSpace(assets.RemoteRuntimeVersion) && assets.RemoteRuntimeVersion != assets.RuntimeVersion)
                    RavaFitUiChrome.DrawMutedText($"Available runtime: {assets.RemoteRuntimeVersion}");
            }

            if (!assets.Busy)
            {
                ImGuiHelpers.ScaledDummy(7f);
                var install = assets.UpdateAvailable || (!assets.Ready && !string.IsNullOrWhiteSpace(assets.RemoteRuntimeVersion));
                var label = assets.Checking ? "Checking GitHub..." : install ? (assets.Ready ? "Update RavaFit assets" : "Install RavaFit assets") : "Retry asset check";
                using (ImRaii.Disabled(assets.Checking || (install && !_plugin.AssetUpdateSafe) || !RavaFitDistribution.IsConfigured))
                {
                    if (ImGui.Button(label, new Vector2(-1f, 32f * ImGuiHelpers.GlobalScale)))
                    {
                        if (install)
                            _ = _plugin.Assets.InstallAvailableAsync();
                        else
                            _ = _plugin.Assets.RefreshManifestAsync();
                    }
                }
                if (install && !_plugin.AssetUpdateSafe)
                    RavaFitUiChrome.DrawMutedWrappedText("Finish the current RavaFit operation before changing runtime assets.");
                else if (!RavaFitDistribution.IsConfigured)
                    RavaFitUiChrome.DrawMutedWrappedText("Set the GitHub manifest URL in RavaFitDistribution.cs, then rebuild the plugin.");
            }
        }
        ImGuiHelpers.ScaledDummy(7f);
    }

    private static float GetFieldColumnWidth()
    {
        var scale = ImGuiHelpers.GlobalScale;
        var available = MathF.Max(1f, ImGui.GetContentRegionAvail().X);
        return MathF.Max(1f, MathF.Min(116f * scale, available * 0.30f));
    }

    private void DrawNavigation()
    {
        DrawResponsiveSegmentTabs([
            ("Convert", _currentTab == MainTab.Convert, (Action)(() => ActivateMainTab(MainTab.Convert))),
            ("Customise mod", _currentTab == MainTab.Customise, (Action)(() => ActivateMainTab(MainTab.Customise))),
            ("Gender / Race Swap", _currentTab == MainTab.RaceSwap, (Action)(() => ActivateMainTab(MainTab.RaceSwap))),
            ("Animation Porting", _currentTab == MainTab.AnimationPort, (Action)(() => ActivateMainTab(MainTab.AnimationPort))),
            ("Manage Bodies", _currentTab == MainTab.BodyCatalogue, (Action)(() => ActivateMainTab(MainTab.BodyCatalogue))),
        ], 104f);
        ImGuiHelpers.ScaledDummy(7f);
    }

    private static void DrawResponsiveSegmentTabs(IReadOnlyList<(string Label, bool Selected, Action Activate)> tabs, float minimumButtonWidth)
    {
        if (tabs.Count == 0) return;
        var scale = ImGuiHelpers.GlobalScale;
        var spacing = 4f * scale;
        var available = MathF.Max(1f, ImGui.GetContentRegionAvail().X);
        var desired = MathF.Max(minimumButtonWidth * scale, tabs.Max(tab => ImGui.CalcTextSize(tab.Label).X + (28f * scale)));
        var columns = Math.Clamp((int)MathF.Floor((available + spacing) / (desired + spacing)), 1, tabs.Count);
        var width = MathF.Max(1f, (available - (spacing * (columns - 1))) / columns);
        for (var i = 0; i < tabs.Count; i++)
        {
            var tab = tabs[i];
            if (RavaFitUiChrome.DrawSegmentTab(tab.Label, tab.Selected, width)) tab.Activate();
            if ((i + 1) % columns != 0 && i + 1 < tabs.Count) ImGui.SameLine(0f, spacing);
        }
    }

    private static bool SelectComboOption(string label, bool selected = false)
    {
        var title = label.Split("##", 2)[0];
        var shown = RavaFitUiChrome.FitLabel(title, ImGui.GetContentRegionAvail().X);
        var clicked = ImGui.Selectable(shown == title ? label : shown + "###" + label, selected, ImGuiSelectableFlags.None, new Vector2(MathF.Max(1f, ImGui.GetContentRegionAvail().X),0));
        if (ImGui.IsItemHovered() && shown != title) ImGui.SetTooltip(title);
        if (!clicked) return false;
        ImGui.CloseCurrentPopup();
        return true;
    }

    private static string GetPreviewModeLabel(PreviewDisplayMode mode)
        => mode switch
        {
            PreviewDisplayMode.Textured => "Materials",
            PreviewDisplayMode.Shaded => "Shaded",
            PreviewDisplayMode.Flat => "Solid",
            PreviewDisplayMode.Wireframe => "Wireframe",
            _ => mode.ToString(),
        };

    private void DrawConvertTab()
    {
        DrawQuickOutfitTools();
        if (_quickOutfitBusy) { DrawMessage(); return; }
        RavaFitUiChrome.DrawSectionTitle("Outfit", "Choose a mod or vanilla item");
        using (RavaFitUiChrome.BeginCard("##RavaFitSourceCard"))
        {
            if (!_plugin.Penumbra.Available)
            {
                ImGui.TextUnformatted("Penumbra is not available.");
                RavaFitUiChrome.DrawMutedWrappedText(_plugin.Penumbra.LastError);
                ImGuiHelpers.ScaledDummy(5f);
                if (ImGui.Button("Refresh Penumbra")) _plugin.Penumbra.Refresh();
            }
            else
            {
                var vanilla = _convertUseVanilla;
                if (ImGui.RadioButton("Mod", !vanilla)) { _convertUseVanilla = false; _convertVanillaReady = false; RequestScrollTop(); }
                ImGui.SameLine();
                if (ImGui.RadioButton("Vanilla", vanilla)) { _convertUseVanilla = true; _convertVanillaReady = false; RequestScrollTop(); StartLoadVanillaOutfitCatalogue(); }
                ImGuiHelpers.ScaledDummy(6f);
                if (_convertUseVanilla)
                {
                    if (ImGui.BeginTable("##RavaFitVanillaOutfitFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
                    {
                        ImGui.TableSetupColumn("##VanillaOutfitLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                        ImGui.TableSetupColumn("##VanillaOutfitValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                        DrawFieldRow("Outfit", DrawVanillaOutfitPicker);
                        DrawFieldRow("Character", DrawVanillaOutfitRacePicker);
                        ImGui.EndTable();
                    }
                    ImGuiHelpers.ScaledDummy(5f);
                    using (ImRaii.Disabled(_vanillaOutfit is null))
                    {
                        if (ImGui.Button(_convertVanillaReady ? "Vanilla outfit loaded" : "Load vanilla outfit", new Vector2(-1, 32f * ImGuiHelpers.GlobalScale)))
                            StartVanillaModelSource();
                    }
                }
                else
                {
                    DrawSourceFields();
                }
            }
        }

        if (_document is null || (_convertUseVanilla && !_convertVanillaReady))
        {
            DrawMessage();
            return;
        }

        RavaFitUiChrome.DrawSectionTitle("Outfit mapping", "Pick the pieces and target bodies.");
        using (RavaFitUiChrome.BeginCard("##RavaFitOutfitRowsCard"))
        {
            if (!_convertUseVanilla) DrawCreatorPermissionsNotice();
            DrawOutfitRows();
            DrawAccessoryOutfitRows(swap: false);
            DrawConversionControls();
        }
    }

    private void DrawQuickOutfitTools()
    {
        RavaFitUiChrome.DrawSectionTitle("Quick outfit tools", "Use the modded pieces you are wearing now");
        var canStart = !_quickOutfitBusy && !_plugin.Conversion.Busy && !_plugin.Customise.Busy
            && !_plugin.Cleanup.Busy && !_plugin.AnimationPort.Busy && _plugin.Penumbra.Available
            && _plugin.Penumbra.ModsEnabled && _plugin.Solver.ConversionReady
            && _plugin.CharacterRace.Current is not null && _plugin.ModelBridge.Status.Available;
        var space = MathF.Max(1f, ImGui.GetContentRegionAvail().X - 2 * ImGui.GetStyle().ItemSpacing.X);
        var wide = space * 0.48f >= ImGui.CalcTextSize("Correct current outfit weights").X + 2 * ImGui.GetStyle().FramePadding.X;
        using (ImRaii.Disabled(!canStart || !_plugin.Solver.WeightRepairReady))
        {
            if (ImGui.Button("Correct current outfit weights", new Vector2(wide ? space * 0.48f : -1f, 0)))
                StartQuickOutfit(null, null);
        }
        if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
            ImGui.SetTooltip(_plugin.Solver.WeightRepairReady
                ? "Correct movement weights while keeping the outfit shape exactly as it is."
                : "Install the latest runtime to use weight correction.");
        if (wide) ImGui.SameLine();
        using (ImRaii.Disabled(!canStart || !_plugin.Bodies.Ready))
        {
            if (ImGui.Button("Rue → YAB", new Vector2(wide ? space * 0.26f : MathF.Max(1f,(ImGui.GetContentRegionAvail().X - ImGui.GetStyle().ItemSpacing.X) / 2), 0)))
                StartQuickOutfit("rue", "yab");
            ImGui.SameLine();
            if (ImGui.Button("YAB → Rue", new Vector2(-1, 0)))
                StartQuickOutfit("yab", "rue");
        }
        RavaFitUiChrome.DrawMutedWrappedText("Creates reversible options in the original mods and enables them in your active Penumbra collection.");
        if (_quickOutfitBusy)
        {
            RavaFitUiChrome.DrawMutedText("Working on current outfit…");
            DrawProgress();
            if (ImGui.Button("Cancel quick action")) _quickOutfitCancellation?.Cancel();
        }
    }

    private void StartQuickOutfit(string? sourceBody, string? targetBody)
    {
        if (_quickOutfitBusy || _plugin.Conversion.Busy) return;
        var player = Plugin.ObjectTable.LocalPlayer;
        var race = _plugin.CharacterRace.Current;
        if (player is null || race is null) { SetMessage("Log in to a character first.", true); return; }
        var actorIndex = checked((ushort)player.ObjectIndex);
        _quickOutfitBusy = true;
        _quickOutfitCancellation?.Dispose();
        var cancellation = _quickOutfitCancellation = new CancellationTokenSource();
        _ = RunUiTask(async () =>
        {
            try
            {
                var snapshot = await _plugin.QuickOutfit.CaptureAsync(actorIndex, race, cancellation.Token).ConfigureAwait(false);
                var message = sourceBody is null
                    ? await _plugin.QuickOutfit.CorrectWeightsAsync(snapshot, cancellation.Token).ConfigureAwait(false)
                    : await _plugin.QuickOutfit.ConvertFamilyAsync(snapshot, sourceBody, targetBody!, cancellation.Token).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (_selectedMod is not null && snapshot.Models.Any(m => m.Mod.Directory == _selectedMod.Directory)) ReloadOutfitRowsAfterWrite(_selectedMod);
                    SetMessage(message, false);
                });
            }
            catch (OperationCanceledException) { _uiActions.Enqueue(() => SetMessage("Quick outfit action cancelled.", false)); }
            finally { _uiActions.Enqueue(() => { _quickOutfitBusy = false; cancellation.Dispose(); if (ReferenceEquals(cancellation, _quickOutfitCancellation)) _quickOutfitCancellation = null; }); }
        });
    }

    private CharacterRaceIdentity GetVanillaOutfitRace()
        => CharacterRaceCatalog.FromCode(_vanillaOutfitRaceOverride) ?? _plugin.CharacterRace.Current ?? CharacterRaceCatalog.FromCode("0201")!;

    private void DrawVanillaOutfitRacePicker()
    {
        var race = GetVanillaOutfitRace();
        var current = _plugin.CharacterRace.Current;
        var preview = _vanillaOutfitRaceOverride is null && current is not null ? $"Current character · {current.DisplayName}" : race.DisplayName;
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##VanillaOutfitRace", preview);
        if (!combo.Success) return;
        if (current is not null && SelectComboOption($"Current character · {current.DisplayName}##vanilla-current", _vanillaOutfitRaceOverride is null))
        {
            _vanillaOutfitRaceOverride = null;
            _convertVanillaReady = false;
        }
        foreach (var identity in CharacterRaceCatalog.All)
        {
            if (!SelectComboOption($"{identity.DisplayName}##vanilla-race-{identity.Code}", string.Equals(_vanillaOutfitRaceOverride, identity.Code, StringComparison.OrdinalIgnoreCase))) continue;
            _vanillaOutfitRaceOverride = identity.Code;
            _convertVanillaReady = false;
        }
    }

    private void StartLoadVanillaOutfitCatalogue()
    {
        if (_vanillaOutfitLoadStarted || _vanillaOutfitAssets.Count > 0) return;
        _vanillaOutfitLoadStarted = true;
        _vanillaOutfitLoading = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var assets = await Task.Run(_plugin.VanillaAssets.GetOutfitAssets).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    _vanillaOutfitAssets = assets;
                    _vanillaOutfitLoading = false;
                });
            }
            catch
            {
                _uiActions.Enqueue(() => { _vanillaOutfitLoading = false; _vanillaOutfitLoadStarted = false; });
                throw;
            }
        });
    }

    private void DrawPinnedSearchResults(string id, int visibleCount, Action drawResults)
    {
        var scale = ImGuiHelpers.GlobalScale;
        var rowHeight = ImGui.GetFrameHeightWithSpacing();
        var maxHeight = MathF.Max(rowHeight, MathF.Min(300f * scale, ImGui.GetIO().DisplaySize.Y * 0.42f));
        var height = Math.Clamp((visibleCount * rowHeight) + (6f * scale), MathF.Min(rowHeight * 2, maxHeight), maxHeight);
        if (ImGui.BeginChild(id, new Vector2(-1f, height), false, ImGuiWindowFlags.None))
        {
            if (_resetScrollThisFrame) ImGui.SetScrollY(0f);
            drawResults();
        }
        ImGui.EndChild();
    }

    private void DrawVanillaOutfitPicker()
    {
        StartLoadVanillaOutfitCatalogue();
        if (_vanillaOutfitLoading)
        {
            ImGui.TextUnformatted("Loading outfits...");
            return;
        }
        var assets = _vanillaOutfitAssets;
        if (_vanillaOutfit is null && assets.Count == 1) { _vanillaOutfit = assets[0]; _convertVanillaReady = false; }
        if (assets.Count == 0)
        {
            RavaFitUiChrome.DrawMutedText("No vanilla outfits found.");
            return;
        }
        var preview = _vanillaOutfit?.DisplayName ?? "Select an in-game outfit";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##VanillaOutfit", preview);
        if (!combo.Success) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##VanillaOutfitFilter", "Search outfit or piece name...", ref _vanillaOutfitFilter, 128);
        ImGui.Separator();
        var visibleAssets = assets.Where(asset => string.IsNullOrWhiteSpace(_vanillaOutfitFilter) || asset.Name.Contains(_vanillaOutfitFilter, StringComparison.CurrentCultureIgnoreCase) || asset.SearchText.Contains(_vanillaOutfitFilter, StringComparison.CurrentCultureIgnoreCase)).Take(250).ToArray();
        DrawPinnedSearchResults("##VanillaOutfitResults", visibleAssets.Length, () =>
        {
            foreach (var asset in visibleAssets)
            {
                if (!SelectComboOption($"{asset.DisplayName}##vanilla-outfit-{asset.ModelSetId}", Equals(asset, _vanillaOutfit))) continue;
                _vanillaOutfit = asset;
                _vanillaOutfitFilter = string.Empty;
                _convertVanillaReady = false;
            }
        });
    }

    private void StartVanillaModelSource()
    {
        if (_vanillaOutfit is null) return;
        var asset = _vanillaOutfit;
        var sourceRace = GetVanillaOutfitRace();
        _ = RunUiTask(async () =>
        {
            var mod = await _plugin.VanillaAssets.CreateModelSourceAsync(asset, sourceRace.Code).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                SelectMod(mod);
                _convertUseVanilla = true;
                _vanillaOutfit = asset;
                _vanillaOutfitRaceOverride = sourceRace.Code;
                _convertVanillaReady = true;
                RequestScrollTop();
                var pieceCount = _outfitChoices.Count(pair => pair.Value.Count > 0);
                SetMessage($"Loaded {asset.Name} for {sourceRace.DisplayName} · {pieceCount} piece{(pieceCount == 1 ? string.Empty : "s")}.", false);
            });
        });
    }

    private void DrawCustomiseTab()
    {
        DrawCustomiseSubTabs();
        ImGuiHelpers.ScaledDummy(8f);
        RavaFitUiChrome.DrawSectionTitle("Mod", _customiseSubTab == CustomiseSubTab.RemoveOptions ? "Select the mod you want to edit" : "Select the model you want to customise");
        using (RavaFitUiChrome.BeginCard("##RavaFitCustomiseSource"))
        {
            if (!_plugin.Penumbra.Available)
            {
                ImGui.TextUnformatted("Penumbra is not available.");
                if (ImGui.Button("Refresh Penumbra")) _plugin.Penumbra.Refresh();
                return;
            }
            if (ImGui.BeginTable("##RavaFitCustomiseSourceFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##CustomiseLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##CustomiseValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Mod", DrawModPicker);
                if (_customiseSubTab != CustomiseSubTab.RemoveOptions) DrawFieldRow("Model", DrawCustomiseModelPicker);
                ImGui.EndTable();
            }
        }

        if (_selectedMod is null || _document is null || (_customiseSubTab != CustomiseSubTab.RemoveOptions && _customiseSelection is null))
        {
            DrawMessage();
            return;
        }

        DrawCreatorPermissionsNotice();
        using (RavaFitUiChrome.BeginCard("##RavaFitCustomiseWork"))
        {
            switch (_customiseSubTab)
            {
                case CustomiseSubTab.Piercings:
                    DrawCustomisePiercingTab();
                    break;
                case CustomiseSubTab.Visibility:
                    DrawCustomiseVisibilityTab();
                    break;
                case CustomiseSubTab.SplitAccessory:
                    DrawCustomiseSplitAccessoryTab();
                    break;
                case CustomiseSubTab.RemoveOptions:
                    DrawCustomiseRemoveOptionsTab();
                    break;
            }

            if (_plugin.Customise.Busy && !string.IsNullOrWhiteSpace(_plugin.Customise.Status))
            {
                ImGuiHelpers.ScaledDummy(7f);
                RavaFitUiChrome.DrawMutedText(_plugin.Customise.Status);
            }
            if (_plugin.Cleanup.Busy && !string.IsNullOrWhiteSpace(_plugin.Cleanup.Status))
            {
                ImGuiHelpers.ScaledDummy(7f);
                RavaFitUiChrome.DrawMutedText(_plugin.Cleanup.Status);
            }
            DrawMessage();
        }
    }

    private void DrawCustomiseSubTabs()
    {
        DrawResponsiveSegmentTabs([
            ("Piercing assignment", _customiseSubTab == CustomiseSubTab.Piercings, (Action)(() => ActivateCustomiseSubTab(CustomiseSubTab.Piercings))),
            ("Visibility toggles", _customiseSubTab == CustomiseSubTab.Visibility, (Action)(() => ActivateCustomiseSubTab(CustomiseSubTab.Visibility))),
            ("Split to accessory", _customiseSubTab == CustomiseSubTab.SplitAccessory, (Action)(() => ActivateCustomiseSubTab(CustomiseSubTab.SplitAccessory))),
            ("Remove options", _customiseSubTab == CustomiseSubTab.RemoveOptions, (Action)(() => ActivateCustomiseSubTab(CustomiseSubTab.RemoveOptions))),
        ], 120f);
    }

    private void DrawCustomisePiercingTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Piercing assignment");
        RavaFitUiChrome.DrawMutedWrappedText("Swap this model's piercings for a body from your catalogue.");
        ImGuiHelpers.ScaledDummy(6f);
        DrawCustomisePiercingPicker();
        ImGuiHelpers.ScaledDummy(6f);
        using (ImRaii.Disabled(_plugin.Customise.Busy || _customisePiercingBody is null))
        {
            if (ImGui.Button(_plugin.Customise.Busy ? "Working..." : "Assign piercings", new Vector2(-1, 34f * ImGuiHelpers.GlobalScale)))
                StartPiercingAssignment();
        }
    }

    private void DrawCustomiseVisibilityTab()
    {
        EnsureCustomiseInspection();
        RavaFitUiChrome.DrawSectionTitle("Visibility toggles");
        RavaFitUiChrome.DrawMutedWrappedText("Pick the regions you want to toggle. Colours match the list and preview.");
        ImGuiHelpers.ScaledDummy(6f);
        DrawCustomiseMeshParts();
        ImGuiHelpers.ScaledDummy(8f);

        if (ImGui.RadioButton("Separate toggles", _customiseVisibilityMode == VisibilityCreationMode.Separate))
            _customiseVisibilityMode = VisibilityCreationMode.Separate;
        if (ImGui.GetContentRegionAvail().X > 360f * ImGuiHelpers.GlobalScale) ImGui.SameLine();
        if (ImGui.RadioButton("All selected as one", _customiseVisibilityMode == VisibilityCreationMode.Combined))
            _customiseVisibilityMode = VisibilityCreationMode.Combined;

        ImGuiHelpers.ScaledDummy(6f);
        if (_customiseVisibilityMode == VisibilityCreationMode.Separate)
        {
            if (_customiseSelectedParts.Count == 0)
                RavaFitUiChrome.DrawMutedText("Pick one or more regions, then name them.");
            else
                RavaFitUiChrome.DrawMutedText("Each checked region gets its own toggle.");
        }
        else
        {
            ImGui.SetNextItemWidth(-1);
            ImGui.InputTextWithHint("##CustomiseCombinedToggleName", "Name for the combined toggle", ref _customiseCombinedToggleName, 96);
            RavaFitUiChrome.DrawMutedText("All checked regions will use this one toggle.");
        }

        ImGuiHelpers.ScaledDummy(7f);
        var visibilityReady = CanCreateVisibilityToggles();
        using (ImRaii.Disabled(!visibilityReady))
        {
            var count = _customiseVisibilityMode == VisibilityCreationMode.Separate ? _customiseSelectedParts.Count : 1;
            var label = _plugin.Customise.Busy
                ? "Working..."
                : _customiseVisibilityMode == VisibilityCreationMode.Separate
                    ? count == 1 ? "Create toggle" : $"Create {count} toggles"
                    : "Create combined toggle";
            if (ImGui.Button(label, new Vector2(-1, 34f * ImGuiHelpers.GlobalScale)))
                StartVisibilityToggles();
        }
    }

    private AccessorySplitPart[] GetCustomiseSplitParts()
        => _customiseParts.Select(part => new AccessorySplitPart(part.PartIndex, part.AttributeCapable, part.Material)).ToArray();

    private void DrawCustomiseSplitAccessoryTab()
    {
        EnsureCustomiseInspection();
        var parts = GetCustomiseSplitParts();
        var supported = AccessorySplitPlan.CanPartition(parts);
        // Visibility and split share the part preview. Do not carry invalid visibility
        // selections onto a transaction which must leave two usable model halves.
        if (!supported) _customiseSelectedParts.Clear();
        else
        {
            _customiseSelectedParts.RemoveWhere(index => !parts.Any(part => part.PartIndex == index && AccessorySplitPlan.CanMove(part)));
            if (_customiseSelectedParts.Count >= parts.Length) _customiseSelectedParts.Clear();
        }
        RavaFitUiChrome.DrawSectionTitle("Split to accessory");
        RavaFitUiChrome.DrawMutedWrappedText("Select the parts you want on an XIV accessory. RavaFit creates a separate mod and leaves the original mod untouched.");
        ImGuiHelpers.ScaledDummy(6f);
        DrawCustomiseMeshParts();
        if (_customiseInspecting || !_customiseInspectionComplete) return;
        if (!supported)
        {
            RavaFitUiChrome.DrawMutedWrappedText("This model cannot be split: a split needs at least two separate authored regions and a usable material.");
            return;
        }
        RavaFitUiChrome.DrawMutedText("Keep at least one region on the source model.");
        ImGuiHelpers.ScaledDummy(8f);
        DrawCustomiseAccessoryPicker();
        ImGuiHelpers.ScaledDummy(6f);
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##CustomiseAccessoryOptionName", "New mod name", ref _customiseAccessoryOptionName, 128);
        RavaFitUiChrome.DrawMutedWrappedText("The new mod includes its own models, materials and texture replacements, so it does not rely on the original mod. Body models are not moved onto the accessory.");
        ImGuiHelpers.ScaledDummy(7f);
        var ready = !_plugin.Customise.Busy && !_customiseInspecting && AccessorySplitPlan.CanSplit(parts, _customiseSelectedParts)
            && _customiseAccessoryTarget is not null && !string.IsNullOrWhiteSpace(_customiseAccessoryOptionName);
        using (ImRaii.Disabled(!ready))
        {
            var label = _plugin.Customise.Busy ? "Working..." : "Split selected to accessory";
            if (ImGui.Button(label, new Vector2(-1, 34f * ImGuiHelpers.GlobalScale))) StartAccessorySplit();
        }
    }

    private void EnsureCompatibleAccessoryTargets()
    {
        if (_customiseSelection is null || _document is null || _customiseAccessoryTargetsLoaded || _customiseAccessoryTargetsLoading) return;
        var choice = _customiseSelection;
        var document = _document;
        _customiseAccessoryCts = new CancellationTokenSource();
        var token = _customiseAccessoryCts.Token;
        _customiseAccessoryTargetsLoading = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var targets = await Task.Run(() => _plugin.Customise.FindCompatibleAccessoryTargets(_plugin.VanillaAssets, document,
                    choice.Group.StableKey, choice.Option.StableKey, choice.Model.GamePath, token), token).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested) return;
                    _customiseAccessoryAssets = targets;
                    _customiseAccessoryTargetsLoading = false;
                    _customiseAccessoryTargetsLoaded = true;
                    if (_customiseAccessoryTarget is not null && !targets.Contains(_customiseAccessoryTarget))
                        _customiseAccessoryTarget = null;
                });
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            catch (Exception ex)
            {
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested) return;
                    _customiseAccessoryTargetsError = "Accessory catalogue unavailable: " + ex.Message;
                    _customiseAccessoryTargetsLoading = false;
                    _customiseAccessoryTargetsLoaded = true;
                });
            }
        });
    }

    private void ResetCompatibleAccessoryTargets()
    {
        _customiseAccessoryCts?.Cancel();
        _customiseAccessoryCts?.Dispose();
        _customiseAccessoryCts = null;
        _customiseAccessoryTargetsLoading = false;
        _customiseAccessoryTargetsLoaded = false;
        _customiseAccessoryTargetsError = null;
        _customiseAccessoryAssets = [];
        _customiseAccessoryTarget = null;
        _customiseAccessoryFilter = string.Empty;
        _customiseAccessoryOptionName = string.Empty;
    }

    private void DrawCustomiseAccessoryPicker()
    {
        EnsureCompatibleAccessoryTargets();
        if (_customiseAccessoryTargetsLoading)
        {
            RavaFitUiChrome.DrawMutedText("Finding compatible accessories...");
            return;
        }
        if (_customiseAccessoryTargetsError is not null)
        {
            RavaFitUiChrome.DrawMutedWrappedText(_customiseAccessoryTargetsError);
            if (ImGui.SmallButton("Retry accessory catalogue")) ResetCompatibleAccessoryTargets();
            return;
        }
        if (_customiseAccessoryAssets.Count == 0)
        {
            RavaFitUiChrome.DrawMutedWrappedText("No unused accessory in a different slot has an exact model and material variant for the source race.");
            return;
        }
        var preview = _customiseAccessoryTarget?.Asset.DisplayName ?? "Choose compatible accessory target";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##CustomiseAccessoryTarget", preview);
        if (!combo.Success) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##CustomiseAccessoryFilter", "Search compatible accessories...", ref _customiseAccessoryFilter, 128);
        ImGui.Separator();
        var visible = _customiseAccessoryAssets.Where(target => string.IsNullOrWhiteSpace(_customiseAccessoryFilter) || target.Asset.SearchText.Contains(_customiseAccessoryFilter, StringComparison.OrdinalIgnoreCase)).Take(400).ToArray();
        DrawPinnedSearchResults("##CustomiseAccessoryResults", visible.Length, () =>
        {
            foreach (var target in visible)
            {
                var asset = target.Asset;
                if (!SelectComboOption($"{asset.DisplayName}##accessory-{asset.Slot}-{asset.ModelSetId}-{asset.VariantId}-{asset.ItemId}", _customiseAccessoryTarget == target)) continue;
                var prefix = _selectedMod?.Name ?? "RavaFit";
                var previousDefault = _customiseAccessoryTarget is null ? string.Empty : $"{prefix} - {_customiseAccessoryTarget.Asset.Name}";
                _customiseAccessoryTarget = target;
                if (string.IsNullOrWhiteSpace(_customiseAccessoryOptionName) || _customiseAccessoryOptionName == previousDefault)
                    _customiseAccessoryOptionName = $"{prefix} - {asset.Name}";
                _customiseAccessoryFilter = string.Empty;
            }
        });
    }

    private void StartAccessorySplit()
    {
        if (_selectedMod is null || _customiseSelection is null || _customiseAccessoryTarget is null
            || !AccessorySplitPlan.CanSplit(GetCustomiseSplitParts(), _customiseSelectedParts)) return;
        var target = _customiseAccessoryTarget;
        if (!_customiseAccessoryAssets.Contains(target)) return;
        var requestedName = _customiseAccessoryOptionName.Trim();
        var request = new AccessorySplitRequest(_selectedMod, _customiseSelection.Group.StableKey, _customiseSelection.Option.StableKey, _customiseSelection.Model,
            _customiseSelectedParts.OrderBy(x => x).ToArray(), target.GamePath, target.Asset.VariantId, target.VanillaMaterialId, target.Asset.DisplayName, requestedName);
        _ = RunUiTask(async () =>
        {
            var created = await _plugin.Customise.SplitToAccessoryAsync(request).ConfigureAwait(false);
            _uiActions.Enqueue(() => SetMessage($"Created new mod: {created.Name}. It is ready in Penumbra.", false));
        });
    }

    private void DrawCustomiseRemoveOptionsTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Remove options");
        ImGui.TextColored(ErrorColour, "This is permanent.");
        RavaFitUiChrome.DrawMutedWrappedText("Pick what you want gone. Review dependent options before deleting; shared files stay put.");
        ImGuiHelpers.ScaledDummy(6f);
        ImGui.SetNextItemWidth(-1);
        if (ImGui.InputTextWithHint("##CleanupFamily", "Family or size (e.g. Rue, Neolithe, Medium)...", ref _cleanupFamilyFilter, 128)
            && !string.IsNullOrWhiteSpace(_cleanupFamilyFilter))
            _customiseCleanupCategory = null;
        RavaFitUiChrome.DrawMutedWrappedText("Match a whole family or size name across groups and options. Use All to search across every category.");
        var categories = _cleanupCandidates.GroupBy(candidate => candidate.Category).OrderBy(group => group.Key).ToArray();
        if (_customiseCleanupCategory.HasValue && !categories.Any(group => group.Key == _customiseCleanupCategory.Value))
            _customiseCleanupCategory = null;
        if (categories.Length > 0)
        {
            var tabs = new List<(string Label, bool Selected, Action Activate)>
            {
                ($"All ({_cleanupCandidates.Count})", _customiseCleanupCategory is null, () => _customiseCleanupCategory = null),
            };
            foreach (var group in categories)
            {
                var category = group.Key;
                tabs.Add(($"{CleanupCategoryLabel(category)} ({group.Count()})", _customiseCleanupCategory == category, () =>
                {
                    _customiseCleanupCategory = category;
                }));
            }
            DrawResponsiveSegmentTabs(tabs, 92f);
            ImGuiHelpers.ScaledDummy(6f);
        }
        bool InCategory(ModOptionCleanupCandidate candidate)
            => !_customiseCleanupCategory.HasValue || candidate.Category == _customiseCleanupCategory.Value;
        DrawCleanupCandidateList(_cleanupCandidates, _customiseCleanupSelected, ref _customiseCleanupFilter, InCategory,
            "##CustomiseCleanup", showCategory: true, family: _cleanupFamilyFilter);
        DrawCleanupRemovalControls(_customiseCleanupSelected, "customise");
    }

    private bool CanCreateVisibilityToggles()
    {
        if (_plugin.Customise.Busy || _customiseInspecting || _customiseSelectedParts.Count == 0) return false;
        if (_customiseVisibilityMode == VisibilityCreationMode.Combined) return !string.IsNullOrWhiteSpace(_customiseCombinedToggleName);
        return _customiseSelectedParts.All(partIndex => _customisePartToggleNames.TryGetValue(partIndex, out var name) && !string.IsNullOrWhiteSpace(name));
    }

    private void DrawCustomiseModelPicker()
    {
        var choices = _outfitChoices.Values.SelectMany(x => x).Concat(_accessoryChoices.Values.SelectMany(x => x))
            .OrderBy(x => GetModelContainerSlot(x.Model.GamePath), StringComparer.OrdinalIgnoreCase)
            .ThenBy(x => x.Label, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (_customiseSelection is null && choices.Length == 1) SelectCustomiseModel(choices[0]);
        var preview = _customiseSelection is null
            ? (choices.Length == 0 ? "No model options" : "Select model")
            : $"{GetModelContainerSlot(_customiseSelection.Model.GamePath) ?? "Model"} · {_customiseSelection.Label}";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##CustomiseModel", preview);
        if (!combo.Success) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##CustomiseModelFilter", "Search model options...", ref _customiseFilter, 128);
        ImGui.Separator();
        var visibleChoices = choices.Where(choice => string.IsNullOrWhiteSpace(_customiseFilter)
            || choice.Label.Contains(_customiseFilter, StringComparison.OrdinalIgnoreCase)
            || choice.Model.FileName.Contains(_customiseFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##CustomiseModelResults", visibleChoices.Length, () =>
        {
            foreach (var choice in visibleChoices)
            {
                var slot = GetModelContainerSlot(choice.Model.GamePath) ?? "Model";
                if (!SelectComboOption($"{slot} · {choice.Label}##custom-{choice.Identity}", string.Equals(_customiseSelection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase))) continue;
                SelectCustomiseModel(choice);
                _customiseFilter = string.Empty;
            }
        });
    }

    private void SelectCustomiseModel(OutfitModelChoice choice)
    {
        RequestScrollTop();
        _customiseSelection = choice;
        _customisePiercingBody = null;
        _customisePiercingBodies = [];
        _customisePiercingBodiesLoading = false;
        _customisePiercingBodiesKey = string.Empty;
        _customiseParts = [];
        ResetCustomisePreviewData();
        _customisePreviewMin = Vector3.Zero;
        _customisePreviewMax = Vector3.One;
        _customiseSelectedParts.Clear();
        _customisePartToggleNames.Clear();
        _customisePartColourSlots.Clear();
        _customiseNextColourSlot = 0;
        _customiseCombinedToggleName = string.Empty;
        _customiseHoveredPart = -1;
        _customisePreviewPan = Vector2.Zero;
        _customisePreviewFocusCentre = null;
        _customisePreviewFocusRadius = null;
        _customisePreviewZoom = 1f;
        _customiseInspecting = false;
        _customiseInspectionComplete = false;
        if (_customiseSubTab is CustomiseSubTab.Visibility or CustomiseSubTab.SplitAccessory)
            EnsureCustomiseInspection();
    }

    private void ResetCustomisePreviewData()
    {
        ResetCompatibleAccessoryTargets();
        _customisePreviewCts?.Cancel();
        _customisePreviewCts?.Dispose();
        _customisePreviewCts = null;
        _customisePreviewMeshes = [];
        _customiseMaterials = new Dictionary<int, PreviewMaterial>();
        _customiseMaterialLoading = false;
        _customisePreviewRevision++;
        _customiseFrame.Reset();
    }

    private void EnsureCustomiseInspection()
    {
        if (_customiseSelection is null || _selectedMod is null || _document is null || _customiseInspecting || _customiseInspectionComplete) return;
        var choice = _customiseSelection;
        var mod = _selectedMod;
        var document = _document;
        var settings = _plugin.Penumbra.GetCurrentOptionSettings(mod);
        _customisePreviewCts?.Cancel();
        _customisePreviewCts?.Dispose();
        _customisePreviewCts = new CancellationTokenSource();
        var token = _customisePreviewCts.Token;
        _customiseInspecting = true;
        _customiseMaterialLoading = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var inspection = await _plugin.Customise.InspectPartsAsync(mod, choice.Group.StableKey, choice.Option.StableKey, choice.Model, token).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested || !string.Equals(_customiseSelection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)) return;
                    _customiseParts = inspection.Parts;
                    _customisePreviewMeshes = inspection.Meshes;
                    _customisePreviewMin = inspection.BoundsMin;
                    _customisePreviewMax = inspection.BoundsMax;
                    _customisePreviewRevision++;
                    _customiseInspecting = false;
                    _customiseInspectionComplete = true;
                });
                if (inspection.Meshes.Count == 0)
                {
                    _uiActions.Enqueue(() => { if (!token.IsCancellationRequested) _customiseMaterialLoading = false; });
                    return;
                }
                var materials = await Task.Run(() => _plugin.PreviewTextures.LoadMaterials(document,
                    choice.Group.StableKey, choice.Option.StableKey, choice.Model, inspection.Parts, settings, token), token).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested || !string.Equals(_customiseSelection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)) return;
                    _customiseMaterials = materials;
                    _customiseMaterialLoading = false;
                    _customisePreviewRevision++;
                });
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            catch
            {
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested || !string.Equals(_customiseSelection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)) return;
                    _customiseInspecting = false;
                    _customiseMaterialLoading = false;
                    _customiseInspectionComplete = true;
                });
                throw;
            }
        });
    }

    private void DrawCustomisePiercingPicker()
    {
        if (_customiseSelection is null) return;
        EnsurePiercingBodyCatalogue();
        if (_customisePiercingBodiesLoading)
        {
            RavaFitUiChrome.DrawMutedText("Loading piercing bodies...");
            return;
        }
        var available = _customisePiercingBodies.Where(_plugin.Bodies.IsEnabled).ToArray();
        if (_customisePiercingBody is not null && !_plugin.Bodies.IsEnabled(_customisePiercingBody)) _customisePiercingBody = null;
        if (_customisePiercingBody is null && available.Length == 1) _customisePiercingBody = available[0];
        var preview = _customisePiercingBody is null ? (available.Length == 0 ? "No donor piercing geometry for this slot" : "Select piercing body") : BodyPickerLabel(_customisePiercingBody);
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##CustomisePiercingBody", preview);
        if (!combo.Success) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##CustomisePiercingFilter", "Search piercing bodies...", ref _customisePiercingFilter, 128);
        ImGui.Separator();
        var visibleBodies = FilterByBodyFamily("Piercing", available, ref _piercingPickerFamily).Where(body => string.IsNullOrWhiteSpace(_customisePiercingFilter)
            || body.DisplayBodyName.Contains(_customisePiercingFilter, StringComparison.OrdinalIgnoreCase)
            || body.DisplayVariantName.Contains(_customisePiercingFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##CustomisePiercingResults", visibleBodies.Length, () =>
        {
            foreach (var body in visibleBodies)
            {
                if (!SelectComboOption($"{BodyPickerLabel(body)}##piercing-{_plugin.Bodies.BodyKey(body)}-{body.VariantId}", body == _customisePiercingBody)) continue;
                _customisePiercingBody = body;
                _customisePiercingFilter = string.Empty;
            }
        });
    }

    private void EnsurePiercingBodyCatalogue()
    {
        if (_customiseSelection is null) return;
        var slot = GetModelSlot(_customiseSelection.Model.GamePath);
        var race = GetModelRaceCode(_customiseSelection.Model.GamePath);
        if (slot is null) return;
        var key = $"{slot}|{race ?? "*"}|{_plugin.Bodies.AvailabilityStamp}";
        if (_customisePiercingBodiesLoading || string.Equals(_customisePiercingBodiesKey, key, StringComparison.OrdinalIgnoreCase)) return;
        _customisePiercingBodiesLoading = true;
        _customisePiercingBodiesKey = key;
        _ = RunUiTask(async () =>
        {
            try
            {
                var bodies = await Task.Run(() => _plugin.Customise.GetPiercingBodies(slot, race).ToArray()).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (!string.Equals(_customisePiercingBodiesKey, key, StringComparison.OrdinalIgnoreCase)) return;
                    _customisePiercingBodies = bodies;
                    _customisePiercingBodiesLoading = false;
                });
            }
            catch
            {
                _uiActions.Enqueue(() =>
                {
                    if (!string.Equals(_customisePiercingBodiesKey, key, StringComparison.OrdinalIgnoreCase)) return;
                    _customisePiercingBodiesLoading = false;
                    _customisePiercingBodiesKey = string.Empty;
                });
                throw;
            }
        });
    }

    private void DrawCustomiseMeshParts()
    {
        if (_customiseInspecting)
        {
            RavaFitUiChrome.DrawMutedText("Preparing model preview...");
            return;
        }
        if (_customiseParts.Count == 0)
        {
            RavaFitUiChrome.DrawMutedWrappedText(_customiseInspectionComplete ? "This model does not have separate regions to toggle." : "Choose a model to inspect its parts.");
            return;
        }

        _customiseHoveredPart = -1;
        var scale = ImGuiHelpers.GlobalScale;
        var availableWidth = ImGui.GetContentRegionAvail().X;
        var vertical = availableWidth < 860f * scale;
        var listHeight = Math.Clamp(ImGui.GetWindowHeight() * (vertical ? 0.30f : 0.53f), 130f * scale, 520f * scale);
        var previewHeight = vertical ? Math.Clamp(ImGui.GetWindowHeight() * 0.55f, 180f * scale, 520f * scale) : listHeight;

        if (vertical)
        {
            DrawCustomisePartList(listHeight);
            ImGuiHelpers.ScaledDummy(7f);
            DrawCustomisePartPreview(previewHeight);
        }
        else if (ImGui.BeginTable("##RavaFitPartPicker", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings | ImGuiTableFlags.Resizable))
        {
            ImGui.TableSetupColumn("##PartList", ImGuiTableColumnFlags.WidthStretch, 0.40f);
            ImGui.TableSetupColumn("##PartPreview", ImGuiTableColumnFlags.WidthStretch, 0.60f);
            ImGui.TableNextRow();
            ImGui.TableSetColumnIndex(0);
            DrawCustomisePartList(listHeight);
            ImGui.TableSetColumnIndex(1);
            DrawCustomisePartPreview(previewHeight);
            ImGui.EndTable();
        }
        RavaFitUiChrome.DrawMutedText("Selected model in rest pose; native materials with preview lighting (not the game's full shader or live dyes). Drag to rotate, middle-drag to pan, wheel to zoom.");
    }

    private void DrawCustomisePartList(float height)
    {
        if (!ImGui.BeginChild("##CustomisePartList", new Vector2(-1, height), true))
        {
            ImGui.EndChild();
            return;
        }
        if (_resetScrollThisFrame) ImGui.SetScrollY(0f);
        var splitMode = _customiseSubTab == CustomiseSubTab.SplitAccessory;
        var splitSupported = splitMode && AccessorySplitPlan.CanPartition(GetCustomiseSplitParts());
        foreach (var part in _customiseParts)
        {
            var selected = _customiseSelectedParts.Contains(part.PartIndex);
            var canSelect = splitMode
                ? splitSupported && AccessorySplitPlan.CanMove(new(part.PartIndex, part.AttributeCapable, part.Material))
                    && (selected || _customiseSelectedParts.Count < _customiseParts.Count - 1)
                : part.AttributeCapable;
            var frameHeight = ImGui.GetFrameHeight();
            var rowHeight = selected && _customiseSubTab == CustomiseSubTab.Visibility && _customiseVisibilityMode == VisibilityCreationMode.Separate
                ? (frameHeight * 2f) + ImGui.GetStyle().ItemSpacing.Y + (4f * ImGuiHelpers.GlobalScale)
                : frameHeight + (4f * ImGuiHelpers.GlobalScale);
            var rowMin = ImGui.GetCursorScreenPos();
            var rowMax = new Vector2(rowMin.X + ImGui.GetContentRegionAvail().X, rowMin.Y + rowHeight);
            var mouse = ImGui.GetMousePos();
            var rowHovered = mouse.X >= rowMin.X && mouse.X <= rowMax.X && mouse.Y >= rowMin.Y && mouse.Y <= rowMax.Y;
            var draw = ImGui.GetWindowDrawList();

            if (selected)
            {
                var colour = GetCustomisePartColour(part.PartIndex, rowHovered ? 0.32f : 0.24f);
                draw.AddRectFilled(rowMin, rowMax, ImGui.GetColorU32(colour), 4f * ImGuiHelpers.GlobalScale);
                draw.AddRectFilled(rowMin, new Vector2(rowMin.X + (5f * ImGuiHelpers.GlobalScale), rowMax.Y), ImGui.GetColorU32(GetCustomisePartColour(part.PartIndex, 1f)), 4f * ImGuiHelpers.GlobalScale);
            }
            else if (rowHovered)
            {
                draw.AddRectFilled(rowMin, rowMax, ImGui.GetColorU32(new Vector4(0.35f, 0.35f, 0.42f, 0.18f)), 4f * ImGuiHelpers.GlobalScale);
            }

            ImGui.SetCursorScreenPos(new Vector2(rowMin.X + (9f * ImGuiHelpers.GlobalScale), rowMin.Y + (2f * ImGuiHelpers.GlobalScale)));
            var checkbox = selected;
            using (ImRaii.Disabled(!canSelect))
            {
                if (ImGui.Checkbox($"##meshpart-{part.PartIndex}", ref checkbox))
                {
                    if (checkbox)
                    {
                        _customiseSelectedParts.Add(part.PartIndex);
                        if (!_customisePartColourSlots.ContainsKey(part.PartIndex)) _customisePartColourSlots[part.PartIndex] = _customiseNextColourSlot++;
                        _customisePartToggleNames.TryAdd(part.PartIndex, string.Empty);
                        selected = true;
                    }
                    else
                    {
                        _customiseSelectedParts.Remove(part.PartIndex);
                        selected = false;
                    }
                }
            }
            ImGui.SameLine();
            ImGui.TextUnformatted($"Mesh {part.MeshIndex + 1} · Part {part.SubmeshIndex + 1}");
            if (part.PiercingLike)
            {
                ImGui.SameLine();
                RavaFitUiChrome.DrawMutedText("piercing");
            }

            if (selected && _customiseSubTab == CustomiseSubTab.Visibility && _customiseVisibilityMode == VisibilityCreationMode.Separate)
            {
                ImGui.SetCursorScreenPos(new Vector2(rowMin.X + (9f * ImGuiHelpers.GlobalScale), rowMin.Y + frameHeight + ImGui.GetStyle().ItemSpacing.Y));
                var name = _customisePartToggleNames.TryGetValue(part.PartIndex, out var existing) ? existing : string.Empty;
                ImGui.SetNextItemWidth(MathF.Max(1f, rowMax.X - rowMin.X - (18f * ImGuiHelpers.GlobalScale)));
                if (ImGui.InputTextWithHint($"##CustomisePartToggleName-{part.PartIndex}", "Name this toggle", ref name, 96)) _customisePartToggleNames[part.PartIndex] = name;
            }

            if (rowHovered)
            {
                _customiseHoveredPart = part.PartIndex;
                using (ImRaii.Tooltip())
                {
                    ImGui.TextUnformatted($"Mesh {part.MeshIndex + 1} · part {part.SubmeshIndex + 1}");
                    if (!string.IsNullOrWhiteSpace(part.Material)) ImGui.TextWrapped(part.Material);
                    if (_customiseMaterials.TryGetValue(part.PartIndex, out var previewMaterial) && previewMaterial.Warning is { } warning)
                        ImGui.TextWrapped(warning);
                    if (part.Attributes.Count > 0) ImGui.TextWrapped("Existing attributes: " + string.Join(", ", part.Attributes));
                    ImGui.TextUnformatted($"{part.VertexCount:N0} vertices · {part.IndexCount / 3:N0} triangles");
                    if (splitMode && !canSelect)
                        ImGui.TextWrapped(!splitSupported ? "This model cannot be partitioned safely." :
                            !AccessorySplitPlan.CanMove(new(part.PartIndex, part.AttributeCapable, part.Material)) ? "This region cannot be moved safely." :
                            "Keep at least one region on the source model.");
                    else if (!splitMode && !part.AttributeCapable) ImGui.TextWrapped("This part can be viewed here, but it cannot have its own toggle.");
                }
            }

            ImGui.SetCursorScreenPos(new Vector2(rowMin.X, rowMax.Y));
            ImGui.Dummy(new Vector2(1f, 2f * ImGuiHelpers.GlobalScale));
        }
        ImGui.EndChild();
    }

    private void DrawCustomisePartPreview(float totalHeight)
    {
        var scaleUi = ImGuiHelpers.GlobalScale;
        var toolbarStartY = ImGui.GetCursorPosY();
        var compactToolbar = ImGui.GetContentRegionAvail().X < 430f * scaleUi;
        var modePreview = GetPreviewModeLabel(_customisePreviewMode);
        ImGui.SetNextItemWidth(compactToolbar ? -1f : MathF.Min(130f * scaleUi, MathF.Max(90f * scaleUi, ImGui.GetContentRegionAvail().X * 0.28f)));
        using (var combo = ImRaii.Combo("##PreviewDisplayMode", modePreview))
        {
            if (combo.Success)
            {
                foreach (var mode in Enum.GetValues<PreviewDisplayMode>())
                    if (SelectComboOption(GetPreviewModeLabel(mode), mode == _customisePreviewMode)) _customisePreviewMode = mode;
            }
        }
        if (!compactToolbar) ImGui.SameLine();
        ImGui.Checkbox("Dim others", ref _customisePreviewDimOthers);
        if (!compactToolbar) ImGui.SameLine();
        ImGui.Checkbox("Only selected", ref _customisePreviewOnlySelected);

        var buttons = new (string Label, Action Action)[]
        {
            ("Front", () => SetCustomisePreviewView(0f, 0f)),
            ("Back", () => SetCustomisePreviewView(MathF.PI, 0f)),
            ("Left", () => SetCustomisePreviewView(-MathF.PI / 2f, 0f)),
            ("Right", () => SetCustomisePreviewView(MathF.PI / 2f, 0f)),
            ("Top", () => SetCustomisePreviewView(0f, -MathF.PI / 2f)),
            ("Bottom", () => SetCustomisePreviewView(0f, MathF.PI / 2f)),
            ("Focus", FocusCustomisePreviewSelection),
            ("Reset", ResetCustomisePreview),
        };
        var xStart = ImGui.GetCursorPosX();
        var right = xStart + ImGui.GetContentRegionAvail().X;
        for (var i = 0; i < buttons.Length; i++)
        {
            var button = buttons[i];
            var width = ImGui.CalcTextSize(button.Label).X + 2 * ImGui.GetStyle().FramePadding.X;
            if (i > 0 && ImGui.GetItemRectMax().X + 4f * scaleUi + width <= ImGui.GetWindowPos().X + right - ImGui.GetScrollX())
                ImGui.SameLine(0f, 4f * scaleUi);
            if (ImGui.SmallButton(button.Label)) button.Action();
        }

        var toolbarHeight = MathF.Max(0f, ImGui.GetCursorPosY() - toolbarStartY);
        var height = MathF.Max(100f * scaleUi, totalHeight - toolbarHeight - (8f * scaleUi));
        var size = new Vector2(MathF.Max(1f, ImGui.GetContentRegionAvail().X), height);
        ImGui.InvisibleButton("##CustomisePartPreview", size);
        var min = ImGui.GetItemRectMin();
        var max = ImGui.GetItemRectMax();
        var hovered = ImGui.IsItemHovered();
        if (ImGui.IsItemActive() && ImGui.IsMouseDragging(ImGuiMouseButton.Left))
        {
            var delta = ImGui.GetIO().MouseDelta;
            _customisePreviewYaw += delta.X * 0.012f;
            _customisePreviewPitch = Math.Clamp(_customisePreviewPitch + delta.Y * 0.012f, -1.56f, 1.56f);
        }
        if (hovered && ImGui.IsMouseDragging(ImGuiMouseButton.Middle)) _customisePreviewPan += ImGui.GetIO().MouseDelta;
        if (hovered && MathF.Abs(ImGui.GetIO().MouseWheel) > 0.001f) _customisePreviewZoom = Math.Clamp(_customisePreviewZoom * MathF.Pow(1.12f, ImGui.GetIO().MouseWheel), 0.20f, 8f);

        var draw = ImGui.GetWindowDrawList();
        draw.AddRectFilled(min, max, ImGui.GetColorU32(new Vector4(0.045f, 0.045f, 0.055f, 1f)), 7f * scaleUi);
        draw.AddRect(min, max, ImGui.GetColorU32(new Vector4(0.28f, 0.25f, 0.34f, 0.9f)), 7f * scaleUi);
        if (_customisePreviewMeshes.Count == 0)
        {
            var text = _customiseInspecting ? "Loading model..." : "Full-fidelity preview requires runtime 1.2.4 — refresh assets";
            var textSize = ImGui.CalcTextSize(text);
            draw.PushClipRect(min,max,true);
            draw.AddText(new Vector2(MathF.Max(min.X + 4f,(min.X + max.X - textSize.X) * 0.5f),(min.Y + max.Y - textSize.Y) * 0.5f), ImGui.GetColorU32(new Vector4(0.65f, 0.65f, 0.7f, 1f)), text);
            draw.PopClipRect();
            return;
        }

        var centre3 = _customisePreviewFocusCentre ?? ((_customisePreviewMin + _customisePreviewMax) * 0.5f);
        var extent = _customisePreviewMax - _customisePreviewMin;
        // A bounding sphere fits every orientation, even at a diagonal view.
        var radius = MathF.Max(0.0001f, _customisePreviewFocusRadius ?? extent.Length() * 0.5f);
        var interacting = (hovered && (ImGui.IsMouseDragging(ImGuiMouseButton.Left) ||
            ImGui.IsMouseDragging(ImGuiMouseButton.Middle) || MathF.Abs(ImGui.GetIO().MouseWheel) > .001f));
        // Responsive drag, then supersample at rest for cleaner fine mesh and
        // texture details. Geometry is never simplified in either mode.
        var resolutionScale = interacting
            ? Math.Min(1f, 480f / Math.Max(size.X, size.Y))
            : Math.Min(1.5f, 1280f / Math.Max(size.X, size.Y));
        var renderWidth = Math.Max(1, (int)MathF.Round(size.X * resolutionScale));
        var renderHeight = Math.Max(1, (int)MathF.Round(size.Y * resolutionScale));
        var camera = new PreviewCamera(centre3, radius, _customisePreviewYaw, _customisePreviewPitch,
            _customisePreviewZoom, _customisePreviewPan * resolutionScale);
        var renderMode = _customisePreviewMode switch
        {
            PreviewDisplayMode.Textured => PreviewMode.Materials,
            PreviewDisplayMode.Shaded => PreviewMode.Shaded,
            PreviewDisplayMode.Flat => PreviewMode.Solid,
            _ => PreviewMode.Wireframe
        };
        var key = new ModelPreviewFrameCache.Key(_customisePreviewRevision, camera, renderMode, renderWidth, renderHeight,
            string.Join(",", _customiseSelectedParts.Order()), _customiseHoveredPart, _customisePreviewDimOthers, _customisePreviewOnlySelected);
        var texture = _customiseFrame.Get(Plugin.TextureProvider, key, _customisePreviewMeshes, _customiseMaterials, _customiseSelectedParts);
        draw.PushClipRect(min, max, true);
        if (texture is not null)
            draw.AddImage(texture.Handle, min, max);
        else
        {
            var text = _customiseFrame.Error ?? "Rendering full model...";
            draw.AddText(min + new Vector2(8f), ImGui.GetColorU32(new Vector4(.75f, .75f, .80f, 1f)), text);
        }
        if (renderMode == PreviewMode.Materials)
        {
            var unresolved = _customiseParts.Count(part => !_customiseMaterials.TryGetValue(part.PartIndex, out var material) || !material.IsResolved);
            var status = _customiseMaterialLoading ? "Loading native materials..." :
                unresolved > 0 ? $"{unresolved} part(s): material unavailable (shaded fallback)" : "Native materials · preview lighting";
            var position = min + new Vector2(8f * scaleUi);
            var textSize = ImGui.CalcTextSize(status);
            draw.AddRectFilled(position - new Vector2(4f), position + textSize + new Vector2(4f), ImGui.GetColorU32(new Vector4(.03f, .03f, .04f, .84f)), 3f);
            draw.AddText(position, ImGui.GetColorU32(new Vector4(.76f, .77f, .82f, 1f)), status);
        }
        draw.PopClipRect();
    }

    private void SetCustomisePreviewView(float yaw, float pitch)
    {
        _customisePreviewYaw = yaw;
        _customisePreviewPitch = pitch;
        _customisePreviewPan = Vector2.Zero;
    }

    private void ResetCustomisePreview()
    {
        _customisePreviewYaw = 0.35f;
        _customisePreviewPitch = -0.08f;
        _customisePreviewZoom = 1f;
        _customisePreviewPan = Vector2.Zero;
        _customisePreviewFocusCentre = null;
        _customisePreviewFocusRadius = null;
    }

    private void FocusCustomisePreviewSelection()
    {
        var selected = _customisePreviewMeshes.Where(mesh => _customiseSelectedParts.Contains(mesh.PartIndex)).ToArray();
        if (selected.Length == 0)
        {
            _customisePreviewFocusCentre = null;
            _customisePreviewFocusRadius = null;
            _customisePreviewPan = Vector2.Zero;
            return;
        }
        var points = selected.SelectMany(mesh => mesh.Positions).ToArray();
        var min = new Vector3(points.Min(point => point.X), points.Min(point => point.Y), points.Min(point => point.Z));
        var max = new Vector3(points.Max(point => point.X), points.Max(point => point.Y), points.Max(point => point.Z));
        _customisePreviewFocusCentre = (min + max) * 0.5f;
        var extent = max - min;
        _customisePreviewFocusRadius = MathF.Max(0.001f, extent.Length() * 0.5f);
        _customisePreviewPan = Vector2.Zero;
        _customisePreviewZoom = 1f;
    }

    private Vector4 GetCustomisePartColour(int partIndex, float alpha)
    {
        if (!_customisePartColourSlots.TryGetValue(partIndex, out var slot)) slot = Math.Abs(partIndex);
        var hue = (0.07f + (slot * 0.61803398875f)) % 1f;
        var rgb = HsvToRgb(hue, 0.68f, 0.96f);
        return new Vector4(rgb, alpha);
    }

    private static Vector3 HsvToRgb(float hue, float saturation, float value)
    {
        var h = ((hue % 1f) + 1f) % 1f * 6f;
        var sector = (int)MathF.Floor(h);
        var fraction = h - sector;
        var p = value * (1f - saturation);
        var q = value * (1f - (saturation * fraction));
        var t = value * (1f - (saturation * (1f - fraction)));
        return sector switch
        {
            0 => new Vector3(value, t, p),
            1 => new Vector3(q, value, p),
            2 => new Vector3(p, value, t),
            3 => new Vector3(p, q, value),
            4 => new Vector3(t, p, value),
            _ => new Vector3(value, p, q),
        };
    }

    private static string CleanupCategoryLabel(ModOptionCategory category) => category switch
    {
        ModOptionCategory.BodyVariants => "Sizes / bodies",
        ModOptionCategory.TexturesMaterials => "Textures / materials",
        ModOptionCategory.Visibility => "Visibility",
        ModOptionCategory.RaceGender => "Race / gender",
        ModOptionCategory.Animation => "Animations",
        ModOptionCategory.SoundVfx => "Sound / VFX",
        _ => "Other",
    };

    private void DrawCleanupCandidateList(IReadOnlyList<ModOptionCleanupCandidate> candidates, HashSet<string> selected, ref string filter, Func<ModOptionCleanupCandidate, bool> predicate, string id, bool showCategory = false, string family = "")
    {
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint(id + "Filter", "Search group or option...", ref filter, 128);
        var visible = ModOptionBulkSelection.Filter(candidates, predicate, filter, family);
        var signature = $"{id}|{_customiseCleanupCategory}|{filter}|{family}";
        var edited = signature != _cleanupVisibleSignature;
        _cleanupVisibleSignature = signature;
        // Filter/category changes discard hidden selections. No invisible option can be included by accident.
        ModOptionBulkSelection.RestrictToVisible(selected, visible);
        var actions = new (string Label, bool Selected, Action Activate)[]
        {
            ($"Select all ({visible.Count})", false, () => ModOptionBulkSelection.SelectAllVisible(selected, visible)),
            ("Clear selection", false, selected.Clear)
        };
        using (ImRaii.Disabled(_plugin.Cleanup.Busy || visible.Count == 0))
            DrawResponsiveSegmentTabs(actions, 120f);
        RavaFitUiChrome.DrawMutedWrappedText($"{selected.Count} of {visible.Count} matching options selected. Changing the filters deselects hidden options.");
        if (visible.Count == 0)
        {
            RavaFitUiChrome.DrawMutedText(_selectedMod is null ? "Select a mod." : "No matching options found.");
            return;
        }

        var height = MathF.Min(MathF.Max(ImGui.GetFrameHeightWithSpacing() * 2, ImGui.GetWindowHeight() * 0.34f),
            MathF.Max(ImGui.GetFrameHeightWithSpacing() * 2, visible.Count * ImGui.GetFrameHeightWithSpacing() + 15f * ImGuiHelpers.GlobalScale));
        var childVisible = ImGui.BeginChild(id + "List", new Vector2(-1, height), true);
        if (_resetScrollThisFrame || edited) ImGui.SetScrollY(0f);
        if (childVisible)
        {
            using var disabled = ImRaii.Disabled(_plugin.Cleanup.Busy);
            foreach (var candidate in visible)
            {
                var key = ModOptionBulkSelection.Key(candidate);
                var value = selected.Contains(key);
                if (ImGui.Checkbox($"##cleanup-{id}-{key}", ref value))
                {
                    if (value) selected.Add(key); else selected.Remove(key);
                }
                ImGui.SameLine();
                ImGui.TextWrapped($"{candidate.GroupName} / {candidate.OptionName} · {(showCategory ? CleanupCategoryLabel(candidate.Category) : BuildCleanupKindLabel(candidate.Kinds))}");
            }
        }
        ImGui.EndChild();
    }

    private bool CleanupWriteBusy => _plugin.Cleanup.Busy || _plugin.Conversion.Busy || _plugin.Customise.Busy
        || _plugin.AnimationPort.Busy || _quickOutfitBusy || _bodyImportBusy || _rigImportBusy;

    private void DrawCleanupRemovalControls(HashSet<string> selected, string id)
    {
        ImGuiHelpers.ScaledDummy(7f);
        using (ImRaii.Disabled(CleanupWriteBusy || _selectedMod is null || selected.Count == 0))
        {
            if (ImGui.Button(_plugin.Cleanup.Busy ? "Working..." : $"Review removal ({selected.Count})##{id}", new Vector2(-1, 34f * ImGuiHelpers.GlobalScale)))
            {
                var mod = _selectedMod!;
                var chosen = _cleanupCandidates.Where(c => selected.Contains(ModOptionBulkSelection.Key(c)))
                    .Select(c => new ModOptionCleanupSelection(c.GroupKey, c.OptionKey)).ToArray();
                try
                {
                    _cleanupPreview = _plugin.Cleanup.PreviewRemoval(mod, chosen);
                    _cleanupPreviewMod = mod;
                    _cleanupPreviewSelections = chosen;
                    ImGui.OpenPopup("Confirm option removal##" + id);
                }
                catch (Exception ex) { SetMessage(ex.Message, true); }
            }
        }
        // The modal is bounded to the current viewport, with a separately scrollable review list.
        var viewport = ImGui.GetIO().DisplaySize;
        ImGui.SetNextWindowSize(new Vector2(MathF.Min(620f * ImGuiHelpers.GlobalScale, viewport.X * 0.86f),
            MathF.Min(500f * ImGuiHelpers.GlobalScale, viewport.Y * 0.80f)), ImGuiCond.Always);
        if (ImGui.BeginPopupModal("Confirm option removal##" + id, ImGuiWindowFlags.NoResize))
        {
            if (_cleanupPreview is { } preview && _cleanupPreviewMod is { } mod)
            {
                ImGui.TextWrapped($"Permanently remove {preview.Rows.Count} options from {mod.Name}?");
                var dependent = preview.Rows.Count(row => row.Dependent);
                RavaFitUiChrome.DrawMutedWrappedText(dependent == 0
                    ? $"Only the selected options will be removed. Shared files are kept. {preview.RemovedGroups} empty group(s) will be removed."
                    : $"Includes {dependent} additional dependent option(s), listed below. Shared files and surviving alternative dependencies are kept.");
                if (ImGui.BeginChild("##remove-preview",new Vector2(-1, MathF.Max(ImGui.GetFrameHeightWithSpacing(), ImGui.GetContentRegionAvail().Y - 3 * ImGui.GetFrameHeightWithSpacing())),true))
                    foreach (var row in preview.Rows)
                        ImGui.TextWrapped($"{(row.Dependent ? "Dependent: " : "")}{row.Group} / {row.Option}");
                ImGui.EndChild();
                using (ImRaii.Disabled(CleanupWriteBusy || _selectedMod?.Directory != mod.Directory))
                {
                    if (ImGui.Button("Confirm permanent removal",new Vector2(-1,0)))
                    {
                        StartCleanup(mod,_cleanupPreviewSelections,preview.MetadataHash);
                        _cleanupPreview = null;
                        ImGui.CloseCurrentPopup();
                    }
                }
            }
            if (ImGui.Button("Cancel",new Vector2(-1,0)))
            {
                _cleanupPreview = null;
                ImGui.CloseCurrentPopup();
            }
            ImGui.EndPopup();
        }
    }

    private ModOptionRemovalPreview? _cleanupPreview;
    private PenumbraModInfo? _cleanupPreviewMod;
    private ModOptionCleanupSelection[] _cleanupPreviewSelections = [];

    private static string BuildCleanupKindLabel(ModOptionKind kinds)
    {
        var labels = new List<string>();
        if ((kinds & ModOptionKind.Gear) != 0) labels.Add("Gear");
        if ((kinds & ModOptionKind.Sound) != 0) labels.Add("Sound");
        if ((kinds & ModOptionKind.Vfx) != 0) labels.Add("VFX");
        if ((kinds & ModOptionKind.Animation) != 0) labels.Add("Animation");
        if ((kinds & ModOptionKind.RavaFitGenerated) != 0) labels.Add("RavaFit");
        if (labels.Count == 0) labels.Add("Option");
        return string.Join(" · ", labels);
    }

    private void RefreshCleanupCandidates()
    {
        _cleanupCandidates = [];
        _customiseCleanupSelected.Clear();
        _animationCleanupSelected.Clear();
        _cleanupFamilyFilter = string.Empty;
        _cleanupPreview = null;
        if (_selectedMod is null) return;
        try
        {
            _cleanupCandidates = _plugin.Cleanup.Inspect(_selectedMod);
            _customiseCleanupCategory = _cleanupCandidates.Select(candidate => (ModOptionCategory?)candidate.Category).Order().FirstOrDefault();
        }
        catch (Exception ex) { SetMessage(ex.Message, true); }
    }

    private void StartCleanup(PenumbraModInfo mod, ModOptionCleanupSelection[] chosen, string metadataHash)
    {
        if (chosen.Length == 0 || CleanupWriteBusy) return;
        _ = RunUiTask(async () =>
        {
            var result = await _plugin.Cleanup.RemoveOptionsAsync(mod, chosen, metadataHash).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                _plugin.Penumbra.Refresh();
                var refreshed = _plugin.Penumbra.Mods.FirstOrDefault(candidate => candidate.Directory == mod.Directory) ?? mod;
                SelectMod(refreshed);
                var summary = $"Removed {result.RemovedOptions} option(s), {result.RemovedGroups} dependent group(s), and {result.RemovedFiles} orphaned file(s).";
                if (!string.IsNullOrWhiteSpace(result.Warning)) summary += " " + result.Warning;
                SetMessage(summary, false);
            });
        });
    }

    private void StartPiercingAssignment()
    {
        if (_selectedMod is null || _customiseSelection is null || _customisePiercingBody is null) return;
        var request = new PiercingAssignmentRequest(_selectedMod, _customiseSelection.Group.StableKey, _customiseSelection.Option.StableKey, _customiseSelection.Model, _customisePiercingBody);
        _ = RunUiTask(async () =>
        {
            await _plugin.Customise.AssignPiercingsAsync(request).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                var selected = _selectedMod;
                _plugin.Penumbra.Refresh();
                if (selected is not null) SelectMod(_plugin.Penumbra.Mods.FirstOrDefault(m => m.Directory == selected.Directory) ?? selected);
                SetMessage($"Assigned {request.PiercingBody.BodyName} piercings.", false);
            });
        });
    }

    private void StartVisibilityToggles()
    {
        if (_selectedMod is null || _customiseSelection is null || _customiseSelectedParts.Count == 0) return;
        VisibilityToggleDefinition[] toggles;
        if (_customiseVisibilityMode == VisibilityCreationMode.Separate)
        {
            toggles = _customiseSelectedParts
                .OrderBy(partIndex => _customisePartColourSlots.TryGetValue(partIndex, out var slot) ? slot : int.MaxValue)
                .Select(partIndex => new VisibilityToggleDefinition(_customisePartToggleNames.TryGetValue(partIndex, out var name) ? name.Trim() : string.Empty, new[] { partIndex }))
                .ToArray();
        }
        else
        {
            toggles = new[] { new VisibilityToggleDefinition(_customiseCombinedToggleName.Trim(), _customiseSelectedParts.OrderBy(x => x).ToArray()) };
        }
        if (toggles.Length == 0 || toggles.Any(toggle => string.IsNullOrWhiteSpace(toggle.ToggleName))) return;

        var request = new VisibilityToggleBatchRequest(_selectedMod, _customiseSelection.Group.StableKey, _customiseSelection.Option.StableKey, _customiseSelection.Model, toggles);
        _ = RunUiTask(async () =>
        {
            await _plugin.Customise.AddVisibilityTogglesAsync(request).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                var selected = _selectedMod;
                _plugin.Penumbra.Refresh();
                if (selected is not null)
                {
                    var refreshed = _plugin.Penumbra.Mods.FirstOrDefault(mod => mod.Directory == selected.Directory) ?? selected;
                    SelectMod(refreshed);
                    var refreshedChoice = _outfitChoices.Values.SelectMany(choices => choices).FirstOrDefault(choice =>
                        string.Equals(choice.Group.StableKey, request.GroupKey, StringComparison.OrdinalIgnoreCase)
                        && string.Equals(choice.Option.StableKey, request.OptionKey, StringComparison.OrdinalIgnoreCase)
                        && string.Equals(choice.Model.GamePath, request.Model.GamePath, StringComparison.OrdinalIgnoreCase));
                    if (refreshedChoice is not null) SelectCustomiseModel(refreshedChoice);
                }
                SetMessage(request.Toggles.Count == 1
                    ? $"Added '{request.Toggles[0].ToggleName}' visibility toggle."
                    : $"Added {request.Toggles.Count} visibility toggles.", false);
            });
        });
    }

    private bool DrawRigChoice(string label, ref string selected, string[] races, bool includeResolved = true)
    {
        var choices = new List<(string Id, string Name)>();
        if (includeResolved) choices.Add((SkeletonLibrary.Resolved, "Penumbra-resolved game skeleton"));
        choices.Add((SkeletonLibrary.Vanilla, "Vanilla game skeleton"));
        choices.AddRange(_plugin.Skeletons.Variants.Where(v => races.All(v.RaceHashes.ContainsKey)).Select(v =>
            (v.Id, v.Name + (v.HeaderRaceAliases?.Keys.Any(races.Contains) == true ? " · authored race alias" : string.Empty))));
        var previous = selected;
        var preview = choices.FirstOrDefault(c => c.Id == previous).Name ?? "Select compatible skeleton";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo(label, preview);
        if (!combo.Success) return false;
        foreach (var choice in choices)
            if (SelectComboOption($"{choice.Name}##{choice.Id}", selected == choice.Id))
                selected = choice.Id;
        return selected != previous;
    }

    private void DrawRaceSwapTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Outfit", "Select a mod");
        using (RavaFitUiChrome.BeginCard("##RavaFitRaceSwapSourceCard"))
        {
            if (!_plugin.Penumbra.Available)
            {
                ImGui.TextUnformatted("Penumbra is not available.");
                if (ImGui.Button("Refresh Penumbra"))
                    _plugin.Penumbra.Refresh();
            }
            else if (ImGui.BeginTable("##RavaFitRaceSwapSourceFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##RaceSwapLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##RaceSwapValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Outfit", DrawModPicker);
                DrawFieldRow("Target character", DrawSwapTargetCharacterPicker);
                ImGui.EndTable();
            }
        }

        if (_document is null)
        {
            DrawMessage();
            return;
        }

        RavaFitUiChrome.DrawSectionTitle("Outfit mapping");
        using (RavaFitUiChrome.BeginCard("##RavaFitRaceSwapRowsCard"))
        {
            DrawCreatorPermissionsNotice();
            if (LalafellContentGuard.IsLalafell(GetSwapTargetIdentity()))
            {
                RavaFitUiChrome.DrawMutedWrappedText("Lalafell ports are SFW only.");
                ImGuiHelpers.ScaledDummy(5f);
            }
            DrawSwapOutfitRows();
            DrawAccessoryOutfitRows(swap: true);
            DrawRaceSwapConversionControls();
        }
    }

    private void DrawAnimationPortTab()
    {
        DrawResponsiveSegmentTabs([
            ("Port animations", _animationSubTab == AnimationSubTab.Port, (Action)(() => ActivateAnimationSubTab(AnimationSubTab.Port))),
            ("Remove sounds / VFX", _animationSubTab == AnimationSubTab.Cleanup, (Action)(() => ActivateAnimationSubTab(AnimationSubTab.Cleanup))),
        ], 150f);
        ImGuiHelpers.ScaledDummy(8f);
        if (_animationSubTab == AnimationSubTab.Cleanup) DrawAnimationCleanupTab();
        else DrawAnimationPortContent();
    }

    private void DrawAnimationCleanupTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Remove sounds / VFX", "Remove the extras you do not want.");
        using (RavaFitUiChrome.BeginCard("##RavaFitAnimationCleanupCard"))
        {
            if (ImGui.BeginTable("##AnimationCleanupSource", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##AnimationCleanupLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##AnimationCleanupValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Mod", DrawModPicker);
                ImGui.EndTable();
            }
            ImGuiHelpers.ScaledDummy(7f);
            ImGui.TextColored(ErrorColour, "This is permanent.");
            RavaFitUiChrome.DrawMutedWrappedText("Pick the Sound/VFX options you want gone. Anything tied to the animation itself is left alone.");
            ImGuiHelpers.ScaledDummy(7f);
            DrawCleanupCandidateList(_cleanupCandidates, _animationCleanupSelected, ref _animationCleanupFilter, candidate => (candidate.Kinds & (ModOptionKind.Sound | ModOptionKind.Vfx)) != 0 && (candidate.Kinds & ModOptionKind.Animation) == 0, "##AnimationCleanup");
            DrawCleanupRemovalControls(_animationCleanupSelected, "animation");
            if (_plugin.Cleanup.Busy && !string.IsNullOrWhiteSpace(_plugin.Cleanup.Status))
            {
                ImGuiHelpers.ScaledDummy(5f);
                RavaFitUiChrome.DrawMutedText(_plugin.Cleanup.Status);
            }
            DrawMessage();
        }
    }

    private void DrawAnimationPortContent()
    {
        RavaFitUiChrome.DrawSectionTitle("Animation", "Choose a mod or vanilla player animation");
        var sourceCharacters = _animationUseVanilla ? Array.Empty<CharacterRaceIdentity>() : _plugin.AnimationPort.GetSourceCharacters(_selectedMod).ToArray();
        using (RavaFitUiChrome.BeginCard("##RavaFitAnimationPortCard"))
        {
            if (!_plugin.Penumbra.Available)
            {
                ImGui.TextUnformatted("Penumbra is not available.");
                if (ImGui.Button("Refresh Penumbra")) _plugin.Penumbra.Refresh();
                return;
            }

            var useVanilla = _animationUseVanilla;
            if (ImGui.RadioButton("Mod", !useVanilla)) { _animationUseVanilla = false; RequestScrollTop(); }
            ImGui.SameLine();
            if (ImGui.RadioButton("Vanilla", useVanilla))
            {
                _animationUseVanilla = true;
                RequestScrollTop();
                StartLoadVanillaAnimationCatalogue();
            }
            ImGuiHelpers.ScaledDummy(7f);

            if (ImGui.BeginTable("##RavaFitAnimationFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##AnimationLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##AnimationValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                if (_animationUseVanilla)
                {
                    StartLoadVanillaAnimationCatalogue();
                    DrawFieldRow("Animation", DrawVanillaAnimationPicker);
                    DrawFieldRow("Base race", DrawVanillaAnimationSourcePicker);
                }
                else
                {
                    DrawFieldRow("Mod", DrawModPicker);
                    if (sourceCharacters.Length > 1) DrawFieldRow("Source", DrawAnimationSourcePicker);
                }
                DrawFieldRow("Target race / gender", DrawAnimationTargetPicker);
                DrawFieldRow("Replace animation", DrawAnimationTargetFamilyPicker);
                if (!_animationUseVanilla) DrawFieldRow("Source skeleton", DrawAnimationSourceSkeletonPicker);
                DrawFieldRow("Target skeleton", DrawAnimationSkeletonPicker);
                ImGui.EndTable();
            }
            DrawAnimationRedirectPreview();
            using (ImRaii.Disabled(_plugin.AnimationPort.Busy))
            {
                ImGui.Checkbox("Add skirt physics to animation", ref _animationSkirtPhysics);
                ImGui.Checkbox("Add tail physics to animation", ref _animationTailPhysics);
            }
            if (_animationSkirtPhysics || _animationTailPhysics)
                RavaFitUiChrome.DrawMutedWrappedText("Bakes native skirt/tail bone motion from the selected full-body clip. Requires a compatible animated target rig; this does not simulate garment mesh collisions.");
            if (_animationTailPhysics && !AnimationSkeletonService.RaceHasVisibleVanillaTail(GetAnimationTargetIdentity()))
                RavaFitUiChrome.DrawMutedWrappedText("This race has no visible vanilla tail. If the selected rig contains a usable tail chain, the baked keys can drive a modded tail weighted to that chain.");
            if (!_animationSkirtPhysics && !_animationTailPhysics)
                _animationPhysicsRigCheckRequested = false;

            RavaFitUiChrome.DrawMutedWrappedText("Retargeting normalizes scale keys to the target skeleton. Physics-only baking on the same native rig keeps authored transforms.");
            if (!_animationUseVanilla) DrawCreatorPermissionsNotice();
            if (LalafellContentGuard.IsLalafell(GetAnimationTargetIdentity()))
            {
                RavaFitUiChrome.DrawMutedWrappedText("Lalafell animation ports are SFW only. Vanilla is fine.");
                ImGuiHelpers.ScaledDummy(5f);
            }

            if (_animationUseVanilla && _vanillaAnimationLoading)
            {
                ImGuiHelpers.ScaledDummy(5f);
                RavaFitUiChrome.DrawMutedText("Loading emotes, idles, poses and movement...");
            }
            else if (!_animationUseVanilla && _selectedMod is not null && sourceCharacters.Length == 0)
            {
                ImGuiHelpers.ScaledDummy(5f);
                RavaFitUiChrome.DrawMutedText(_plugin.AnimationPort.GetPortabilityIssue(_selectedMod) ?? "No player animations found in this mod.");
            }

            ImGuiHelpers.ScaledDummy(7f);
            ImGui.Separator();
            ImGuiHelpers.ScaledDummy(7f);
            DrawAnimationPortControls();
        }
    }

    private void StartLoadVanillaAnimationCatalogue()
    {
        if (_vanillaAnimationLoadStarted || _vanillaAnimationAssets.Count > 0) return;
        _vanillaAnimationLoadStarted = true;
        _vanillaAnimationLoading = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var assets = await Task.Run(_plugin.VanillaAssets.GetAnimationAssets).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    _vanillaAnimationAssets = assets;
                    _vanillaAnimationLoading = false;
                });
            }
            catch
            {
                _uiActions.Enqueue(() => { _vanillaAnimationLoading = false; _vanillaAnimationLoadStarted = false; });
                throw;
            }
        });
    }

    private void DrawVanillaAnimationPicker()
    {
        if (_vanillaAnimationLoading)
        {
            ImGui.TextUnformatted("Loading emotes and non-combat animations...");
            return;
        }
        if (_vanillaAnimationAssets.Count == 0)
        {
            RavaFitUiChrome.DrawMutedWrappedText("No emotes, idles, poses or movement found. " + _plugin.VanillaAssets.AnimationCatalogueStatus);
            return;
        }

        if (_vanillaAnimation is null && _vanillaAnimationAssets.Count == 1)
        {
            _vanillaAnimation = _vanillaAnimationAssets[0];
            _animationSourceRaceOverride = PickDefaultVanillaAnimationSourceRace(_vanillaAnimation)?.Code;
        }
        var preview = _vanillaAnimation?.DisplayName ?? "Select emote / idle / movement...";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##VanillaAnimation", preview);
        if (!combo.Success) return;

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##VanillaAnimationFilter", "Search emote, walk, idle or pose...", ref _vanillaAnimationFilter, 128);
        ImGui.Separator();

        var visibleAnimations = _vanillaAnimationAssets.Where(asset => string.IsNullOrWhiteSpace(_vanillaAnimationFilter)
            || asset.Name.Contains(_vanillaAnimationFilter, StringComparison.CurrentCultureIgnoreCase)
            || asset.Category.Contains(_vanillaAnimationFilter, StringComparison.CurrentCultureIgnoreCase)
            || asset.SearchText.Contains(_vanillaAnimationFilter, StringComparison.CurrentCultureIgnoreCase)
            || asset.Variants.Any(variant => variant.SourceRace?.DisplayName.Contains(_vanillaAnimationFilter, StringComparison.CurrentCultureIgnoreCase) ?? false)).ToArray();
        DrawPinnedSearchResults("##VanillaAnimationResults", visibleAnimations.Length, () =>
        {
            foreach (var asset in visibleAnimations)
            {
                if (!SelectComboOption($"{asset.DisplayName}##vanilla-animation-{asset.Id}", string.Equals(asset.Id, _vanillaAnimation?.Id, StringComparison.OrdinalIgnoreCase))) continue;
                _vanillaAnimation = asset;
                _animationSourceRaceOverride = PickDefaultVanillaAnimationSourceRace(asset)?.Code;
                _vanillaAnimationFilter = string.Empty;
            }
        });
    }

    private VanillaAnimationVariant? GetSelectedVanillaAnimationVariant()
    {
        if (_vanillaAnimation is null) return null;
        if (!string.IsNullOrWhiteSpace(_animationSourceRaceOverride))
        {
            var selected = _vanillaAnimation.Variants.FirstOrDefault(variant => string.Equals(variant.SourceRaceCode, _animationSourceRaceOverride, StringComparison.OrdinalIgnoreCase));
            if (selected is not null) return selected;
        }

        var fallback = PickDefaultVanillaAnimationSourceRace(_vanillaAnimation);
        if (fallback is null) return null;
        _animationSourceRaceOverride = fallback.Code;
        return _vanillaAnimation.Variants.FirstOrDefault(variant => string.Equals(variant.SourceRaceCode, fallback.Code, StringComparison.OrdinalIgnoreCase));
    }

    private CharacterRaceIdentity? PickDefaultVanillaAnimationSourceRace(VanillaAnimationAsset asset)
    {
        if (_plugin.CharacterRace.Current is { } current
            && asset.Variants.Any(variant => string.Equals(variant.SourceRaceCode, current.Code, StringComparison.OrdinalIgnoreCase)))
            return current;

        if (asset.Variants.FirstOrDefault(variant => string.Equals(variant.SourceRaceCode, "0101", StringComparison.OrdinalIgnoreCase))?.SourceRace is { } midlanderMale)
            return midlanderMale;

        return asset.Variants.Select(variant => variant.SourceRace).FirstOrDefault(identity => identity is not null);
    }

    private void DrawVanillaAnimationSourcePicker()
    {
        if (_vanillaAnimation is null)
        {
            ImGui.TextDisabled("Select an animation");
            return;
        }
        if (_vanillaAnimation.Variants.Count == 1) _animationSourceRaceOverride = _vanillaAnimation.Variants[0].SourceRaceCode;

        var selected = GetSelectedVanillaAnimationVariant();
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##VanillaAnimationSourceRace", selected?.SourceRace?.DisplayName ?? "Select base race");
        if (!combo.Success) return;

        foreach (var variant in _vanillaAnimation.Variants)
        {
            var identity = variant.SourceRace;
            if (identity is null) continue;
            var label = $"{identity.DisplayName} ({variant.GamePaths.Count} PAP{(variant.GamePaths.Count == 1 ? string.Empty : "s")})";
            if (!SelectComboOption(label, string.Equals(selected?.SourceRaceCode, variant.SourceRaceCode, StringComparison.OrdinalIgnoreCase))) continue;
            _animationSourceRaceOverride = variant.SourceRaceCode;
        }
    }

    private CharacterRaceIdentity? GetAnimationSourceIdentity()
    {
        if (_animationUseVanilla) return GetSelectedVanillaAnimationVariant()?.SourceRace;
        var available = _plugin.AnimationPort.GetSourceCharacters(_selectedMod);
        if (CharacterRaceCatalog.FromCode(_animationSourceRaceOverride) is { } selected && available.Any(x => string.Equals(x.Code, selected.Code, StringComparison.OrdinalIgnoreCase)))
            return selected;
        return available.Count == 1 ? available[0] : null;
    }

    private CharacterRaceIdentity GetAnimationTargetIdentity()
    {
        if (CharacterRaceCatalog.FromCode(_animationTargetRaceOverride) is { } overridden) return overridden;
        if (_plugin.CharacterRace.Current is { } current) return current;
        var source = GetAnimationSourceIdentity();
        return CharacterRaceCatalog.FromCode(source?.MidlanderFallbackCode ?? "0201")!;
    }

    private void DrawAnimationSourcePicker()
    {
        var available = _plugin.AnimationPort.GetSourceCharacters(_selectedMod);
        var current = GetAnimationSourceIdentity();
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##AnimationSource", current?.DisplayName ?? "Select source");
        if (!combo.Success) return;
        foreach (var identity in available)
        {
            if (!SelectComboOption(identity.DisplayName, string.Equals(current?.Code, identity.Code, StringComparison.OrdinalIgnoreCase))) continue;
            _animationSourceRaceOverride = identity.Code;
        }
    }

    private void DrawAnimationTargetPicker()
    {
        var current = _plugin.CharacterRace.Current;
        var target = GetAnimationTargetIdentity();
        var preview = _animationTargetRaceOverride is null
            ? current is null ? $"{target.DisplayName} (fallback)" : $"Current character - {current.DisplayName}"
            : target.DisplayName;

        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##AnimationTarget", preview);
        if (!combo.Success) return;

        if (current is not null)
        {
            if (SelectComboOption($"Current character - {current.DisplayName}", _animationTargetRaceOverride is null))
            {
                _animationTargetRaceOverride = null;
                _animationTargetFamily = null;
                _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
            }
            ImGui.Separator();
        }

        foreach (var identity in CharacterRaceCatalog.All)
        {
            if (!SelectComboOption(identity.DisplayName, string.Equals(_animationTargetRaceOverride, identity.Code, StringComparison.OrdinalIgnoreCase))) continue;
            _animationTargetRaceOverride = identity.Code;
            _animationTargetFamily = null;
            _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
        }
    }

    private IReadOnlyList<string>? GetExplicitAnimationTargetPaths()
        => GetSelectedAnimationTargetPlan()?.Values.ToArray();

    private CharacterRaceIdentity GetAnimationPhysicalTargetIdentity()
    {
        var plan = GetSelectedAnimationTargetPlan();
        return plan is not null
            ? CharacterRaceCatalog.FromCode(plan.Values.Select(AnimationPathPlan.RaceCode).FirstOrDefault()) ?? GetAnimationTargetIdentity()
            : GetAnimationTargetIdentity();
    }

    private IReadOnlyList<string> GetAnimationSourceGamePaths(CharacterRaceIdentity source)
        => _animationUseVanilla ? GetSelectedVanillaAnimationVariant()?.GamePaths ?? []
            : _plugin.AnimationPort.GetSourceGamePaths(_selectedMod, source.Code);

    private void CancelAnimationTargetChoices()
    {
        _animationTargetChoicesCancellation?.Cancel();
        _animationTargetChoicesCancellation?.Dispose();
        _animationTargetChoicesCancellation = null;
        _animationTargetChoicesKey = null;
        _animationTargetChoices = null;
        _animationTargetChoicesError = null;
        _animationTargetFamily = null;
        _animationTargetFamilyFilter = string.Empty;
    }

    private void EnsureAnimationTargetChoices()
    {
        if (GetAnimationSourceIdentity() is not { } source
            || (!_animationUseVanilla && (_selectedMod is null || _plugin.AnimationPort.GetPortabilityIssue(_selectedMod) is not null)))
        {
            CancelAnimationTargetChoices();
            return;
        }

        // A source is known: populate choices in the background rather than waiting
        // until the dropdown is opened, and never query the game archive per frame.
        StartLoadVanillaAnimationCatalogue();
        if (_vanillaAnimationLoading)
        {
            CancelAnimationTargetChoices();
            return;
        }

        var target = GetAnimationTargetIdentity();
        var sourcePaths = GetAnimationSourceGamePaths(source).ToArray();
        var mod = _animationUseVanilla ? null : _selectedMod;
        var sourceKey = mod is null ? _vanillaAnimation?.Id : mod.ModRoot;
        var samePaths = _animationUseVanilla
            ? _vanillaAnimation?.Variants.FirstOrDefault(variant => variant.SourceRaceCode == target.Code)?.GamePaths.ToArray() ?? []
            : null;
        // Source metadata edits and changes to either selected race invalidate the
        // same-animation option and any previously selected replacement.
        var metadataVersion = mod is null ? 0L : File.GetLastWriteTimeUtc(Path.Combine(mod.ModRoot, "meta.json")).Ticks;
        var key = $"{_animationUseVanilla}|{sourceKey}|{metadataVersion}|{source.Code}|{target.Code}|{string.Join('|', sourcePaths)}";
        if (key == _animationTargetChoicesKey) return;
        CancelAnimationTargetChoices();
        _animationTargetChoicesKey = key;
        var cancellation = new CancellationTokenSource();
        _animationTargetChoicesCancellation = cancellation;
        var token = cancellation.Token;
        var assets = _vanillaAnimationAssets;
        _ = Task.Run(() =>
        {
            try
            {
                var choices = _plugin.AnimationPort.GetReplacementChoices(mod, sourcePaths, source.Code,
                    target.Code, samePaths, assets, token);
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested || _animationTargetChoicesKey != key) return;
                    _animationTargetChoices = choices;
                });
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            catch (Exception ex)
            {
                _uiActions.Enqueue(() =>
                {
                    if (token.IsCancellationRequested || _animationTargetChoicesKey != key) return;
                    _animationTargetChoicesError = ex.Message;
                });
            }
        }, token);
    }

    private IReadOnlyDictionary<string, string>? GetSelectedAnimationTargetPlan()
        => _animationTargetFamily is null ? _animationTargetChoices?.SameAnimationMappings
            : _animationTargetChoices?.Options.FirstOrDefault(option =>
                string.Equals(option.Asset.Id, _animationTargetFamily.Id, StringComparison.Ordinal))?.Mappings;

    private void DrawAnimationTargetFamilyPicker()
    {
        EnsureAnimationTargetChoices();
        if (_animationTargetChoices is not { } choices)
        {
            if (_animationTargetChoicesError is { } error) RavaFitUiChrome.DrawMutedWrappedText(error);
            else ImGui.TextDisabled(GetAnimationSourceIdentity() is null ? "Select a source animation" : "Checking compatible replacements...");
            return;
        }
        var canUseSame = choices.SameAnimationMappings is not null;
        if (!canUseSame && choices.Options.Count == 0)
        {
            RavaFitUiChrome.DrawMutedWrappedText("No compatible replacements on this race.");
            return;
        }

        var preview = _animationTargetFamily?.DisplayName ?? (canUseSame ? "Same animation on target race" : "Select a compatible replacement...");
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##RavaFitAnimationTargetFamily", preview);
        if (!combo.Success) return;
        if (canUseSame && SelectComboOption("Same animation on target race", _animationTargetFamily is null))
        {
            _animationTargetFamily = null;
            _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
            _animationTargetFamilyFilter = string.Empty;
        }
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##RavaFitAnimationTargetFamilyFilter", "Search compatible emote / idle / movement...", ref _animationTargetFamilyFilter, 128);
        var available = choices.Options.Where(option => string.IsNullOrWhiteSpace(_animationTargetFamilyFilter)
            || option.Asset.Name.Contains(_animationTargetFamilyFilter, StringComparison.CurrentCultureIgnoreCase)
            || option.Asset.SearchText.Contains(_animationTargetFamilyFilter, StringComparison.CurrentCultureIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##RavaFitAnimationTargetFamilyResults", available.Length, () =>
        {
            foreach (var option in available)
            {
                var asset = option.Asset;
                if (!SelectComboOption($"{asset.DisplayName}##replace-animation-{asset.Id}", string.Equals(asset.Id, _animationTargetFamily?.Id, StringComparison.Ordinal))) continue;
                _animationTargetFamily = asset;
                _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
                _animationTargetFamilyFilter = string.Empty;
            }
        });
    }

    private void DrawAnimationRedirectPreview()
    {
        if (GetSelectedAnimationTargetPlan() is not { } mappings) return;
        var target = GetAnimationTargetIdentity();
        var physical = GetAnimationPhysicalTargetIdentity();
        if (physical.Code != target.Code)
            RavaFitUiChrome.DrawMutedWrappedText($"Shared game route: {target.DisplayName} loads {physical.DisplayName} PAPs. Output uses the {physical.DisplayName} skeleton and affects all characters loading these shared paths, not only {target.DisplayName}.");
        var destinationName = _animationTargetFamily?.DisplayName ?? (_animationUseVanilla ? _vanillaAnimation?.DisplayName : null)
            ?? AnimationDestinationLabel.ExplicitName(null, mappings.Values);
        RavaFitUiChrome.DrawMutedWrappedText($"Actual replacement: {destinationName}. {mappings.Count} exact {physical.DisplayName} game PAP path(s):");
        foreach (var path in mappings.Values.Take(3)) RavaFitUiChrome.DrawMutedWrappedText(path);
        if (mappings.Count > 3)
        {
            RavaFitUiChrome.DrawMutedText($"… and {mappings.Count - 3} more (hover to review)");
            if (ImGui.IsItemHovered()) ImGui.SetTooltip(string.Join("\n", mappings.Values));
        }
        ImGuiHelpers.ScaledDummy(5f);
    }

    private void DrawAnimationSourceSkeletonPicker()
    {
        if (GetAnimationSourceIdentity() is not { } source) return;
        DrawRigChoice("##AnimationSourceRig", ref _animationSourceSkeletonId, [source.Code], includeResolved: false);
    }

    private void DrawAnimationSkeletonPicker()
    {
        var target = GetAnimationPhysicalTargetIdentity();
        var choices = _plugin.AnimationSkeletons.GetChoices(target);
        var current = choices.FirstOrDefault(x => string.Equals(x.Id, _animationSkeletonChoiceId, StringComparison.OrdinalIgnoreCase));
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##AnimationSkeleton", current?.DisplayName ?? "Select compatible skeleton");
        if (!combo.Success) return;
        foreach (var choice in choices)
        {
            if (!SelectComboOption(choice.DisplayName, string.Equals(current?.Id, choice.Id, StringComparison.OrdinalIgnoreCase))) continue;
            _animationSkeletonChoiceId = choice.Id;
        }
    }

    private void DrawAnimationPortControls()
    {
        var ready = CanPortAnimation(out var reason);
        var progress = _plugin.AnimationPort.Progress;
        if (_plugin.AnimationPort.Busy || progress.Stage is not AnimationPortStage.Idle)
        {
            if (!string.IsNullOrWhiteSpace(progress.Detail)) RavaFitUiChrome.DrawMutedText(progress.Detail);
            ImGui.ProgressBar(progress.Progress, new Vector2(-1, 0), string.Empty);
            ImGuiHelpers.ScaledDummy(5f);
        }
        else if (!ready && !string.IsNullOrWhiteSpace(reason))
        {
            RavaFitUiChrome.DrawMutedText(reason);
            ImGuiHelpers.ScaledDummy(5f);
        }

        using (ImRaii.Disabled(!ready || _plugin.AnimationPort.Busy))
        {
            if (ImGui.Button(_plugin.AnimationPort.Busy ? "Working..." : "Port animations", new Vector2(-1, 36f * ImGuiHelpers.GlobalScale)))
                StartAnimationPort();
        }
        DrawMessage();
    }

    private SecondaryMotionOptions RequestedAnimationPhysics()
        => (_animationSkirtPhysics ? SecondaryMotionOptions.Skirt : SecondaryMotionOptions.None)
            | (_animationTailPhysics ? SecondaryMotionOptions.Tail : SecondaryMotionOptions.None);

    private string? AnimationPhysicsPreflight(CharacterRaceIdentity target)
    {
        var requested = RequestedAnimationPhysics();
        if (requested == SecondaryMotionOptions.None) return null;
        string key = target.Code + "|" + _animationSkeletonChoiceId;
        if (!_animationPhysicsRigCheckRequested || _animationPhysicsRigKey != key || _animationPhysicsRigCheck is null)
        {
            _animationPhysicsRigCheckRequested = true;
            _animationPhysicsRigKey = key;
            string choice = _animationSkeletonChoiceId;
            _animationPhysicsRigCheck = Task.Run(() => _plugin.AnimationSkeletons.InspectSecondaryMotionAsync(target, choice));
        }
        if (!_animationPhysicsRigCheck.IsCompletedSuccessfully)
            return "Checking the selected native physics chains...";
        var result = _animationPhysicsRigCheck.Result;
        return result.Error is { } error ? "Could not check the selected physics rig: " + error
            : AnimationSkeletonService.SecondaryMotionIssue(requested, result.Chains, target);
    }

    private bool CanPortAnimation(out string reason)
    {
        if (_animationUseVanilla)
        {
            if (_vanillaAnimation is null)
            {
                reason = _vanillaAnimationLoading ? "Building the vanilla player-animation catalogue." : "Select a vanilla player animation.";
                return false;
            }
            var variant = GetSelectedVanillaAnimationVariant();
            if (variant?.SourceRace is null || variant.GamePaths.Count == 0
                || variant.GamePaths.Any(path => !XivAnimationSkeletonIdentity.IsHumanPlayerAnimationPapGamePath(path)))
            {
                reason = "Choose one of the base-race variants available for this animation.";
                return false;
            }
        }
        else
        {
            if (_selectedMod is null)
            {
                reason = "Select a mod.";
                return false;
            }
            if (_plugin.AnimationPort.GetPortabilityIssue(_selectedMod) is { } portabilityIssue)
            {
                reason = portabilityIssue;
                return false;
            }
        }
        if (GetAnimationSourceIdentity() is null)
        {
            reason = _animationUseVanilla ? "Choose the base race for this vanilla animation." : (_plugin.AnimationPort.GetSourceCharacters(_selectedMod).Count > 1 ? "Choose the source character." : "No human animations found.");
            return false;
        }
        if (!_animationUseVanilla && GetAnimationSourceIdentity() is { } authored && !_plugin.Skeletons.Supports(_animationSourceSkeletonId, [authored.Code]))
        {
            reason = "Choose a source skeleton for the authored race.";
            return false;
        }
        var target = GetAnimationPhysicalTargetIdentity();
        if (!_plugin.AnimationSkeletons.GetChoices(target).Any(x => string.Equals(x.Id, _animationSkeletonChoiceId, StringComparison.OrdinalIgnoreCase)))
        {
            reason = "Choose a target skeleton.";
            return false;
        }
        if (AnimationPhysicsPreflight(target) is { } physicsIssue)
        {
            reason = physicsIssue;
            return false;
        }
        if (GetSelectedAnimationTargetPlan() is null)
        {
            reason = _animationTargetChoicesError ?? (_animationTargetChoices is null
                ? "Checking compatible replacements..."
                : _animationTargetChoices.Options.Count > 0
                    ? "Choose a compatible replacement animation."
                    : _animationTargetChoices.SameAnimationIssue);
            return false;
        }
        reason = string.Empty;
        return true;
    }

    private void StartAnimationPort()
    {
        EnsureAnimationTargetChoices();
        if (GetSelectedAnimationTargetPlan() is null || GetAnimationSourceIdentity() is not { } source) return;
        var target = GetAnimationPhysicalTargetIdentity();
        var requestedActor = GetAnimationTargetIdentity();
        var destinationLabel = _animationTargetFamily?.DisplayName ?? (_animationUseVanilla ? _vanillaAnimation?.DisplayName : null);
        var routes = _animationTargetFamily is null ? null : _animationTargetChoices?.Options.FirstOrDefault(option =>
            string.Equals(option.Asset.Id, _animationTargetFamily.Id, StringComparison.Ordinal))?.RouteRequests;
        var skeleton = _animationSkeletonChoiceId;
        var authoredSkeleton = _animationSourceSkeletonId;
        var targetPaths = GetExplicitAnimationTargetPaths()?.ToArray();
        var secondaryMotion = (_animationSkirtPhysics ? RavaFit.Core.Animation.SecondaryMotionOptions.Skirt : RavaFit.Core.Animation.SecondaryMotionOptions.None)
            | (_animationTailPhysics ? RavaFit.Core.Animation.SecondaryMotionOptions.Tail : RavaFit.Core.Animation.SecondaryMotionOptions.None);
        if (_animationUseVanilla)
        {
            if (_vanillaAnimation is null || GetSelectedVanillaAnimationVariant() is not { } variant) return;
            var gamePaths = variant.GamePaths.ToArray();
            var familyName = _vanillaAnimation.Name;
            _ = RunUiTask(async () =>
            {
                var result = await _plugin.AnimationPort.PortVanillaAsync(gamePaths, source, target, skeleton, familyName, targetPaths, secondaryMotion: secondaryMotion, targetDisplayName: destinationLabel, requestedTargetCharacter: requestedActor, routeRequests: routes).ConfigureAwait(false);
                _uiActions.Enqueue(() => SetMessage($"Created '{result.ModName}'." + (result.SkirtTracks + result.TailTracks > 0
                    ? $" Baked {result.SkirtTracks} skirt and {result.TailTracks} tail transform tracks."
                        + (result.SecondaryMotionPartialPaps > 0 ? $" {result.SecondaryMotionPartialPaps} PAP(s) lacked one or more supported motion channels (e.g. upper-body companion)." : "") : ""), false));
            });
            return;
        }
        if (_selectedMod is null) return;
        var mod = _selectedMod;
        _ = RunUiTask(async () =>
        {
            var result = await _plugin.AnimationPort.PortAsync(mod, source, target, skeleton, targetPaths, sourceSkeletonChoiceId: authoredSkeleton, secondaryMotion: secondaryMotion, targetDisplayName: destinationLabel, requestedTargetCharacter: requestedActor, routeRequests: routes).ConfigureAwait(false);
            _uiActions.Enqueue(() => SetMessage($"Created '{result.ModName}'." + (result.SkirtTracks + result.TailTracks > 0
                    ? $" Baked {result.SkirtTracks} skirt and {result.TailTracks} tail transform tracks."
                        + (result.SecondaryMotionPartialPaps > 0 ? $" {result.SecondaryMotionPartialPaps} PAP(s) lacked one or more supported motion channels (e.g. upper-body companion)." : "") : ""), false));
        });
    }

    private CharacterRaceIdentity GetSwapTargetIdentity()
    {
        if (CharacterRaceCatalog.FromCode(_swapTargetRaceOverride) is { } overridden)
            return overridden;
        if (_plugin.CharacterRace.Current is { } current)
            return current;

        var sourceCode = _swapRows.Values
            .Select(row => row.Selection is null ? null : GetModelRaceCode(row.Selection.Model.GamePath))
            .FirstOrDefault(code => !string.IsNullOrWhiteSpace(code));
        var source = CharacterRaceCatalog.FromCode(sourceCode);
        return CharacterRaceCatalog.FromCode(source?.MidlanderFallbackCode ?? "0201")!;
    }

    private void DrawSwapTargetCharacterPicker()
    {
        var current = _plugin.CharacterRace.Current;
        var target = GetSwapTargetIdentity();
        var preview = _swapTargetRaceOverride is null
            ? current is null ? $"{target.DisplayName} (fallback)" : $"Current character - {current.DisplayName}"
            : target.DisplayName;

        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##RaceSwapTargetCharacter", preview);
        if (!combo.Success)
            return;

        if (current is not null)
        {
            if (SelectComboOption($"Current character - {current.DisplayName}", _swapTargetRaceOverride is null))
            {
                _swapTargetRaceOverride = null;
                OnSwapTargetCharacterChanged();
            }
            ImGui.Separator();
        }

        foreach (var identity in CharacterRaceCatalog.All)
        {
            if (!SelectComboOption(identity.DisplayName, string.Equals(_swapTargetRaceOverride, identity.Code, StringComparison.OrdinalIgnoreCase)))
                continue;
            _swapTargetRaceOverride = identity.Code;
            OnSwapTargetCharacterChanged();
        }
    }

    private void OnSwapTargetCharacterChanged()
    {
        var target = GetSwapTargetIdentity();
        foreach (var row in _swapRows.Values)
            if (row.Target is not null && !IsValidSwapTargetVariant(row.Target, row.Slot, target, GetModelGender(row)))
                row.Target = null;
    }

    private void DrawSwapOutfitRows()
    {
        if (ImGui.GetContentRegionAvail().X < 920f * ImGuiHelpers.GlobalScale)
        {
            DrawSwapOutfitRowsNarrow();
            return;
        }

        const ImGuiTableFlags flags = ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.RowBg | ImGuiTableFlags.BordersInnerV | ImGuiTableFlags.NoSavedSettings;
        if (!ImGui.BeginTable("##RavaFitRaceSwapMapping", 5, flags))
            return;

        ImGui.TableSetupColumn("Refit", ImGuiTableColumnFlags.WidthFixed, 54f * ImGuiHelpers.GlobalScale);
        ImGui.TableSetupColumn("Slot", ImGuiTableColumnFlags.WidthFixed, 72f * ImGuiHelpers.GlobalScale);
        ImGui.TableSetupColumn("Selection", ImGuiTableColumnFlags.WidthStretch, 1.55f);
        ImGui.TableSetupColumn("Source", ImGuiTableColumnFlags.WidthStretch, 1f);
        ImGui.TableSetupColumn("Target", ImGuiTableColumnFlags.WidthStretch, 1f);
        ImGui.TableHeadersRow();

        foreach (var slot in BodySlots.All)
        {
            var row = _swapRows[slot];
            ImGui.TableNextRow();
            ImGui.TableNextColumn();
            var enabled = row.Enabled;
            using (ImRaii.Disabled(row.Selection is null))
            {
                if (ImGui.Checkbox($"##SwapRefit_{slot}", ref enabled))
                    row.Enabled = enabled;
            }
            ImGui.TableNextColumn();
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted(slot);
            ImGui.TableNextColumn();
            DrawSwapSelectionCell(row);
            ImGui.TableNextColumn();
            DrawSwapBodyCell(row, isTarget: false);
            ImGui.TableNextColumn();
            DrawSwapBodyCell(row, isTarget: true);
        }

        ImGui.EndTable();
    }

    private void DrawSwapOutfitRowsNarrow()
    {
        foreach (var slot in BodySlots.All)
        {
            var row = _swapRows[slot];
            ImGui.PushID($"swap-narrow-{slot}");
            ImGui.Separator();
            var enabled = row.Enabled;
            using (ImRaii.Disabled(row.Selection is null))
            {
                if (ImGui.Checkbox("Refit", ref enabled)) row.Enabled = enabled;
            }
            ImGui.SameLine();
            ImGui.TextUnformatted(slot);
            if (ImGui.BeginTable("##fields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##label", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##value", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Selection", () => DrawSwapSelectionCell(row));
                DrawFieldRow("Source", () => DrawSwapBodyCell(row, false));
                DrawFieldRow("Target", () => DrawSwapBodyCell(row, true));
                ImGui.EndTable();
            }
            ImGui.PopID();
            ImGuiHelpers.ScaledDummy(4f);
        }
        ImGui.Separator();
    }

    private void DrawSwapSelectionCell(OutfitRowState row)
    {
        var choices = _outfitChoices[row.Slot];
        var preview = row.Selection?.Label ?? (choices.Count == 0 ? "No model options" : "Select option");
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo($"##SwapSelection_{row.Slot}", preview);
        if (!combo.Success)
            return;
        if (choices.Count == 0)
        {
            RavaFitUiChrome.DrawMutedText("No options found for this slot.");
            return;
        }

        foreach (var choice in choices)
        {
            if (!SelectComboOption(choice.Label + "##Swap" + choice.Identity, string.Equals(row.Selection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)))
                continue;
            SetSwapSelection(row, choice);
        }
    }

    private void DrawSwapBodyCell(OutfitRowState row, bool isTarget)
    {
        var target = GetSwapTargetIdentity();
        var sourceRaceCode = row.Selection is null ? null : GetModelRaceCode(row.Selection.Model.GamePath);
        var sourceGender = CharacterRaceCatalog.FromCode(sourceRaceCode)?.Gender;
        var sourceIdentity = CharacterRaceCatalog.FromCode(sourceRaceCode);
        var available = _plugin.Bodies.ForSlot(row.Slot)
            .Where(item => isTarget
                ? IsValidSwapTargetVariant(item, row.Slot, target, sourceGender)
                : IsValidSwapSourceVariant(item, row.Slot, sourceIdentity, target))
            .ToArray();
        var current = isTarget ? row.Target : row.Source;
        if (current is not null && !_plugin.Bodies.IsEnabled(current))
        {
            if (isTarget) row.Target = null;
            else
            {
                row.Source = null;
                row.SourceUserOverride = false;
                row.SourceInferred = false;
                row.SourceAutoPriority = 0;
            }
            current = null;
        }
        var preview = current is null ? (!isTarget && row.Analysing ? "Checking..." : "Select body") : BodyPickerLabel(current);
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo($"##Swap{(isTarget ? "Target" : "Source")}_{row.Slot}", preview);
        if (!combo.Success)
            return;

        var bodyFilterOwner = $"Swap:{(isTarget ? "Target" : "Source")}:{row.Slot}";
        if (!string.Equals(_bodyFilterOwner, bodyFilterOwner, StringComparison.Ordinal))
        {
            _bodyFilterOwner = bodyFilterOwner;
            _bodyFilter = string.Empty;
            _bodyPickerFamily = AllBodyFamilies;
        }

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint($"##SwapBodyFilter_{(isTarget ? "Target" : "Source")}_{row.Slot}", "Search bodies...", ref _bodyFilter, 128);
        ImGui.Separator();
        var visibleBodies = FilterByBodyFamily(bodyFilterOwner, available, ref _bodyPickerFamily).Where(v => string.IsNullOrWhiteSpace(_bodyFilter)
            || v.DisplayBodyName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)
            || v.DisplayVariantName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults($"##SwapBodyResults_{(isTarget ? "Target" : "Source")}_{row.Slot}", visibleBodies.Length, () =>
        {
            foreach (var item in visibleBodies)
            {
                var text = $"{BodyPickerLabel(item)}##{_plugin.Bodies.BodyKey(item)}:{item.VariantId}";
                if (!SelectComboOption(text, current == item))
                    continue;
                if (isTarget)
                {
                    row.Target = item;
                }
                else
                {
                    row.Source = item;
                    row.SourceUserOverride = true;
                    row.SourceInferred = false;
                    row.SourceAutoPriority = 100;
                }
                _bodyFilter = string.Empty;
            }
        });

        if (available.Length == 0)
        {
            var needsTargetSmallclothes = isTarget && CharacterRaceCatalog.RequiresSmallclothesTarget(sourceGender, target, row.Slot);
            var needsSourceSmallclothes = !isTarget && sourceIdentity is not null && CharacterRaceCatalog.RequiresSmallclothesSource(sourceIdentity, target.Gender, row.Slot);
            RavaFitUiChrome.DrawMutedText(needsTargetSmallclothes
                ? "No SFW male legs are loaded for this target."
                : needsSourceSmallclothes
                    ? "No SFW male legs are loaded for this source."
                    : "No bodies found.");
        }
    }

    private void DrawCreatorPermissionsNotice()
    {
        if (_document is null) return;
        var creator = string.IsNullOrWhiteSpace(_document.Author) ? "the original creator" : _document.Author;
        RavaFitUiChrome.DrawMutedWrappedText($"Credit stays with {creator}. Check their permissions before sharing this port.");
        ImGuiHelpers.ScaledDummy(5f);
    }

    private void DrawSourceFields()
    {
        if (!ImGui.BeginTable("##RavaFitSourceFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            return;

        ImGui.TableSetupColumn("##SourceLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
        ImGui.TableSetupColumn("##SourceValue", ImGuiTableColumnFlags.WidthStretch, 1f);
        DrawFieldRow("Outfit", DrawModPicker);
        ImGui.EndTable();
    }

    private static void DrawFieldRow(string label, Action drawControl)
    {
        ImGui.TableNextRow();
        ImGui.TableNextColumn();
        ImGui.AlignTextToFramePadding();
        ImGui.TextWrapped(label);
        ImGui.TableNextColumn();
        drawControl();
    }

    private void DrawModPicker()
    {
        if (_selectedMod is null && _plugin.Penumbra.Mods.Count == 1) SelectMod(_plugin.Penumbra.Mods[0]);
        ImGui.SetNextItemWidth(-1);
        var preview = _selectedMod?.Name ?? "Select a mod";
        using var combo = ImRaii.Combo("##Mod", preview);
        if (!combo.Success)
            return;

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##ModFilter", "Search mods...", ref _modFilter, 128);
        ImGui.Separator();

        var visibleMods = _plugin.Penumbra.Mods.Where(m => string.IsNullOrWhiteSpace(_modFilter) || m.Name.Contains(_modFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##ModResults", visibleMods.Length, () =>
        {
            foreach (var mod in visibleMods)
            {
                var selected = _selectedMod?.Directory == mod.Directory;
                if (SelectComboOption(mod.Name, selected))
                    SelectMod(mod);
            }
        });
    }

    private void DrawAccessoryOutfitRows(bool swap)
    {
        var choicesMap = _accessoryChoices;
        if (!choicesMap.Values.Any(choices => choices.Count > 0)) return;
        var rows = swap ? _swapAccessoryRows : _accessoryRows;
        ImGuiHelpers.ScaledDummy(8f);
        RavaFitUiChrome.DrawSectionTitle("Accessory garments", "Accessories use body shapes for fitting only. Choosing support bodies does not convert another outfit piece.");
        foreach (var slot in AccessoryModelSlots.All.Where(slot => choicesMap[slot].Count > 0))
        {
            var row = rows[slot];
            ImGui.PushID($"{(swap ? "swap" : "convert")}-accessory-{slot}");
            if (ImGui.GetContentRegionAvail().X < 460f * ImGuiHelpers.GlobalScale)
            {
                var enabled = row.Enabled;
                using (ImRaii.Disabled(row.Selection is null)) if (ImGui.Checkbox($"Refit {slot}", ref enabled)) row.Enabled = enabled;
                DrawAccessorySelectionCell(row, swap);
            }
            else if (ImGui.BeginTable("##AccessoryRow", 3, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##enable", ImGuiTableColumnFlags.WidthFixed, MathF.Min(58f * ImGuiHelpers.GlobalScale, ImGui.GetContentRegionAvail().X * 0.19f));
                ImGui.TableSetupColumn("##slot", ImGuiTableColumnFlags.WidthFixed, MathF.Min(90f * ImGuiHelpers.GlobalScale, ImGui.GetContentRegionAvail().X * 0.23f));
                ImGui.TableSetupColumn("##selection", ImGuiTableColumnFlags.WidthStretch, 1f);
                ImGui.TableNextRow(); ImGui.TableNextColumn();
                var enabled = row.Enabled;
                using (ImRaii.Disabled(row.Selection is null)) if (ImGui.Checkbox("Refit", ref enabled)) row.Enabled = enabled;
                ImGui.TableNextColumn(); ImGui.AlignTextToFramePadding(); ImGui.TextWrapped(slot);
                ImGui.TableNextColumn(); DrawAccessorySelectionCell(row, swap);
                ImGui.EndTable();
            }
            if (row.Analysing) RavaFitUiChrome.DrawMutedText("Checking fit...");
            else if (row.Analysis is not null)
            {
                var required = string.Join(" + ", row.Analysis.Slots.Values.Where(e => e.Primary || e.Recommended).OrderByDescending(e => e.Primary).Select(e => e.Slot).Distinct(StringComparer.OrdinalIgnoreCase));
                RavaFitUiChrome.DrawMutedText($"Fits against {row.Analysis.PrimarySlot}{(string.IsNullOrWhiteSpace(required) ? string.Empty : $" · uses {required}")}");
                DrawAccessorySupportBodies(row, swap);
            }
            else if (!string.IsNullOrWhiteSpace(row.Status)) RavaFitUiChrome.DrawMutedWrappedText(row.Status);
            ImGui.PopID();
        }
    }

    private void DrawAccessorySelectionCell(AccessoryOutfitRowState row, bool swap)
    {
        var choices = _accessoryChoices[row.Slot];
        var preview = row.Selection?.Label ?? "Select option";
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##AccessorySelection", preview);
        if (!combo.Success) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##AccessorySelectionFilter", "Search options...", ref _selectionFilter, 128);
        ImGui.Separator();
        var visible = choices.Where(choice => string.IsNullOrWhiteSpace(_selectionFilter) || choice.Label.Contains(_selectionFilter, StringComparison.OrdinalIgnoreCase) || choice.Model.FileName.Contains(_selectionFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##AccessorySelectionResults", visible.Length, () =>
        {
            foreach (var choice in visible)
            {
                if (!SelectComboOption(choice.Label + "##" + choice.Identity, string.Equals(row.Selection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase))) continue;
                SetAccessorySelection(row, choice, swap); _selectionFilter = string.Empty;
            }
        });
    }

    private void DrawAccessorySupportBodies(AccessoryOutfitRowState row, bool swap)
    {
        if (row.Selection is null || row.Analysis is null) return;

        var required = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { row.Analysis.PrimarySlot };
        foreach (var evidence in row.Analysis.Slots.Values.Where(evidence => evidence.Primary || evidence.Recommended))
            required.Add(evidence.Slot);

        ImGuiHelpers.ScaledDummy(5f);
        ImGui.PushID($"AccessorySupport_{(swap ? "Swap" : "Convert")}_{row.Slot}");
        if (ImGui.GetContentRegionAvail().X < 520f * ImGuiHelpers.GlobalScale)
        {
            foreach (var bodySlot in BodySlots.All.Where(required.Contains))
            {
                ImGui.PushID(bodySlot);
                ImGui.TextWrapped(bodySlot + " support");
                ImGui.BeginGroup();
                RavaFitUiChrome.DrawMutedText("Source");
                DrawAccessoryBodyCell(row, bodySlot, isTarget: false, swap);
                RavaFitUiChrome.DrawMutedText("Target");
                DrawAccessoryBodyCell(row, bodySlot, isTarget: true, swap);
                ImGui.EndGroup();
                ImGui.PopID();
            }
        }
        else if (ImGui.BeginTable("##AccessorySupportBodies", 3, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings | ImGuiTableFlags.RowBg))
        {
            ImGui.TableSetupColumn("Support", ImGuiTableColumnFlags.WidthFixed, MathF.Min(90f * ImGuiHelpers.GlobalScale, ImGui.GetContentRegionAvail().X * 0.23f));
            ImGui.TableSetupColumn("Source", ImGuiTableColumnFlags.WidthStretch, 1f);
            ImGui.TableSetupColumn("Target", ImGuiTableColumnFlags.WidthStretch, 1f);
            ImGui.TableHeadersRow();
            foreach (var bodySlot in BodySlots.All.Where(required.Contains))
            {
                ImGui.PushID(bodySlot);
                ImGui.TableNextRow();
                ImGui.TableNextColumn(); ImGui.AlignTextToFramePadding(); ImGui.TextWrapped(bodySlot);
                ImGui.TableNextColumn(); DrawAccessoryBodyCell(row, bodySlot, isTarget: false, swap);
                ImGui.TableNextColumn(); DrawAccessoryBodyCell(row, bodySlot, isTarget: true, swap);
                ImGui.PopID();
            }
            ImGui.EndTable();
        }
        ImGui.PopID();
    }

    private void DrawAccessoryBodyCell(AccessoryOutfitRowState row, string bodySlot, bool isTarget, bool swap)
    {
        if (row.Selection is null) return;
        if (!swap && !isTarget && _convertUseVanilla)
        {
            ImGui.SetNextItemWidth(-1);
            using (ImRaii.Disabled(true))
                ImGui.InputText($"##AccessoryVanillaSource_{row.Slot}_{bodySlot}", ref _vanillaSourceDisplay, 64, ImGuiInputTextFlags.ReadOnly);
            return;
        }

        var sourceRaceCode = GetModelRaceCode(row.Selection.Model.GamePath);
        var sourceIdentity = CharacterRaceCatalog.FromCode(sourceRaceCode);
        var sourceGender = sourceIdentity?.Gender;
        var swapTarget = GetSwapTargetIdentity();
        var available = _plugin.Bodies.ForSlot(bodySlot)
            .Where(item => swap
                ? isTarget
                    ? IsValidSwapTargetVariant(item, bodySlot, swapTarget, sourceGender)
                    : IsValidSwapSourceVariant(item, bodySlot, sourceIdentity, swapTarget)
                : CharacterRaceCatalog.StandardBodySupports(item, sourceRaceCode))
            .ToArray();

        var current = isTarget ? row.Targets[bodySlot] : EffectiveAccessorySource(row, bodySlot, swap);
        if (current is not null && !_plugin.Bodies.IsEnabled(current))
        {
            if (isTarget) row.Targets[bodySlot] = null;
            else
            {
                row.Sources[bodySlot] = null;
                row.SourceUserOverrides.Remove(bodySlot);
            }
            current = null;
        }

        var preview = current is null ? (isTarget ? "Select target" : "Select source") : BodyPickerLabel(current);
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo($"##Accessory{(isTarget ? "Target" : "Source")}_{bodySlot}", preview);
        if (!combo.Success) return;

        if (!isTarget && row.SourceUserOverrides.Contains(bodySlot)
            && SelectComboOption("Automatic (outfit body)", false))
        {
            row.SourceUserOverrides.Remove(bodySlot);
            row.Sources[bodySlot] = row.Analysis?.SourceMatches.GetValueOrDefault(bodySlot)?.Variant;
            _bodyFilter = string.Empty;
        }
        var bodyFilterOwner = $"Accessory:{(swap ? "Swap" : "Convert")}:{row.Slot}:{bodySlot}:{(isTarget ? "Target" : "Source")}";
        if (!string.Equals(_bodyFilterOwner, bodyFilterOwner, StringComparison.Ordinal))
        {
            _bodyFilterOwner = bodyFilterOwner;
            _bodyFilter = string.Empty;
            _bodyPickerFamily = AllBodyFamilies;
        }

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint($"##AccessoryBodyFilter_{(isTarget ? "Target" : "Source")}_{bodySlot}", "Search bodies...", ref _bodyFilter, 128);
        ImGui.Separator();
        var visibleBodies = FilterByBodyFamily(bodyFilterOwner, available, ref _bodyPickerFamily).Where(v => string.IsNullOrWhiteSpace(_bodyFilter)
            || v.DisplayBodyName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)
            || v.DisplayVariantName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults($"##AccessoryBodyResults_{(isTarget ? "Target" : "Source")}_{bodySlot}", visibleBodies.Length, () =>
        {
            foreach (var item in visibleBodies)
            {
                var label = $"{BodyPickerLabel(item)}##{_plugin.Bodies.BodyKey(item)}:{item.VariantId}";
                if (!SelectComboOption(label, current == item)) continue;

                if (isTarget)
                {
                    row.Targets[bodySlot] = item;
                }
                else
                {
                    row.Sources[bodySlot] = item;
                    row.SourceUserOverrides.Add(bodySlot);
                }
                _bodyFilter = string.Empty;
            }
        });

        if (available.Length == 0)
            RavaFitUiChrome.DrawMutedText("No compatible bodies found.");
    }

    private IReadOnlyList<string> GetOutfitSupportConsumers(string supportSlot)
    {
        var consumers = new List<string>();
        foreach (var row in _outfitRows.Values)
        {
            if (!row.Enabled || row.Selection is null || row.Analysis is null || string.Equals(row.Slot, supportSlot, StringComparison.OrdinalIgnoreCase)) continue;
            if (!row.Analysis.Slots.TryGetValue(supportSlot, out var evidence) || (!evidence.Primary && !evidence.Recommended)) continue;
            consumers.Add(row.Slot);
        }
        return consumers.Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(value => value, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private void DrawOutfitSupportNotices()
    {
        foreach (var row in _outfitRows.Values.Where(value => value.Enabled && value.Selection is not null && value.Analysis is not null))
        {
            var support = BodySlots.All.Where(slot => !string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase)
                && row.Analysis!.Slots.TryGetValue(slot, out var evidence) && (evidence.Primary || evidence.Recommended)).ToArray();
            if (support.Length == 0) continue;
            ImGuiHelpers.ScaledDummy(4f);
            var names = string.Join(" and ", support.Select(slot => slot.ToLowerInvariant()));
            var shapeWord = support.Length == 1 ? "body shape" : "body shapes";
            var pieceWord = support.Length == 1 ? "outfit piece" : "outfit pieces";
            ImGui.PushStyleColor(ImGuiCol.Text, WarningColour);
            ImGui.TextWrapped($"{row.Slot} needs the {names} {shapeWord} to fit properly.");
            ImGui.PopStyleColor();
            RavaFitUiChrome.DrawMutedWrappedText(_convertUseVanilla
                ? $"Choose the {names} target body below. This is only a fitting reference. It won't convert the {names} {pieceWord}."
                : $"Choose the {names} source and target bodies below. These are only fitting references. They won't convert the {names} {pieceWord}.");
        }
    }

    private void DrawOutfitRows()
    {
        if (ImGui.GetContentRegionAvail().X < 920f * ImGuiHelpers.GlobalScale)
        {
            DrawOutfitRowsNarrow();
            return;
        }

        const ImGuiTableFlags flags = ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.RowBg | ImGuiTableFlags.BordersInnerV | ImGuiTableFlags.NoSavedSettings;
        if (!ImGui.BeginTable("##RavaFitOutfitMapping", 5, flags))
            return;

        ImGui.TableSetupColumn("Refit", ImGuiTableColumnFlags.WidthFixed, 54f * ImGuiHelpers.GlobalScale);
        ImGui.TableSetupColumn("Slot", ImGuiTableColumnFlags.WidthFixed, 72f * ImGuiHelpers.GlobalScale);
        ImGui.TableSetupColumn("Selection", ImGuiTableColumnFlags.WidthStretch, 1.55f);
        ImGui.TableSetupColumn("Source", ImGuiTableColumnFlags.WidthStretch, 1f);
        ImGui.TableSetupColumn("Target", ImGuiTableColumnFlags.WidthStretch, 1f);
        ImGui.TableHeadersRow();

        foreach (var slot in BodySlots.All)
        {
            var row = _outfitRows[slot];
            var supportFor = GetOutfitSupportConsumers(slot);
            ImGui.TableNextRow();
            if (supportFor.Count > 0)
                ImGui.TableSetBgColor(ImGuiTableBgTarget.RowBg0, ImGui.GetColorU32(new Vector4(0.52f, 0.36f, 0.78f, 0.16f)));
            ImGui.TableNextColumn();
            var enabled = row.Enabled;
            using (ImRaii.Disabled(row.Selection is null))
            {
                if (ImGui.Checkbox($"##Refit_{slot}", ref enabled))
                    row.Enabled = enabled;
            }

            ImGui.TableNextColumn();
            ImGui.AlignTextToFramePadding();
            ImGui.TextUnformatted(slot);
            if (supportFor.Count > 0)
            {
                ImGui.TextColored(WarningColour, "Fit support");
                if (ImGui.IsItemHovered())
                    ImGui.SetTooltip($"Used to fit {string.Join(", ", supportFor)}. This does not convert the {slot} outfit piece.");
            }

            ImGui.TableNextColumn();
            DrawOutfitSelectionCell(row);

            ImGui.TableNextColumn();
            DrawOutfitBodyCell(row, isTarget: false);

            ImGui.TableNextColumn();
            DrawOutfitBodyCell(row, isTarget: true);
        }

        ImGui.EndTable();
        DrawOutfitSupportNotices();
    }

    private void DrawOutfitRowsNarrow()
    {
        foreach (var slot in BodySlots.All)
        {
            var row = _outfitRows[slot];
            var supportFor = GetOutfitSupportConsumers(slot);
            ImGui.PushID($"outfit-narrow-{slot}");
            ImGui.Separator();
            var enabled = row.Enabled;
            using (ImRaii.Disabled(row.Selection is null))
            {
                if (ImGui.Checkbox("Refit", ref enabled)) row.Enabled = enabled;
            }
            ImGui.SameLine();
            ImGui.TextUnformatted(slot);
            if (supportFor.Count > 0)
            {
                ImGui.PushStyleColor(ImGuiCol.Text, WarningColour);
                ImGui.TextWrapped($"Fit support for {string.Join(", ", supportFor)}");
                ImGui.PopStyleColor();
            }
            if (ImGui.BeginTable("##fields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##label", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##value", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Selection", () => DrawOutfitSelectionCell(row));
                DrawFieldRow("Source", () => DrawOutfitBodyCell(row, false));
                DrawFieldRow("Target", () => DrawOutfitBodyCell(row, true));
                ImGui.EndTable();
            }
            ImGui.PopID();
            ImGuiHelpers.ScaledDummy(4f);
        }
        ImGui.Separator();
        DrawOutfitSupportNotices();
    }

    private void DrawOutfitSelectionCell(OutfitRowState row)
    {
        var choices = _outfitChoices[row.Slot];
        var preview = row.Selection?.Label ?? (choices.Count == 0 ? "No model options" : "Select option");
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo($"##Selection_{row.Slot}", preview);
        if (!combo.Success)
            return;

        if (choices.Count == 0)
        {
            RavaFitUiChrome.DrawMutedText("No options found for this slot.");
            return;
        }

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint($"##SelectionFilter_{row.Slot}", "Search options...", ref _selectionFilter, 128);
        ImGui.Separator();
        var visibleChoices = choices.Where(choice => string.IsNullOrWhiteSpace(_selectionFilter)
            || choice.Group.Name.Contains(_selectionFilter, StringComparison.OrdinalIgnoreCase)
            || choice.Option.Name.Contains(_selectionFilter, StringComparison.OrdinalIgnoreCase)
            || choice.Model.FileName.Contains(_selectionFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults($"##SelectionResults_{row.Slot}", visibleChoices.Length, () =>
        {
            foreach (var choice in visibleChoices)
            {
                if (!SelectComboOption(choice.Label + "##" + choice.Identity, string.Equals(row.Selection?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)))
                    continue;
                SetOutfitSelection(row, choice);
                _selectionFilter = string.Empty;
            }
        });
    }

    private void DrawOutfitBodyCell(OutfitRowState row, bool isTarget)
    {
        if (!isTarget && _convertUseVanilla)
        {
            ImGui.SetNextItemWidth(-1);
            using (ImRaii.Disabled(true))
                ImGui.InputText($"##VanillaSource_{row.Slot}", ref _vanillaSourceDisplay, 64, ImGuiInputTextFlags.ReadOnly);
            return;
        }

        var raceCode = GetOutfitContextRaceCode(row);
        var available = _plugin.Bodies.ForSlot(row.Slot).Where(item => CharacterRaceCatalog.StandardBodySupports(item, raceCode)).ToArray();
        var current = isTarget ? row.Target : row.Source;
        // A change of the selected model/support race invalidates stale choices.
        if (current is not null && (!_plugin.Bodies.IsEnabled(current) || (raceCode is not null && !CharacterRaceCatalog.StandardBodySupports(current, raceCode))))
        {
            if (isTarget) row.Target = null;
            else
            {
                row.Source = null;
                row.SourceUserOverride = false;
                row.SourceInferred = false;
                row.SourceAutoPriority = 0;
            }
            current = null;
        }
        var preview = current is null
            ? (!isTarget && row.Analysing ? "Checking..." : "Select body")
            : BodyPickerLabel(current);
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo($"##{(isTarget ? "Target" : "Source")}_{row.Slot}", preview);
        if (!combo.Success)
            return;

        var bodyFilterOwner = $"Outfit:{(isTarget ? "Target" : "Source")}:{row.Slot}";
        if (!string.Equals(_bodyFilterOwner, bodyFilterOwner, StringComparison.Ordinal))
        {
            _bodyFilterOwner = bodyFilterOwner;
            _bodyFilter = string.Empty;
            _bodyPickerFamily = AllBodyFamilies;
        }

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint($"##BodyFilter_{(isTarget ? "Target" : "Source")}_{row.Slot}", "Search bodies...", ref _bodyFilter, 128);
        ImGui.Separator();
        var visibleBodies = FilterByBodyFamily(bodyFilterOwner, available, ref _bodyPickerFamily).Where(v => string.IsNullOrWhiteSpace(_bodyFilter)
            || v.DisplayBodyName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)
            || v.DisplayVariantName.Contains(_bodyFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults($"##BodyResults_{(isTarget ? "Target" : "Source")}_{row.Slot}", visibleBodies.Length, () =>
        {
            foreach (var item in visibleBodies)
            {
                var text = $"{BodyPickerLabel(item)}##{_plugin.Bodies.BodyKey(item)}:{item.VariantId}";
                if (!SelectComboOption(text, current == item))
                    continue;

                if (isTarget)
                {
                    row.Target = item;
                }
                else
                {
                    row.Source = item;
                    row.SourceUserOverride = true;
                    row.SourceInferred = false;
                    row.SourceAutoPriority = 100;
                }
                _bodyFilter = string.Empty;
            }
        });

        if (available.Length == 0)
            RavaFitUiChrome.DrawMutedText("No body variants compatible with this model race. For another race, use Gender / Race Swap.");
    }

    private void BuildOutfitChoices()
    {
        foreach (var choices in _outfitChoices.Values) choices.Clear();
        foreach (var choices in _accessoryChoices.Values) choices.Clear();
        if (_document is null) return;

        foreach (var group in _document.Groups.Where(group => group.SupportsAppend && group.Options.Count > 0))
        {
            foreach (var option in group.Options)
            {
                foreach (var model in _document.GetOptionModelRedirects(group.StableKey, option.StableKey))
                {
                    if (string.IsNullOrWhiteSpace(GetModelRaceCode(model.GamePath))) continue;
                    var bodySlot = GetModelSlot(model.GamePath);
                    if (bodySlot is not null) _outfitChoices[bodySlot].Add(new OutfitModelChoice(group, option, model, string.Empty));
                    else if (AccessoryModelSlots.FromGamePath(model.GamePath) is { } accessorySlot) _accessoryChoices[accessorySlot].Add(new OutfitModelChoice(group, option, model, string.Empty));
                }
            }
        }

        static void LabelChoices(Dictionary<string, List<OutfitModelChoice>> map, IEnumerable<string> slots)
        {
            foreach (var slot in slots)
            {
                var distinct = map[slot].GroupBy(choice => choice.Identity, StringComparer.OrdinalIgnoreCase).Select(group => group.First()).ToArray();
                var optionCounts = distinct.GroupBy(choice => $"{choice.Group.StableKey}|{choice.Option.StableKey}", StringComparer.OrdinalIgnoreCase).ToDictionary(group => group.Key, group => group.Count(), StringComparer.OrdinalIgnoreCase);
                var labelled = distinct.Select(choice =>
                {
                    var optionKey = $"{choice.Group.StableKey}|{choice.Option.StableKey}";
                    var label = $"{choice.Group.Name} / {choice.Option.Name}";
                    if (optionCounts[optionKey] > 1) label += $" · {choice.Model.FileName}";
                    return choice with { Label = label };
                }).OrderBy(choice => choice.Group.Name, StringComparer.OrdinalIgnoreCase).ThenBy(choice => choice.Option.Name, StringComparer.OrdinalIgnoreCase).ThenBy(choice => choice.Model.GamePath, StringComparer.OrdinalIgnoreCase).ToArray();
                map[slot].Clear(); map[slot].AddRange(labelled);
            }
        }
        LabelChoices(_outfitChoices, BodySlots.All);
        LabelChoices(_accessoryChoices, AccessoryModelSlots.All);
    }

    private void ResetOutfitRows(bool keepTargets)
    {
        foreach (var accessory in _accessoryRows.Values)
        {
            accessory.Cancellation?.Cancel(); accessory.Cancellation?.Dispose(); accessory.Cancellation = null;
            accessory.Revision++; accessory.Enabled = false; accessory.Selection = null; accessory.Analysis = null; accessory.Analysing = false; accessory.Status = string.Empty;
            foreach (var slot in BodySlots.All) { accessory.Sources[slot] = null; accessory.Targets[slot] = null; }
            accessory.SourceUserOverrides.Clear();
        }
        foreach (var row in _outfitRows.Values)
        {
            row.Cancellation?.Cancel();
            row.Cancellation?.Dispose();
            row.Cancellation = null;
            row.Revision++;
            row.Enabled = false;
            row.Selection = null;
            row.Source = null;
            if (!keepTargets)
                row.Target = null;
            row.Analysis = null;
            row.Analysing = false;
            row.SourceUserOverride = false;
            row.SourceInferred = false;
            row.SourceAutoPriority = 0;
            row.Status = string.Empty;
        }
    }

    private void ResetSwapRows(bool keepTargets)
    {
        foreach (var accessory in _swapAccessoryRows.Values)
        {
            accessory.Cancellation?.Cancel(); accessory.Cancellation?.Dispose(); accessory.Cancellation = null;
            accessory.Revision++; accessory.Enabled = false; accessory.Selection = null; accessory.Analysis = null; accessory.Analysing = false; accessory.Status = string.Empty;
            foreach (var slot in BodySlots.All) { accessory.Sources[slot] = null; accessory.Targets[slot] = null; }
            accessory.SourceUserOverrides.Clear();
        }
        foreach (var row in _swapRows.Values)
        {
            row.Cancellation?.Cancel();
            row.Cancellation?.Dispose();
            row.Cancellation = null;
            row.Revision++;
            row.Enabled = false;
            row.Selection = null;
            row.Source = null;
            if (!keepTargets)
                row.Target = null;
            row.Analysis = null;
            row.Analysing = false;
            row.SourceUserOverride = false;
            row.SourceInferred = false;
            row.SourceAutoPriority = 0;
            row.Status = string.Empty;
        }
    }

    private void SetSwapSelection(OutfitRowState row, OutfitModelChoice choice)
    {
        row.Cancellation?.Cancel();
        row.Cancellation?.Dispose();
        row.Cancellation = null;
        row.Selection = choice;
        row.Enabled = true;
        if (row.Target is not null && !IsValidSwapTargetVariant(row.Target, row.Slot, GetSwapTargetIdentity(), GetModelGender(row)))
            row.Target = null;
        row.Source = null;
        row.Analysis = null;
        row.Analysing = false;
        row.SourceUserOverride = false;
        row.SourceInferred = false;
        row.SourceAutoPriority = 0;
        row.Status = string.Empty;
        row.Revision++;
        StartSwapAnalysis(row);
    }

    private void StartSwapAnalysis(OutfitRowState row)
    {
        if (_selectedMod is null || row.Selection is null)
            return;
        if (!_plugin.ModelBridge.Status.Available || !_plugin.Solver.Ready)
        {
            row.Status = "Choose Source manually.";
            return;
        }

        row.Cancellation?.Cancel();
        row.Cancellation?.Dispose();
        row.Cancellation = new CancellationTokenSource();
        var token = row.Cancellation.Token;
        var revision = ++row.Revision;
        var identity = row.Selection.Identity;
        var mod = _selectedMod;
        var choice = row.Selection;
        row.Analysing = true;
        row.Status = "Checking...";
        _ = AnalyseSwapRowAsync(row.Slot, revision, identity, mod, choice, token);
    }

    private async Task AnalyseSwapRowAsync(string rowSlot, int revision, string identity, PenumbraModInfo mod, OutfitModelChoice choice, CancellationToken cancellationToken)
    {
        try
        {
            var result = await _plugin.Conversion.AnalyseCoverageAsync(mod, choice.Group.StableKey, choice.Option.StableKey, choice.Model, cancellationToken).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                var row = _swapRows[rowSlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase))
                    return;
                row.Analysing = false;
                row.Analysis = result;
                row.Status = string.Empty;
                if (result.SourceMatches.TryGetValue(rowSlot, out var match))
                {
                    var embedded = match.Reason.StartsWith("Embedded body", StringComparison.OrdinalIgnoreCase)
                        || match.Reason.StartsWith("Penumbra selection name", StringComparison.OrdinalIgnoreCase);
                    ApplyAutomaticSwapSourceMatch(match, embedded ? 4 : 2, inferred: !embedded);
                }
            });
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            _uiActions.Enqueue(() =>
            {
                var row = _swapRows[rowSlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase))
                    return;
                row.Analysing = false;
                row.Status = $"Source detection failed: {ex.Message}";
            });
        }
    }

    private void ApplyAutomaticSwapSourceMatch(SourceBodyMatch match, int priority, bool inferred)
    {
        if (!_plugin.Bodies.IsEnabled(match.Variant) || !_swapRows.TryGetValue(match.Slot, out var contextRow) || contextRow.SourceUserOverride)
            return;
        if (contextRow.Source is not null && contextRow.SourceAutoPriority >= priority)
            return;
        contextRow.Source = match.Variant;
        contextRow.SourceInferred = inferred;
        contextRow.SourceAutoPriority = priority;
    }

    private bool TryBuildSwapSlotSelections(OutfitRowState row, out IReadOnlyList<SlotConversionSelection> selections, out string reason)
    {
        selections = Array.Empty<SlotConversionSelection>();
        reason = string.Empty;
        if (row.Selection is null || row.Source is null || row.Target is null)
        {
            reason = $"Complete Selection, Source and Target for {row.Slot}.";
            return false;
        }

        var sourceRaceCode = GetModelRaceCode(row.Selection.Model.GamePath);
        var sourceIdentity = CharacterRaceCatalog.FromCode(sourceRaceCode);
        if (sourceIdentity is null)
        {
            reason = $"{row.Slot} selection does not expose a supported character race.";
            return false;
        }
        var target = GetSwapTargetIdentity();
        var required = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { row.Slot };
        if (row.Analysis is not null)
            foreach (var evidence in row.Analysis.Slots.Values.Where(evidence => evidence.Primary || evidence.Recommended))
                required.Add(evidence.Slot);

        var built = new List<SlotConversionSelection>();
        foreach (var slot in BodySlots.All.Where(required.Contains))
        {
            BodyVariantInfo? source = null;
            BodyVariantInfo? targetVariant = null;
            var context = _swapRows[slot];
            if (context.Source is not null) source = context.Source;
            if (source is null && row.Analysis is not null && row.Analysis.SourceMatches.TryGetValue(slot, out var inferred) && _plugin.Bodies.IsEnabled(inferred.Variant)) source = inferred.Variant;
            if (source is null) source = string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase) ? row.Source : _plugin.Bodies.FindSibling(row.Source, slot);
            if (context.Target is not null) targetVariant = context.Target;
            if (targetVariant is null) targetVariant = string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase) ? row.Target : _plugin.Bodies.FindSibling(row.Target, slot);
            if (source is null || !_plugin.Bodies.IsEnabled(source) || !IsValidSwapSourceVariant(source, slot, sourceIdentity, target))
            {
                reason = CharacterRaceCatalog.RequiresSmallclothesSource(sourceIdentity, target.Gender, slot)
                    ? $"Select an SFW {slot} Source body for male-to-female conversion."
                    : $"Pick a {sourceIdentity.Gender.ToLowerInvariant()} {slot} source body.";
                return false;
            }
            if (targetVariant is null || !_plugin.Bodies.IsEnabled(targetVariant) || !IsValidSwapTargetVariant(targetVariant, slot, target, sourceIdentity.Gender))
            {
                reason = CharacterRaceCatalog.RequiresSmallclothesTarget(sourceIdentity.Gender, target, slot)
                    ? $"Select an SFW {slot} Target body for {target.DisplayName}."
                    : $"Select a {slot} Target body for {target.DisplayName}.";
                return false;
            }
            built.Add(new SlotConversionSelection(slot, source, targetVariant, sourceRaceCode));
        }
        selections = built;
        return true;
    }

    private static string? GetModelGender(OutfitRowState row)
        => CharacterRaceCatalog.FromCode(row.Selection is null ? null : GetModelRaceCode(row.Selection.Model.GamePath))?.Gender;

    private string? GetOutfitContextRaceCode(OutfitRowState row)
    {
        if (row.Selection is not null)
            return GetModelRaceCode(row.Selection.Model.GamePath);

        return _outfitRows.Values
            .Where(candidate => candidate.Enabled && candidate.Selection is not null)
            .Select(candidate => GetModelRaceCode(candidate.Selection!.Model.GamePath))
            .FirstOrDefault(code => !string.IsNullOrWhiteSpace(code));
    }

    private static bool IsValidSwapSourceVariant(BodyVariantInfo variant, string slot, CharacterRaceIdentity? source, CharacterRaceIdentity target)
        => source is not null
           && variant.SupportsGender(source.Gender)
           && CharacterRaceCatalog.BodySupports(variant, source.Code)
           && (!CharacterRaceCatalog.RequiresSmallclothesSource(source, target.Gender, slot) || variant.IsSmallclothesSupport);

    private static bool IsValidSwapTargetVariant(BodyVariantInfo variant, string slot, CharacterRaceIdentity target, string? sourceGender)
        => variant.SupportsGender(target.Gender)
           && CharacterRaceCatalog.BodySupports(variant, target.Code)
           && (!CharacterRaceCatalog.RequiresSmallclothesTarget(sourceGender, target, slot) || variant.IsSmallclothesSupport);

    private bool _allowClearancePreview;
    private string GetOutputOptionName(BodyVariantInfo target)
        => GetBaseOutputOptionName(target) + (_allowClearancePreview ? " (Preview)" : string.Empty);

    private void DrawClearancePreviewToggle()
    {
        using (ImRaii.Disabled(_plugin.Conversion.Busy))
            ImGui.Checkbox("Export imperfect fits for testing", ref _allowClearancePreview);
        if (_allowClearancePreview)
            RavaFitUiChrome.DrawMutedWrappedText("Preview only: measured clipping may be exported with warnings into separate options. Invalid meshes, weights and seams are still rejected.");
    }

    private string GetRaceSwapOutputOptionName(BodyVariantInfo target, CharacterRaceIdentity identity)
        => $"{GetOutputOptionName(target)} - {identity.DisplayName}";

    private void SetAccessorySelection(AccessoryOutfitRowState row, OutfitModelChoice choice, bool swap)
    {
        row.Cancellation?.Cancel(); row.Cancellation?.Dispose(); row.Cancellation = null;
        row.Selection = choice; row.Enabled = true; row.Analysis = null; row.Analysing = false; row.Status = string.Empty; row.Revision++;
        foreach (var slot in BodySlots.All) { row.Sources[slot] = null; row.Targets[slot] = null; }
        row.SourceUserOverrides.Clear();
        StartAccessoryAnalysis(row, swap);
    }

    private void StartAccessoryAnalysis(AccessoryOutfitRowState row, bool swap)
    {
        row.Cancellation?.Cancel(); row.Cancellation?.Dispose(); row.Cancellation = null;
        row.Analysis = null; row.Analysing = false; row.Revision++;
        if (row.Selection is not { } choice) return;
        if (_selectedMod is null || !_plugin.ModelBridge.Status.Available || !_plugin.Solver.Ready)
        {
            row.Status = "Fit check is not ready yet.";
            return;
        }
        row.Cancellation = new CancellationTokenSource();
        var token = row.Cancellation.Token; var revision = ++row.Revision; var identity = choice.Identity; var mod = _selectedMod;
        row.Analysing = true; row.Status = "Checking fit...";
        _ = AnalyseAccessoryRowAsync(row.Slot, revision, identity, mod, choice, swap, token, !swap && _convertUseVanilla ? SkeletonLibrary.Vanilla : SkeletonLibrary.Resolved);
    }

    private async Task AnalyseAccessoryRowAsync(string accessorySlot, int revision, string identity, PenumbraModInfo mod, OutfitModelChoice choice, bool swap, CancellationToken cancellationToken, string sourceSkeletonId)
    {
        try
        {
            var result = await _plugin.Conversion.AnalyseCoverageAsync(mod, choice.Group.StableKey, choice.Option.StableKey, choice.Model, cancellationToken, detectSourceBodies: true, sourceSkeletonChoiceId: sourceSkeletonId).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                var row = (swap ? _swapAccessoryRows : _accessoryRows)[accessorySlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase)) return;
                row.Analysing = false; row.Analysis = result; row.Status = string.Empty;
                foreach (var match in result.SourceMatches.Values)
                {
                    if (_plugin.Bodies.IsEnabled(match.Variant) && row.Sources.ContainsKey(match.Slot) && !row.SourceUserOverrides.Contains(match.Slot)
                        && (swap || CharacterRaceCatalog.StandardBodySupports(match.Variant, GetModelRaceCode(choice.Model.GamePath))))
                        row.Sources[match.Slot] = match.Variant;
                }
            });
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            _uiActions.Enqueue(() =>
            {
                var row = (swap ? _swapAccessoryRows : _accessoryRows)[accessorySlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase)) return;
                row.Analysing = false; row.Status = "Couldn't check this accessory: " + ex.Message;
            });
        }
    }

    private BodyVariantInfo? EffectiveAccessorySource(AccessoryOutfitRowState row, string slot, bool swap)
    {
        var raceCode = GetModelRaceCode(row.Selection?.Model.GamePath ?? string.Empty);
        var sourceIdentity = CharacterRaceCatalog.FromCode(raceCode);
        var context = (swap ? _swapRows : _outfitRows)[slot];
        return AccessorySourceSelection.Resolve(row.Sources[slot], row.SourceUserOverrides.Contains(slot),
            row.Analysis?.SourceContainsBody, context.Source,
            shared => _plugin.Bodies.IsEnabled(shared)
                && (swap ? IsValidSwapSourceVariant(shared, slot, sourceIdentity, GetSwapTargetIdentity())
                    : CharacterRaceCatalog.StandardBodySupports(shared, raceCode)));
    }

    private bool TryBuildAccessorySlotSelections(AccessoryOutfitRowState row, bool swap, out IReadOnlyList<SlotConversionSelection> selections, out string reason)
    {
        selections = Array.Empty<SlotConversionSelection>(); reason = string.Empty;
        if (row.Selection is null || row.Analysis is null) { reason = $"Wait for the {row.Slot} fit check to finish."; return false; }
        var raceCode = GetModelRaceCode(row.Selection.Model.GamePath);
        var sourceIdentity = CharacterRaceCatalog.FromCode(raceCode);
        if (sourceIdentity is null) { reason = $"{row.Slot} selection does not expose a supported human race."; return false; }
        var required = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { row.Analysis.PrimarySlot };
        foreach (var evidence in row.Analysis.Slots.Values.Where(e => e.Primary || e.Recommended)) required.Add(evidence.Slot);
        var built = new List<SlotConversionSelection>();
        if (!swap)
        {
            foreach (var slot in BodySlots.All.Where(required.Contains))
            {
                BodyVariantInfo? source = EffectiveAccessorySource(row, slot, swap);
                if (source is null && row.Analysis.SourceMatches.TryGetValue(slot, out var inferred) && _plugin.Bodies.IsEnabled(inferred.Variant)) source = inferred.Variant;
                var target = row.Targets[slot];
                if (!_convertUseVanilla && (source is null || !_plugin.Bodies.IsEnabled(source) || !CharacterRaceCatalog.StandardBodySupports(source, raceCode))) { reason = $"Accessory {row.Slot} needs a {slot} source body compatible with {sourceIdentity.DisplayName}. Pick it under the accessory."; return false; }
                if (target is null || !_plugin.Bodies.IsEnabled(target) || !CharacterRaceCatalog.StandardBodySupports(target, raceCode)) { reason = $"Accessory {row.Slot} needs a {slot} target body compatible with {sourceIdentity.DisplayName}. For another race, use Gender / Race Swap."; return false; }
                built.Add(new SlotConversionSelection(slot, _convertUseVanilla ? null : source, target, raceCode));
            }
        }
        else
        {
            var targetIdentity = GetSwapTargetIdentity();
            foreach (var slot in BodySlots.All.Where(required.Contains))
            {
                BodyVariantInfo? source = EffectiveAccessorySource(row, slot, swap);
                if (source is null && row.Analysis.SourceMatches.TryGetValue(slot, out var inferred) && _plugin.Bodies.IsEnabled(inferred.Variant)) source = inferred.Variant;
                var target = row.Targets[slot];
                if (source is null || !_plugin.Bodies.IsEnabled(source) || !IsValidSwapSourceVariant(source, slot, sourceIdentity, targetIdentity)) { reason = $"Accessory {row.Slot} also needs a valid {slot} source body."; return false; }
                if (target is null || !_plugin.Bodies.IsEnabled(target) || !IsValidSwapTargetVariant(target, slot, targetIdentity, sourceIdentity.Gender)) { reason = $"Accessory {row.Slot} also needs a valid {slot} target body."; return false; }
                built.Add(new SlotConversionSelection(slot, source, target, raceCode));
            }
        }
        selections = built; return true;
    }

    private void SetOutfitSelection(OutfitRowState row, OutfitModelChoice choice)
    {
        row.Cancellation?.Cancel();
        row.Cancellation?.Dispose();
        row.Cancellation = null;
        row.Selection = choice;
        row.Enabled = true;
        row.Source = null;
        var raceCode = GetModelRaceCode(choice.Model.GamePath);
        if (row.Target is not null && !CharacterRaceCatalog.StandardBodySupports(row.Target, raceCode))
            row.Target = null;
        row.Analysis = null;
        row.Analysing = false;
        row.SourceUserOverride = false;
        row.SourceInferred = false;
        row.SourceAutoPriority = 0;
        row.Status = string.Empty;
        row.Revision++;
        StartOutfitAnalysis(row);
    }

    private void StartOutfitAnalysis(OutfitRowState row)
    {
        if (_selectedMod is null || row.Selection is null)
            return;
        if (!_plugin.ModelBridge.Status.Available || !_plugin.Solver.Ready)
        {
            row.Status = _convertUseVanilla
                ? "Fit check is not ready yet."
                : "Couldn't detect the source body. Pick one manually.";
            return;
        }

        row.Cancellation?.Cancel();
        row.Cancellation?.Dispose();
        row.Cancellation = new CancellationTokenSource();
        var token = row.Cancellation.Token;
        var revision = ++row.Revision;
        var identity = row.Selection.Identity;
        var mod = _selectedMod;
        var choice = row.Selection;
        var detectSourceBodies = !_convertUseVanilla;
        row.Analysing = true;
        row.Status = detectSourceBodies ? "Checking source body..." : "Checking fit...";
        _ = AnalyseOutfitRowAsync(row.Slot, revision, identity, mod, choice, detectSourceBodies, token, _convertUseVanilla ? SkeletonLibrary.Vanilla : SkeletonLibrary.Resolved);
    }

    private async Task AnalyseOutfitRowAsync(string rowSlot, int revision, string identity, PenumbraModInfo mod, OutfitModelChoice choice, bool detectSourceBodies, CancellationToken cancellationToken, string sourceSkeletonId)
    {
        try
        {
            var result = await _plugin.Conversion.AnalyseCoverageAsync(mod, choice.Group.StableKey, choice.Option.StableKey, choice.Model, cancellationToken, detectSourceBodies, sourceSkeletonId).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                var row = _outfitRows[rowSlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase))
                    return;

                row.Analysing = false;
                row.Analysis = result;
                row.Status = string.Empty;

                if (detectSourceBodies)
                {
                    // Evidence order is manual > explicit/embedded evidence > garment-only inference, scoped to this row.
                    if (result.SourceMatches.TryGetValue(rowSlot, out var match))
                    {
                        var embedded = match.Reason.StartsWith("Embedded body", StringComparison.OrdinalIgnoreCase)
                            || match.Reason.StartsWith("Penumbra selection name", StringComparison.OrdinalIgnoreCase);
                        ApplyAutomaticSourceMatch(match, embedded ? 4 : 2, inferred: !embedded);
                    }
                }
            });
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            _uiActions.Enqueue(() =>
            {
                var row = _outfitRows[rowSlot];
                if (revision != row.Revision || !string.Equals(row.Selection?.Identity, identity, StringComparison.OrdinalIgnoreCase))
                    return;
                row.Analysing = false;
                row.Status = detectSourceBodies ? $"Couldn't detect the source body: {ex.Message}" : $"Couldn't check the fit: {ex.Message}";
                // Keep source selection local to this row; a failed guess must not alter sibling rows.
            });
        }
    }

    private void ApplyAutomaticSourceMatch(SourceBodyMatch match, int priority, bool inferred)
    {
        if (!_plugin.Bodies.IsEnabled(match.Variant) || !_outfitRows.TryGetValue(match.Slot, out var contextRow) || contextRow.SourceUserOverride)
            return;
        if (!CharacterRaceCatalog.StandardBodySupports(match.Variant, GetOutfitContextRaceCode(contextRow)))
            return;
        if (contextRow.Source is not null && contextRow.SourceAutoPriority >= priority)
            return;

        contextRow.Source = match.Variant;
        contextRow.SourceInferred = inferred;
        contextRow.SourceAutoPriority = priority;
    }

    private bool TryBuildSlotSelections(OutfitRowState row, out IReadOnlyList<SlotConversionSelection> selections, out string reason)
    {
        selections = Array.Empty<SlotConversionSelection>();
        reason = string.Empty;
        if (row.Selection is null || row.Target is null)
        {
            reason = _convertUseVanilla ? $"Complete Selection and Target for {row.Slot}." : $"Complete Selection, Source and Target for {row.Slot}.";
            return false;
        }
        var raceCode = GetModelRaceCode(row.Selection.Model.GamePath);
        var identity = CharacterRaceCatalog.FromCode(raceCode);
        if (identity is null)
        {
            reason = $"{row.Slot} selection does not expose a supported c#### human race code.";
            return false;
        }

        if (_convertUseVanilla)
        {
            if (!_plugin.Bodies.IsEnabled(row.Target) || !CharacterRaceCatalog.StandardBodySupports(row.Target, raceCode))
            {
                reason = $"Select a {row.Slot} Target body compatible with {identity.DisplayName}. Use Gender / Race Swap for another race.";
                return false;
            }
            if (row.Analysis is null)
            {
                reason = $"Wait for the {row.Slot} fit check to finish.";
                return false;
            }

            var vanillaRequiredSlots = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { row.Slot };
            foreach (var evidence in row.Analysis.Slots.Values.Where(evidence => evidence.Primary || evidence.Recommended))
                vanillaRequiredSlots.Add(evidence.Slot);

            var vanillaBuiltSelections = new List<SlotConversionSelection>();
            foreach (var slot in BodySlots.All.Where(vanillaRequiredSlots.Contains))
            {
                var context = _outfitRows[slot];
                var target = context.Target;
                if (target is null) target = string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase) ? row.Target : _plugin.Bodies.FindSibling(row.Target, slot);
                if (target is null || !_plugin.Bodies.IsEnabled(target) || !CharacterRaceCatalog.StandardBodySupports(target, raceCode))
                {
                    reason = $"{row.Slot} also uses the {slot.ToLowerInvariant()} body shape while fitting. Choose the {slot.ToLowerInvariant()} target body below; the {slot.ToLowerInvariant()} outfit piece does not need to be converted.";
                    return false;
                }
                vanillaBuiltSelections.Add(new SlotConversionSelection(slot, null, target, raceCode));
            }
            selections = vanillaBuiltSelections;
            return true;
        }

        if (row.Source is null)
        {
            reason = $"Select a Source body for {row.Slot}.";
            return false;
        }

        var required = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { row.Slot };
        if (row.Analysis is not null)
            foreach (var evidence in row.Analysis.Slots.Values.Where(evidence => evidence.Primary || evidence.Recommended))
                required.Add(evidence.Slot);
        var built = new List<SlotConversionSelection>();
        foreach (var slot in BodySlots.All.Where(required.Contains))
        {
            BodyVariantInfo? source = null;
            BodyVariantInfo? target = null;
            var outfitContext = _outfitRows[slot];
            if (outfitContext.Source is not null) source = outfitContext.Source;
            if (source is null && row.Analysis is not null && row.Analysis.SourceMatches.TryGetValue(slot, out var inferred) && _plugin.Bodies.IsEnabled(inferred.Variant)) source = inferred.Variant;
            if (source is null) source = string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase) ? row.Source : _plugin.Bodies.FindSibling(row.Source, slot);
            if (outfitContext.Target is not null) target = outfitContext.Target;
            if (target is null) target = string.Equals(slot, row.Slot, StringComparison.OrdinalIgnoreCase) ? row.Target : _plugin.Bodies.FindSibling(row.Target, slot);
            if (source is null || !_plugin.Bodies.IsEnabled(source) || !CharacterRaceCatalog.StandardBodySupports(source, raceCode))
            {
                reason = $"{row.Slot} also uses the {slot.ToLowerInvariant()} body shape while fitting. Choose the {slot.ToLowerInvariant()} source body below; the {slot.ToLowerInvariant()} outfit piece does not need to be converted.";
                return false;
            }
            if (target is null || !_plugin.Bodies.IsEnabled(target) || !CharacterRaceCatalog.StandardBodySupports(target, raceCode))
            {
                reason = $"{row.Slot} also uses the {slot.ToLowerInvariant()} body shape while fitting. Choose the {slot.ToLowerInvariant()} target body below; the {slot.ToLowerInvariant()} outfit piece does not need to be converted.";
                return false;
            }
            built.Add(new SlotConversionSelection(slot, source, target, raceCode));
        }
        selections = built;
        return true;
    }

    private static string GetBaseOutputOptionName(BodyVariantInfo target)
        => string.Join(" ", new[] { target.BodyName.Trim(), target.VariantName.Trim() }.Where(value => !string.IsNullOrWhiteSpace(value))).Trim();

    private static string? GetModelRaceCode(string gamePath)
    {
        var path = gamePath.Replace('\\', '/');
        var slash = path.LastIndexOf('/');
        var file = slash >= 0 ? path[(slash + 1)..] : path;
        if (file.Length < 5 || char.ToLowerInvariant(file[0]) != 'c')
            return null;
        var value = file.AsSpan(1, 4);
        return value[0] is >= '0' and <= '9' && value[1] is >= '0' and <= '9' && value[2] is >= '0' and <= '9' && value[3] is >= '0' and <= '9'
            ? value.ToString()
            : null;
    }

    private static string? GetModelSlot(string gamePath)
    {
        var path = gamePath.Replace('\\', '/');
        if (path.EndsWith("_top.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Chest;
        if (path.EndsWith("_dwn.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Legs;
        if (path.EndsWith("_glv.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Hands;
        if (path.EndsWith("_sho.mdl", StringComparison.OrdinalIgnoreCase)) return BodySlots.Feet;
        return null;
    }

    private static string? GetModelContainerSlot(string gamePath)
        => GetModelSlot(gamePath) ?? AccessoryModelSlots.FromGamePath(gamePath);

    private void DrawBodyImportTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Add a body", "Import a body option from an installed Penumbra mod.");
        using (RavaFitUiChrome.BeginCard("##RavaFitBodyCatalogueImportCard"))
        {
            if (!_plugin.Penumbra.Available)
            {
                ImGui.TextUnformatted("Penumbra is not available.");
                if (ImGui.Button("Refresh Penumbra"))
                    _plugin.Penumbra.Refresh();
            }
            else if (ImGui.BeginTable("##RavaFitBodyImportFields", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("##BodyImportLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                ImGui.TableSetupColumn("##BodyImportValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                DrawFieldRow("Body mod", DrawBodyImportModPicker);
                DrawFieldRow("Option", DrawBodyImportChoicePicker);
                DrawFieldRow("Body name", () =>
                {
                    ImGui.SetNextItemWidth(-1);
                    ImGui.InputText("##BodyImportBodyName", ref _bodyImportBodyName, 128);
                });
                DrawFieldRow("Variant", () =>
                {
                    ImGui.SetNextItemWidth(-1);
                    ImGui.InputText("##BodyImportVariantName", ref _bodyImportVariantName, 128);
                });
                ImGui.EndTable();

                ImGuiHelpers.ScaledDummy(6f);
                if (_bodyImportChoice is not null)
                    RavaFitUiChrome.DrawMutedText(DescribeBodyImportChoice(_bodyImportChoice));

                var canImport = !_bodyImportBusy
                    && !_plugin.Conversion.Busy
                    && _plugin.Solver.Ready
                    && _bodyImportMod is not null
                    && _bodyImportChoice is not null
                    && !string.IsNullOrWhiteSpace(_bodyImportBodyName)
                    && !string.IsNullOrWhiteSpace(_bodyImportVariantName);
                using (ImRaii.Disabled(!canImport))
                {
                    if (ImGui.Button(_bodyImportBusy ? "Adding..." : "Add to catalogue", new Vector2(-1, 34f * ImGuiHelpers.GlobalScale)))
                        StartBodyImport();
                }
            }

            DrawMessage();
        }

    }

    private void DrawSkeletonLibraryTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Reference skeletons", "Built-in reference rigs are downloaded automatically. You can import additional local rigs.");
        using (RavaFitUiChrome.BeginCard("##RavaFitSkeletonImport"))
        {
            ImGui.SetNextItemWidth(-1f);
            ImGui.InputText("##RigImportPath", ref _rigImportPath, 2048);
            if (ImGui.IsItemHovered()) ImGui.SetTooltip("Paste the path of a .pmp, compatible ZIP or an existing Penumbra skeleton mod folder.");
            if (ImGui.Button("File##RigArchive"))
                _rigFileDialog.OpenFileDialog("Choose reference skeleton archive", "Skeleton archives{.pmp,.zip}", (success, path) =>
                { if (success) _rigImportPath = path; });
            ImGui.SameLine();
            if (ImGui.Button("Folder##RigFolder"))
                _rigFileDialog.OpenFolderDialog("Choose existing skeleton mod folder", (success, path) =>
                { if (success) _rigImportPath = path; });
            using (ImRaii.Disabled(_rigImportBusy || _plugin.Conversion.Busy || _plugin.AnimationPort.Busy || string.IsNullOrWhiteSpace(_rigImportPath)))
            {
                if (ImGui.Button(_rigImportBusy ? "Importing skeletons..." : "Import reference skeletons", new Vector2(-1, 30f * ImGuiHelpers.GlobalScale)))
                {
                    var path = _rigImportPath.Trim().Trim('"');
                    _rigImportBusy = true;
                    _ = RunUiTask(async () =>
                    {
                        try
                        {
                            var imported = await Task.Run(() => _plugin.Skeletons.Import(path)).ConfigureAwait(false);
                            _uiActions.Enqueue(() => SetMessage($"Imported {imported.Count} skeleton variants. Select the matching rig while converting.", false));
                        }
                        finally { _uiActions.Enqueue(() => _rigImportBusy = false); }
                    });
                }
            }
            RavaFitUiChrome.DrawMutedWrappedText($"{_plugin.Skeletons.BuiltInCount} built-in and {_plugin.Skeletons.Variants.Count - _plugin.Skeletons.BuiltInCount} imported skeleton variants. Reference rigs are independent of Penumbra activation. The target must match the rig used in-game.");
            DrawMessage();
            ImGuiHelpers.ScaledDummy(6f);
            if (ImGui.BeginTable("##ReferenceRigList", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.RowBg | ImGuiTableFlags.NoSavedSettings))
            {
                ImGui.TableSetupColumn("Rig variant", ImGuiTableColumnFlags.WidthStretch, 1.8f);
                ImGui.TableSetupColumn("Race coverage", ImGuiTableColumnFlags.WidthStretch, 1f);
                ImGui.TableHeadersRow();
                foreach (var rig in _plugin.Skeletons.Variants)
                {
                    ImGui.TableNextRow(); ImGui.TableNextColumn();
                    ImGui.TextWrapped(rig.Name + (_plugin.Skeletons.IsBuiltIn(rig.Id) ? " · Built-in" : " · Imported"));
                    ImGui.TableNextColumn();
                    ImGui.TextUnformatted($"{rig.RaceHashes.Count} / {CharacterRaceCatalog.All.Length}");
                    if (ImGui.IsItemHovered())
                    {
                        var coverage = rig.RaceHashes.Keys.Select(code => CharacterRaceCatalog.FromCode(code)?.DisplayName ?? code);
                        var aliases = rig.HeaderRaceAliases?.Select(alias => $"c{alias.Key} uses c{alias.Value} payload") ?? [];
                        ImGui.SetTooltip(string.Join("\n", coverage.Concat(aliases)));
                    }
                }
                ImGui.EndTable();
            }
        }
    }

    private void DrawBodyImportModPicker()
    {
        if (_bodyImportMod is null && _plugin.Penumbra.Mods.Count == 1) SelectBodyImportMod(_plugin.Penumbra.Mods[0]);
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##BodyImportMod", _bodyImportMod?.Name ?? "Select a mod");
        if (!combo.Success)
            return;

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##BodyImportModFilter", "Search mods...", ref _bodyImportModFilter, 128);
        ImGui.Separator();
        var visibleMods = _plugin.Penumbra.Mods.Where(mod => string.IsNullOrWhiteSpace(_bodyImportModFilter) || mod.Name.Contains(_bodyImportModFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##BodyImportModResults", visibleMods.Length, () =>
        {
            foreach (var mod in visibleMods)
            {
                if (!SelectComboOption(mod.Name, string.Equals(_bodyImportMod?.Directory, mod.Directory, StringComparison.OrdinalIgnoreCase)))
                    continue;
                SelectBodyImportMod(mod);
                _bodyImportModFilter = string.Empty;
            }
        });
    }

    private void DrawBodyImportChoicePicker()
    {
        if (_bodyImportChoice is null && _bodyImportChoices.Count == 1) { _bodyImportChoice = _bodyImportChoices[0]; _bodyImportVariantName = _bodyImportChoice.Option.Name; }
        ImGui.SetNextItemWidth(-1);
        using var combo = ImRaii.Combo("##BodyImportChoice", _bodyImportChoice?.Label ?? (_bodyImportMod is null ? "Select a body mod first" : "Select an option"));
        if (!combo.Success)
            return;

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##BodyImportChoiceFilter", "Search options...", ref _bodyImportChoiceFilter, 128);
        ImGui.Separator();
        var visibleChoices = _bodyImportChoices.Where(choice => string.IsNullOrWhiteSpace(_bodyImportChoiceFilter)
            || choice.Group.Name.Contains(_bodyImportChoiceFilter, StringComparison.OrdinalIgnoreCase)
            || choice.Option.Name.Contains(_bodyImportChoiceFilter, StringComparison.OrdinalIgnoreCase)).ToArray();
        DrawPinnedSearchResults("##BodyImportChoiceResults", visibleChoices.Length, () =>
        {
            foreach (var choice in visibleChoices)
            {
                if (!SelectComboOption(choice.Label, string.Equals(_bodyImportChoice?.Identity, choice.Identity, StringComparison.OrdinalIgnoreCase)))
                    continue;
                _bodyImportChoice = choice;
                _bodyImportVariantName = choice.Option.Name;
                _bodyImportChoiceFilter = string.Empty;
            }
        });

        if (_bodyImportChoices.Count == 0)
            RavaFitUiChrome.DrawMutedText("No body options found in this mod.");
    }

    private static string DescribeBodyImportChoice(BodyImportChoice choice)
        => string.Join(" · ", choice.Models
            .GroupBy(model => model.Slot)
            .OrderBy(group => Array.IndexOf(BodySlots.All, group.Key))
            .Select(group => $"{group.Key}: {string.Join(", ", group.Select(model => model.RaceCode).Distinct().OrderBy(code => code).Select(code => CharacterRaceCatalog.FromCode(code)?.DisplayName ?? $"c{code}"))}"));

    private void DrawRaceSwapConversionControls()
    {
        ImGuiHelpers.ScaledDummy(9f);
        ImGui.Separator();
        ImGuiHelpers.ScaledDummy(7f);

        DrawClearancePreviewToggle();
        var ready = CanRaceSwap(out var reason);
        var progress = _plugin.Conversion.Progress;
        if (_plugin.Conversion.Busy || progress.Stage is not ConversionStage.Idle)
        {
            DrawConversionActivity(progress);
            ImGui.ProgressBar(progress.Progress, new Vector2(-1, 0), string.Empty);
            ImGuiHelpers.ScaledDummy(5f);
        }
        else if (!ready && !string.IsNullOrWhiteSpace(reason))
        {
            RavaFitUiChrome.DrawMutedText(reason);
            ImGuiHelpers.ScaledDummy(5f);
        }

        using (ImRaii.Disabled(!ready || _plugin.Conversion.Busy))
        {
            var label = _plugin.Conversion.Busy ? "Working..." : "Convert selected";
            if (ImGui.Button(label, new Vector2(-1, 36f * ImGuiHelpers.GlobalScale)))
                StartRaceSwapConversion();
        }
        DrawMessage();
    }

    private bool CanRaceSwap(out string reason)
    {
        if (_selectedMod is null || _document is null)
        {
            reason = "Select a mod.";
            return false;
        }
        var analysing = _swapRows.Values.FirstOrDefault(row => row.Selection is not null && row.Analysing);
        if (analysing is not null)
        {
            reason = $"Checking {analysing.Slot}...";
            return false;
        }
        var enabledRows = _swapRows.Values.Where(row => row.Enabled).ToArray();
        var enabledAccessories = _swapAccessoryRows.Values.Where(row => row.Enabled).ToArray();
        if (enabledRows.Length == 0 && enabledAccessories.Length == 0)
        {
            reason = "Choose at least one outfit row.";
            return false;
        }
        var identity = GetSwapTargetIdentity();
        foreach (var row in enabledRows)
        {
            if (row.Selection is null || row.Source is null || row.Target is null)
            {
                reason = $"Complete {row.Slot}.";
                return false;
            }
            var sourceIdentity = CharacterRaceCatalog.FromCode(GetModelRaceCode(row.Selection.Model.GamePath));
            if (sourceIdentity is null || !IsValidSwapSourceVariant(row.Source, row.Slot, sourceIdentity, identity))
            {
                reason = sourceIdentity is not null && CharacterRaceCatalog.RequiresSmallclothesSource(sourceIdentity, identity.Gender, row.Slot)
                    ? $"Choose an SFW {row.Slot} source for male-to-female conversion."
                    : $"Choose a valid {row.Slot} source body.";
                return false;
            }
            if (!IsValidSwapTargetVariant(row.Target, row.Slot, identity, GetModelGender(row)))
            {
                reason = CharacterRaceCatalog.RequiresSmallclothesTarget(GetModelGender(row), identity, row.Slot)
                    ? $"Choose an SFW {row.Slot} target for {identity.DisplayName}."
                    : $"Choose a {row.Slot} target for {identity.DisplayName}.";
                return false;
            }
            if (!TryBuildSwapSlotSelections(row, out _, out reason))
                return false;
        }

        var conflict = enabledRows
            .GroupBy(row => $"{row.Selection!.Group.StableKey}|{GetRaceSwapOutputOptionName(row.Target!, identity)}", StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault(group => group.Select(row => row.Selection!.Option.StableKey).Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1);
        if (conflict is not null)
        {
            reason = "Selected rows use different source options in the same group.";
            return false;
        }
        foreach (var accessory in enabledAccessories)
        {
            if (accessory.Selection is null || accessory.Analysing || accessory.Analysis is null)
            {
                reason = accessory.Analysing ? $"Checking {accessory.Slot} fit..." : $"Choose a {accessory.Slot} accessory.";
                return false;
            }
            if (!TryBuildAccessorySlotSelections(accessory, swap: true, out _, out reason)) return false;
            var target = accessory.Targets[accessory.Analysis.PrimarySlot];
            if (target is null) { reason = $"Pick a {accessory.Analysis.PrimarySlot} target body under {accessory.Slot}."; return false; }
            var outputName = GetRaceSwapOutputOptionName(target, identity);
            if (PenumbraV4Writer.HasRacialOption(_document, accessory.Selection.Group.StableKey, accessory.Selection.Option.StableKey,
                    CharacterRaceCatalog.RewriteHumanRaceCode(accessory.Selection.Model.GamePath, identity.Code), outputName))
            { reason = $"'{outputName}' already exists."; return false; }
        }
        foreach (var row in enabledRows)
        {
            var outputName = GetRaceSwapOutputOptionName(row.Target!, identity);
            if (PenumbraV4Writer.HasRacialOption(_document, row.Selection!.Group.StableKey, row.Selection.Option.StableKey,
                    CharacterRaceCatalog.RewriteHumanRaceCode(row.Selection.Model.GamePath, identity.Code), outputName))
            {
                reason = $"'{outputName}' already exists.";
                return false;
            }
        }
        if (!_plugin.ModelBridge.Status.Available)
        {
            reason = "Model tools are unavailable.";
            return false;
        }
        if (!_plugin.Solver.Ready || !_plugin.Solver.ConversionReady)
        {
            reason = "RavaFit is still getting ready.";
            return false;
        }
        reason = string.Empty;
        return true;
    }

    private void DrawConversionControls()
    {
        ImGuiHelpers.ScaledDummy(9f);
        ImGui.Separator();
        ImGuiHelpers.ScaledDummy(7f);

        DrawClearancePreviewToggle();
        var ready = CanConvert(out var reason);
        var progress = _plugin.Conversion.Progress;
        if (_plugin.Conversion.Busy || progress.Stage is not ConversionStage.Idle)
        {
            DrawConversionActivity(progress);
            ImGui.ProgressBar(progress.Progress, new Vector2(-1, 0), string.Empty);
            ImGuiHelpers.ScaledDummy(5f);
        }
        else if (!ready && !string.IsNullOrWhiteSpace(reason))
        {
            RavaFitUiChrome.DrawMutedText(reason);
            ImGuiHelpers.ScaledDummy(5f);
        }

        using (ImRaii.Disabled(!ready || _plugin.Conversion.Busy))
        {
            var label = _plugin.Conversion.Busy ? "Working..." : "Convert selected";
            if (ImGui.Button(label, new Vector2(-1, 36f * ImGuiHelpers.GlobalScale)))
                StartConversion();
        }

        DrawMessage();
    }

    private void DrawConversionActivity(ConversionProgress progress)
    {
        if (_plugin.Conversion.Busy)
        {
            DrawActivitySpinner();
            ImGui.SameLine();
        }

        var text = GetFriendlyProgressText(progress);
        if (_plugin.Conversion.Busy && _conversionBusyStartedAt >= 0d)
        {
            var elapsed = TimeSpan.FromSeconds(Math.Max(0d, ImGui.GetTime() - _conversionBusyStartedAt));
            text += elapsed.TotalMinutes >= 1d
                ? $"  ·  {elapsed.Minutes:00}:{elapsed.Seconds:00} elapsed"
                : $"  ·  {elapsed.Seconds:00}s elapsed";
        }
        RavaFitUiChrome.DrawMutedText(text);
        if (progress.Stage == ConversionStage.Fitting && !string.IsNullOrWhiteSpace(_plugin.Solver.FitProgress))
            RavaFitUiChrome.DrawMutedText(_plugin.Solver.FitProgress);
        if (progress.Stage == ConversionStage.Complete && !string.IsNullOrWhiteSpace(_plugin.Conversion.LastWarning))
        {
            ImGui.PushStyleColor(ImGuiCol.Text, WarningColour);
            ImGui.TextWrapped(_plugin.Conversion.LastWarning);
            ImGui.PopStyleColor();
        }
    }

    private static void DrawActivitySpinner()
    {
        var scale = ImGuiHelpers.GlobalScale;
        var radius = 6f * scale;
        var dotRadius = 1.35f * scale;
        var size = new Vector2((radius * 2f) + (4f * scale), (radius * 2f) + (4f * scale));
        var min = ImGui.GetCursorScreenPos();
        var centre = min + (size * 0.5f);
        var draw = ImGui.GetWindowDrawList();
        var phase = (float)(ImGui.GetTime() * 7.5d);
        const int dots = 10;
        for (var i = 0; i < dots; i++)
        {
            var angle = ((MathF.PI * 2f * i) / dots) - (MathF.PI * 0.5f);
            var head = ((phase + i) % dots) / dots;
            var alpha = 0.18f + (0.82f * head);
            var position = centre + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * radius;
            draw.AddCircleFilled(position, dotRadius, ImGui.GetColorU32(new Vector4(0.72f, 0.50f, 0.95f, alpha)));
        }
        ImGui.Dummy(size);
    }

    private static string GetFriendlyProgressText(ConversionProgress progress)
    {
        var detail = progress.Detail?.Trim() ?? string.Empty;
        var split = detail.Split(" — ", 2, StringSplitOptions.TrimEntries);
        var context = split.Length > 1 ? split[0] : string.Empty;
        return progress.Stage switch
        {
            ConversionStage.Preparing => string.IsNullOrWhiteSpace(context) ? "Preparing outfit..." : $"Preparing {context}...",
            ConversionStage.Exporting => string.IsNullOrWhiteSpace(context) ? "Reading outfit..." : $"Reading {context}...",
            ConversionStage.Fitting => string.IsNullOrWhiteSpace(context) ? "Fitting outfit..." : $"Fitting {context}...",
            ConversionStage.Building => string.IsNullOrWhiteSpace(context) ? "Building final model..." : $"Building {context}...",
            ConversionStage.UpdatingPenumbra => "Updating mod...",
            ConversionStage.Complete => "Done",
            ConversionStage.Failed => "Conversion failed",
            _ => string.IsNullOrWhiteSpace(detail) ? "Working..." : detail,
        };
    }

    private void DrawProgress()
    {
        if (_plugin.Conversion.Progress.Stage is ConversionStage.Idle)
            return;
        ImGuiHelpers.ScaledDummy(7f);
        ImGui.ProgressBar(_plugin.Conversion.Progress.Progress, new Vector2(-1, 0), GetFriendlyProgressText(_plugin.Conversion.Progress));
    }

    private void DrawMessage()
    {
        if (string.IsNullOrWhiteSpace(_uiMessage))
            return;
        ImGuiHelpers.ScaledDummy(6f);
        ImGui.PushStyleColor(ImGuiCol.Text, _uiMessageError ? ErrorColour : SuccessColour);
        ImGui.PushTextWrapPos(ImGui.GetCursorPosX() + MathF.Max(1f, ImGui.GetContentRegionAvail().X));
        ImGui.TextWrapped(_uiMessage);
        ImGui.PopTextWrapPos();
        ImGui.PopStyleColor();
    }

    private bool CanConvert(out string reason)
    {
        if (_selectedMod is null || _document is null)
        {
            reason = "Select a mod.";
            return false;
        }

        var analysingContext = _outfitRows.Values.FirstOrDefault(row => row.Selection is not null && row.Analysing);
        if (analysingContext is not null)
        {
            reason = _convertUseVanilla
                ? $"Checking {analysingContext.Slot} fit..."
                : $"Checking {analysingContext.Slot} source body...";
            return false;
        }

        var enabledRows = _outfitRows.Values.Where(row => row.Enabled).ToArray();
        var enabledAccessories = _accessoryRows.Values.Where(row => row.Enabled).ToArray();
        if (enabledRows.Length == 0 && enabledAccessories.Length == 0)
        {
            reason = "Choose at least one outfit row to refit.";
            return false;
        }
        foreach (var row in enabledRows)
        {
            if (row.Selection is null)
            {
                reason = $"Choose a {row.Slot} Selection.";
                return false;
            }
            if (row.Analysing)
            {
                reason = _convertUseVanilla ? $"Checking {row.Slot} fit..." : $"Checking {row.Slot} source body...";
                return false;
            }
            if (row.Target is null || (!_convertUseVanilla && row.Source is null))
            {
                reason = _convertUseVanilla ? $"Pick a target body for {row.Slot}." : $"Pick source and target bodies for {row.Slot}.";
                return false;
            }
            if (!TryBuildSlotSelections(row, out _, out reason))
                return false;
        }

        foreach (var accessory in enabledAccessories)
        {
            if (accessory.Selection is null || accessory.Analysing || accessory.Analysis is null)
            {
                reason = accessory.Analysing ? $"Checking {accessory.Slot} fit..." : $"Choose a {accessory.Slot} accessory.";
                return false;
            }
            if (!TryBuildAccessorySlotSelections(accessory, swap: false, out _, out reason)) return false;
            var target = accessory.Targets[accessory.Analysis.PrimarySlot];
            if (target is null) { reason = $"Pick a {accessory.Analysis.PrimarySlot} target body under {accessory.Slot}."; return false; }
            var outputName = GetOutputOptionName(target);
            if (accessory.Selection.Group.Options.Any(option => string.Equals(option.Name, outputName, StringComparison.OrdinalIgnoreCase)))
            { reason = $"'{outputName}' already exists in '{accessory.Selection.Group.Name}'."; return false; }
        }

        var conflict = enabledRows
            .GroupBy(row => $"{row.Selection!.Group.StableKey}|{GetOutputOptionName(row.Target!)}", StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault(group => group.Select(row => row.Selection!.Option.StableKey).Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1);
        if (conflict is not null)
        {
            reason = "Those rows use different options from the same Penumbra group. Pick one.";
            return false;
        }

        foreach (var row in enabledRows)
        {
            var outputName = GetOutputOptionName(row.Target!);
            if (row.Selection!.Group.Options.Any(option => string.Equals(option.Name, outputName, StringComparison.OrdinalIgnoreCase)))
            {
                reason = $"'{outputName}' already exists in '{row.Selection.Group.Name}'.";
                return false;
            }
        }

        if (!_plugin.ModelBridge.Status.Available)
        {
            reason = "Model tools are unavailable.";
            return false;
        }
        if (!_plugin.Solver.Ready || !_plugin.Solver.ConversionReady)
        {
            reason = "RavaFit is still getting ready.";
            return false;
        }

        reason = string.Empty;
        return true;
    }

    private void ReconcileSelectedPenumbraMod()
    {
        if (_selectedMod is null || !_plugin.Penumbra.Available) return;

        var refreshed = _plugin.Penumbra.Mods.FirstOrDefault(mod => string.Equals(mod.Directory, _selectedMod.Directory, StringComparison.OrdinalIgnoreCase));
        if (refreshed is not null)
        {
            _selectedMod = refreshed;
            return;
        }

        _plugin.PreviewTextures.Clear();
        _selectedMod = null;
        _document = null;
        ResetOutfitRows(keepTargets: false);
        ResetSwapRows(keepTargets: false);
        _swapTargetRaceOverride = null;
        _animationSourceRaceOverride = null;
        _animationTargetRaceOverride = null;
        _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
        _customiseSelection = null;
        _customisePiercingBody = null;
        _customiseParts = [];
        ResetCustomisePreviewData();
        _customiseSelectedParts.Clear();
        _cleanupCandidates = [];
        _customiseCleanupSelected.Clear();
        _animationCleanupSelected.Clear();
        _cleanupFamilyFilter = string.Empty;
        _cleanupPreview = null;
        _selectionFilter = string.Empty;
        _bodyFilter = string.Empty;
        _bodyFilterOwner = string.Empty;
        _uiMessage = string.Empty;
        _uiMessageError = false;
        _plugin.AnimationPort.ResetStatus();
        RequestScrollTop();
    }

    private void SelectMod(PenumbraModInfo mod)
    {
        RequestScrollTop();
        _plugin.PreviewTextures.Clear();
        var modChanged = _selectedMod is null || !string.Equals(_selectedMod.Directory, mod.Directory, StringComparison.OrdinalIgnoreCase);
        _selectedMod = mod;
        _document = null;
        ResetOutfitRows(keepTargets: !modChanged);
        ResetSwapRows(keepTargets: !modChanged);
        _animationSourceRaceOverride = null;
        if (modChanged)
        {
            _swapTargetRaceOverride = null;
            _animationTargetRaceOverride = null;
            _animationSkeletonChoiceId = AnimationSkeletonService.StandardChoiceId;
            _selectionFilter = string.Empty;
            _bodyFilter = string.Empty;
            _bodyFilterOwner = string.Empty;
        }
        _modFilter = string.Empty;
        _customiseSelection = null;
        _customisePiercingBody = null;
        _customisePiercingBodies = [];
        _customisePiercingBodiesLoading = false;
        _customisePiercingBodiesKey = string.Empty;
        _customiseParts = [];
        ResetCustomisePreviewData();
        _customisePreviewMin = Vector3.Zero;
        _customisePreviewMax = Vector3.One;
        _customiseSelectedParts.Clear();
        _customisePartToggleNames.Clear();
        _customisePartColourSlots.Clear();
        _customiseNextColourSlot = 0;
        _customiseCombinedToggleName = string.Empty;
        _customiseHoveredPart = -1;
        _customisePreviewPan = Vector2.Zero;
        _customisePreviewFocusCentre = null;
        _customisePreviewFocusRadius = null;
        _customisePreviewZoom = 1f;
        _customiseInspecting = false;
        _customiseInspectionComplete = false;
        _cleanupCandidates = [];
        _customiseCleanupSelected.Clear();
        _animationCleanupSelected.Clear();
        _cleanupFamilyFilter = string.Empty;
        _cleanupPreview = null;
        _uiMessage = string.Empty;
        _uiMessageError = false;
        _plugin.AnimationPort.ResetStatus();

        try
        {
            _document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            BuildOutfitChoices();
            RefreshCleanupCandidates();
        }
        catch (Exception ex)
        {
            if (_currentTab != MainTab.AnimationPort)
                SetMessage(ex.Message, true);
        }
    }

    private void SelectBodyImportMod(PenumbraModInfo mod)
    {
        RequestScrollTop();
        _bodyImportMod = mod;
        _bodyImportDocument = null;
        _bodyImportChoices.Clear();
        _bodyImportChoice = null;
        _bodyImportBodyName = mod.Name;
        _bodyImportVariantName = string.Empty;
        SetMessage(string.Empty, false);

        try
        {
            _bodyImportDocument = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            BuildBodyImportChoices();
            if (_bodyImportChoices.Count == 1)
            {
                _bodyImportChoice = _bodyImportChoices[0];
                _bodyImportVariantName = _bodyImportChoice.Option.Name;
            }
        }
        catch (Exception ex)
        {
            SetMessage(ex.Message, true);
        }
    }

    private void BuildBodyImportChoices()
    {
        _bodyImportChoices.Clear();
        if (_bodyImportDocument is null)
            return;

        var defaultOption = new V4OptionInfo(null, "Default", new JsonObject());
        var defaultGroup = new V4GroupInfo(null, "Base body", "Single", new JsonObject(), [defaultOption]);
        AddBodyImportChoice(defaultGroup, defaultOption, _bodyImportDocument.GetDefaultModelRedirects());

        foreach (var group in _bodyImportDocument.Groups)
        {
            foreach (var option in group.Options)
                AddBodyImportChoice(group, option, _bodyImportDocument.GetOptionModelRedirects(group.StableKey, option.StableKey));
        }

        _bodyImportChoices.Sort((left, right) => string.Compare(left.Label, right.Label, StringComparison.OrdinalIgnoreCase));
    }

    private void AddBodyImportChoice(V4GroupInfo group, V4OptionInfo option, IReadOnlyList<ModelRedirect> redirects)
    {
        if (_bodyImportDocument is null)
            return;
        var models = new List<BodyImportModelChoice>();
        foreach (var model in redirects)
        {
            if (!IsCatalogueBodyModelPath(model.GamePath))
                continue;
            var slot = GetModelSlot(model.GamePath);
            var raceCode = GetModelRaceCode(model.GamePath);
            if (slot is null || raceCode is null)
                continue;
            try
            {
                var physical = _bodyImportDocument.ResolvePhysicalPath(model);
                if (File.Exists(physical))
                    models.Add(new BodyImportModelChoice(model, slot, raceCode, physical));
            }
            catch
            {
                // Skip broken redirects in the body picker.
            }
        }

        if (models.Count == 0)
            return;
        var slots = string.Join(", ", models.Select(model => model.Slot).Distinct().OrderBy(slot => Array.IndexOf(BodySlots.All, slot)));
        _bodyImportChoices.Add(new BodyImportChoice(group, option, models, $"{group.Name} / {option.Name} · {slots}"));
    }

    private static bool IsCatalogueBodyModelPath(string gamePath)
    {
        var path = gamePath.Replace('\\', '/');
        return path.Contains("/obj/body/", StringComparison.OrdinalIgnoreCase)
            || path.Contains("/equipment/e0000/", StringComparison.OrdinalIgnoreCase);
    }

    private void StartBodyImport()
    {
        if (_bodyImportBusy || _bodyImportMod is null || _bodyImportChoice is null)
            return;

        var mod = _bodyImportMod;
        var choice = _bodyImportChoice;
        var request = new CustomBodyImportRequest(
            _bodyImportBodyName.Trim(),
            _bodyImportVariantName.Trim(),
            mod.Name,
            choice.Group.Name,
            choice.Option.Name,
            choice.Models.Select(model => new CustomBodyImportModel(model.Slot, model.RaceCode, model.Model.GamePath, model.Model.RelativePath, model.PhysicalPath)).ToArray());

        _bodyImportBusy = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var result = await _plugin.Bodies.ImportCustomBodyAsync(request).ConfigureAwait(false);
                _uiActions.Enqueue(() => SetMessage($"Added {result.BodyName} / {result.VariantName} to your catalogue.", false));
            }
            finally
            {
                _uiActions.Enqueue(() => _bodyImportBusy = false);
            }
        });
    }

    private void StartRaceSwapConversion()
    {
        if (_selectedMod is null || _document is null)
            return;

        var selectedMod = _selectedMod;
        var identity = GetSwapTargetIdentity();
        var requests = new List<RaceSwapConversionRequest>();
        foreach (var row in _swapRows.Values.Where(row => row.Enabled))
        {
            if (row.Selection is null || row.Target is null)
            {
                SetMessage($"{row.Slot} is not ready to convert.", true);
                return;
            }
            if (!TryBuildSwapSlotSelections(row, out var slots, out var reason))
            {
                SetMessage(string.IsNullOrWhiteSpace(reason) ? $"{row.Slot} is not ready to convert." : reason, true);
                return;
            }
            requests.Add(new RaceSwapConversionRequest(selectedMod.Directory, selectedMod.Name, selectedMod.ModRoot,
                row.Selection.Group.StableKey, row.Selection.Option.StableKey, [row.Selection.Model], slots,
                GetRaceSwapOutputOptionName(row.Target, identity), identity.Code,
                SourceContainsBody: row.Analysis?.SourceContainsBody,
                SupportContext: _swapRows.Values.Select(context => new FitSupportSelection(context.Slot, context.Source, context.Target)).ToArray()));
        }

        foreach (var accessory in _swapAccessoryRows.Values.Where(row => row.Enabled))
        {
            if (accessory.Selection is null || accessory.Analysis is null)
            {
                SetMessage($"{accessory.Slot} accessory is not ready to port.", true);
                return;
            }
            if (!TryBuildAccessorySlotSelections(accessory, swap: true, out var slots, out var reason))
            {
                SetMessage(string.IsNullOrWhiteSpace(reason) ? $"{accessory.Slot} accessory is not ready to port." : reason, true);
                return;
            }
            var target = accessory.Targets[accessory.Analysis.PrimarySlot];
            if (target is null) { SetMessage($"Pick a {accessory.Analysis.PrimarySlot} target body under {accessory.Slot}.", true); return; }
            requests.Add(new RaceSwapConversionRequest(selectedMod.Directory, selectedMod.Name, selectedMod.ModRoot,
                accessory.Selection.Group.StableKey, accessory.Selection.Option.StableKey, [accessory.Selection.Model], slots,
                GetRaceSwapOutputOptionName(target, identity), identity.Code, accessory.Analysis.PrimarySlot, accessory.Analysis.SourceContainsBody, false,
                SupportContext: _swapRows.Values.Select(context => new FitSupportSelection(context.Slot, context.Source, context.Target)).ToArray()));
        }

        var allowPreview = _allowClearancePreview;
        _ = RunUiTask(async () =>
        {
            var results = await _plugin.Conversion.RunRaceSwapOutfitConversionAsync(requests, allowClearancePreview: allowPreview).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                ReloadSwapRowsAfterWrite(selectedMod);
                ResetOutfitRows(keepTargets: true);
                SetMessage($"Created {identity.DisplayName} port. Enable the new model options on the Race / Gender Ports page in Penumbra.", false);
            });
        });
    }

    private bool ReloadSwapRowsAfterWrite(PenumbraModInfo mod)
    {
        var snapshots = _swapRows.ToDictionary(pair => pair.Key, pair => new
        {
            Identity = pair.Value.Selection?.Identity,
            pair.Value.Enabled,
            pair.Value.Source,
            pair.Value.Target,
            pair.Value.Analysis,
            pair.Value.SourceUserOverride,
            pair.Value.SourceInferred,
            pair.Value.SourceAutoPriority,
        }, StringComparer.OrdinalIgnoreCase);

        try
        {
            _document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            BuildOutfitChoices();
            foreach (var (slot, snapshot) in snapshots)
            {
                var row = _swapRows[slot];
                row.Selection = snapshot.Identity is null ? null : _outfitChoices[slot].FirstOrDefault(choice => string.Equals(choice.Identity, snapshot.Identity, StringComparison.OrdinalIgnoreCase));
                row.Enabled = snapshot.Enabled && row.Selection is not null;
                row.Source = snapshot.Source;
                row.Target = snapshot.Target;
                row.Analysis = snapshot.Analysis;
                row.SourceUserOverride = snapshot.SourceUserOverride;
                row.SourceInferred = snapshot.SourceInferred;
                row.SourceAutoPriority = snapshot.SourceAutoPriority;
                row.Analysing = false;
                row.Status = string.Empty;
            }
            return true;
        }
        catch (Exception ex)
        {
            SetMessage($"Penumbra reloaded, but RavaFit could not restore the race-swap selection: {ex.Message}", true);
            return false;
        }
    }

    private void StartConversion()
    {
        if (_selectedMod is null || _document is null)
            return;

        var selectedMod = _selectedMod;
        var requests = new List<ConversionRequest>();
        foreach (var row in _outfitRows.Values.Where(row => row.Enabled))
        {
            if (row.Selection is null || row.Target is null)
            {
                SetMessage($"{row.Slot} is not ready to convert.", true);
                return;
            }

            if (!TryBuildSlotSelections(row, out var slots, out var reason))
            {
                SetMessage(string.IsNullOrWhiteSpace(reason) ? $"{row.Slot} is not ready to convert." : reason, true);
                return;
            }

            requests.Add(new ConversionRequest(selectedMod.Directory, selectedMod.Name, selectedMod.ModRoot,
                row.Selection.Group.StableKey, row.Selection.Option.StableKey, [row.Selection.Model], slots, GetOutputOptionName(row.Target),
                SourceContainsBody: row.Analysis?.SourceContainsBody,
                SupportContext: _outfitRows.Values.Select(context => new FitSupportSelection(context.Slot, _convertUseVanilla ? null : context.Source, context.Target)).ToArray()));
        }

        foreach (var accessory in _accessoryRows.Values.Where(row => row.Enabled))
        {
            if (accessory.Selection is null || accessory.Analysis is null)
            {
                SetMessage($"{accessory.Slot} accessory is not ready to convert.", true);
                return;
            }
            if (!TryBuildAccessorySlotSelections(accessory, swap: false, out var slots, out var reason))
            {
                SetMessage(string.IsNullOrWhiteSpace(reason) ? $"{accessory.Slot} accessory is not ready to convert." : reason, true);
                return;
            }
            var target = accessory.Targets[accessory.Analysis.PrimarySlot];
            if (target is null) { SetMessage($"Pick a {accessory.Analysis.PrimarySlot} target body under {accessory.Slot}.", true); return; }
            requests.Add(new ConversionRequest(selectedMod.Directory, selectedMod.Name, selectedMod.ModRoot,
                accessory.Selection.Group.StableKey, accessory.Selection.Option.StableKey, [accessory.Selection.Model], slots, GetOutputOptionName(target),
                accessory.Analysis.PrimarySlot, accessory.Analysis.SourceContainsBody, false,
                SupportContext: _outfitRows.Values.Select(context => new FitSupportSelection(context.Slot, _convertUseVanilla ? null : context.Source, context.Target)).ToArray()));
        }

        var allowPreview = _allowClearancePreview;
        _ = RunUiTask(async () =>
        {
            var results = await _plugin.Conversion.RunOutfitConversionAsync(requests, allowClearancePreview: allowPreview).ConfigureAwait(false);
            _uiActions.Enqueue(() =>
            {
                ReloadOutfitRowsAfterWrite(selectedMod);
                ResetSwapRows(keepTargets: true);
                SetMessage($"Converted {requests.Count} outfit item{(requests.Count == 1 ? string.Empty : "s")} and added {results.Count} target option{(results.Count == 1 ? string.Empty : "s")}.", false);
            });
        });
    }

    private bool ReloadOutfitRowsAfterWrite(PenumbraModInfo mod)
    {
        var snapshots = _outfitRows.ToDictionary(pair => pair.Key, pair => new
        {
            Identity = pair.Value.Selection?.Identity,
            pair.Value.Enabled,
            pair.Value.Source,
            pair.Value.Target,
            pair.Value.Analysis,
            pair.Value.SourceUserOverride,
            pair.Value.SourceInferred,
            pair.Value.SourceAutoPriority,
        }, StringComparer.OrdinalIgnoreCase);

        try
        {
            _document = PenumbraV4Document.Load(Path.Combine(mod.ModRoot, "meta.json"));
            BuildOutfitChoices();
            foreach (var (slot, snapshot) in snapshots)
            {
                var row = _outfitRows[slot];
                row.Selection = snapshot.Identity is null ? null : _outfitChoices[slot].FirstOrDefault(choice => string.Equals(choice.Identity, snapshot.Identity, StringComparison.OrdinalIgnoreCase));
                row.Enabled = snapshot.Enabled && row.Selection is not null;
                row.Source = snapshot.Source;
                row.Target = snapshot.Target;
                row.Analysis = snapshot.Analysis;
                row.SourceUserOverride = snapshot.SourceUserOverride;
                row.SourceInferred = snapshot.SourceInferred;
                row.SourceAutoPriority = snapshot.SourceAutoPriority;
                row.Analysing = false;
                row.Status = string.Empty;
            }

            return true;
        }
        catch (Exception ex)
        {
            SetMessage($"Penumbra reloaded, but RavaFit could not refresh the outfit rows: {ex.Message}", true);
            return false;
        }
    }

    private async Task RunUiTask(Func<Task> action)
    {
        SetMessage(string.Empty, false);
        try
        {
            await action().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _uiActions.Enqueue(() => SetMessage(ex.Message, true));
        }
    }

    private void SetMessage(string message, bool error)
    {
        _uiMessage = message;
        _uiMessageError = error;
    }
}
