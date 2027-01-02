using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.Utility.Raii;
using RavaFit.Core.Animation;
using RavaFit.Core.Models;
using RavaFit.Services;

namespace RavaFit.Windows;

internal sealed partial class MainWindow
{
    private string? _editAnimationFamily;
    private string? _editAnimationMod;
    private bool _editRemoveStartup;
    private bool _editSkirt;
    private bool _editTail;
    private bool _editSeamless;
    private bool _editAnimationRunning;
    private string _editFamiliesCacheKey = string.Empty;
    private IReadOnlyList<AnimationEditPlan.Family> _editFamilies = [];
    private IReadOnlyList<VanillaAnimationAsset>? _editNamesCatalogue;
    private readonly Dictionary<string, string> _editNames = new(StringComparer.OrdinalIgnoreCase);

    private IReadOnlyList<AnimationEditPlan.Family> GetCachedEditFamilies()
    {
        if (_selectedMod is not { } mod) return [];
        var key = $"{mod.ModRoot}|{File.GetLastWriteTimeUtc(Path.Combine(mod.ModRoot, "meta.json")).Ticks}";
        if (_editFamiliesCacheKey != key)
        {
            _editFamiliesCacheKey = key;
            _editFamilies = _plugin.AnimationPort.GetAnimationEditFamilies(mod);
            _editNames.Clear();
        }
        if (!ReferenceEquals(_editNamesCatalogue, _vanillaAnimationAssets))
        {
            _editNamesCatalogue = _vanillaAnimationAssets;
            _editNames.Clear();
        }
        return _editFamilies;
    }

    private void DrawAnimationEditTab()
    {
        RavaFitUiChrome.DrawSectionTitle("Edit animation", "Choose one of your animation mods.");
        using (RavaFitUiChrome.BeginCard("##RavaFitAnimationEditCard"))
        {
            using (ImRaii.Disabled(_plugin.AnimationPort.Busy || _editAnimationRunning))
            {
                if (ImGui.BeginTable("##AnimationEditSource", 2, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.NoSavedSettings))
                {
                    ImGui.TableSetupColumn("##AnimationEditLabel", ImGuiTableColumnFlags.WidthFixed, GetFieldColumnWidth());
                    ImGui.TableSetupColumn("##AnimationEditValue", ImGuiTableColumnFlags.WidthStretch, 1f);
                    DrawFieldRow("Mod", DrawModPicker);
                    ImGui.EndTable();
                }
            }
            if (_selectedMod is null)
            {
                DrawMessage();
                return;
            }
            if (_editAnimationMod != _selectedMod.Directory)
            {
                _editAnimationMod = _selectedMod.Directory;
                _editAnimationFamily = null;
                _editRemoveStartup = _editSkirt = _editTail = _editSeamless = false;
            }
            var families = GetCachedEditFamilies();
            if (families.Count > 0)
            {
                StartLoadVanillaAnimationCatalogue();
                if (!families.Any(family => family.Id == _editAnimationFamily))
                    _editAnimationFamily = families[0].Id;
                var selected = families.First(family => family.Id == _editAnimationFamily);
                using (ImRaii.Disabled(_plugin.AnimationPort.Busy || _editAnimationRunning))
                {
                    if (families.Count > 1)
                    {
                        ImGui.SetNextItemWidth(-1);
                        using var combo = ImRaii.Combo("##AnimationEditFamily", DescribeEditAnimation(selected));
                        if (combo.Success)
                            foreach (var family in families)
                                if (SelectComboOption(DescribeEditAnimation(family) + "##" + family.Id, family.Id == _editAnimationFamily))
                                    { _editAnimationFamily = family.Id; selected = family; }
                    }
                    else ImGui.TextWrapped(DescribeEditAnimation(selected));
                    var canRepeat = selected.GamePaths.Any(AnimationEditPlan.IsLoop);
                    if (!canRepeat) _editSeamless = false;
                    using (ImRaii.Disabled(!canRepeat))
                        ImGui.Checkbox("Make loop seamless", ref _editSeamless);
                    if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
                        ImGui.SetTooltip(canRepeat ? "Finds a natural repeat point by comparing the movement across several frames, then smooths the join."
                            : "To make a one-shot animation repeat, port it to a repeating emote first.");
                    var canStart = selected.GamePaths.Any(path => AnimationEditPlan.IsStartup(path) || AnimationEditPlan.IsLoop(path));
                    if (!canStart) _editRemoveStartup = false;
                    using (ImRaii.Disabled(!canStart))
                        ImGui.Checkbox("Remove startup animation", ref _editRemoveStartup);
                    if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
                        ImGui.SetTooltip("Skip straight to the repeating animation. The original startup file is kept in the mod.");
                    EditAnimationCheck("Add skirt physics to animation", ref _editSkirt,
                        "Adds natural skirt movement based on the hips, legs and movement already in the animation.");
                    EditAnimationCheck("Add tail physics to animation", ref _editTail,
                        "Adds smooth tail movement based on the existing animation. The character needs a compatible tail.");
                }
                ImGuiHelpers.ScaledDummy(5f);
                RavaFitUiChrome.DrawMutedWrappedText("Edits create a new copy. Your original mod stays as it is.");
                var busy = _plugin.AnimationPort.Busy || _editAnimationRunning;
                if (busy)
                {
                    var progress = _plugin.AnimationPort.Progress;
                    ImGui.ProgressBar(progress.Progress, new Vector2(-1f, 0f));
                    if (!string.IsNullOrWhiteSpace(progress.Detail)) RavaFitUiChrome.DrawMutedWrappedText(progress.Detail);
                }
                using (ImRaii.Disabled(busy || _plugin.Cleanup.Busy || _plugin.Conversion.Busy
                    || !(_editRemoveStartup || _editSkirt || _editTail || _editSeamless)))
                {
                    if (ImGui.Button("Create edited animation", new Vector2(-1, 34f * ImGuiHelpers.GlobalScale)))
                        StartEditAnimation(selected);
                }
            }
            else RavaFitUiChrome.DrawMutedWrappedText("This mod has no editable player animations.");
        }

        ImGuiHelpers.ScaledDummy(8f);
        RavaFitUiChrome.DrawSectionTitle("Remove sounds and effects", "Remove unwanted extras from the selected mod.");
        using (RavaFitUiChrome.BeginCard("##RavaFitAnimationEditExtras"))
        {
            DrawCleanupCandidateList(_cleanupCandidates, _animationCleanupSelected, ref _animationCleanupFilter,
                candidate => (candidate.Kinds & (ModOptionKind.Sound | ModOptionKind.Vfx)) != 0 &&
                    (candidate.Kinds & ModOptionKind.Animation) == 0, "##AnimationCleanup");
            ImGui.TextColored(ErrorColour, "These removals are permanent.");
            DrawCleanupRemovalControls(_animationCleanupSelected, "animation");
            if (_plugin.Cleanup.Busy && !string.IsNullOrWhiteSpace(_plugin.Cleanup.Status))
                RavaFitUiChrome.DrawMutedWrappedText(_plugin.Cleanup.Status);
        }
        DrawMessage();
    }

    private string DescribeEditAnimation(AnimationEditPlan.Family family)
    {
        if (_editNames.TryGetValue(family.Id, out var label)) return label;
        var names = _vanillaAnimationAssets.Where(asset => asset.Variants.SelectMany(v => v.GamePaths)
                .Any(path => family.GamePaths.Contains(AnimationPathPlan.Normalize(path), StringComparer.OrdinalIgnoreCase)))
            .Select(asset => asset.Name.Split(" · ", StringSplitOptions.None)[0]).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(name => name.Length).ToArray();
        return _editNames[family.Id] = names.FirstOrDefault() ?? family.FallbackName;
    }

    private static void EditAnimationCheck(string label, ref bool value, string help)
    {
        ImGui.Checkbox(label, ref value);
        if (ImGui.IsItemHovered()) ImGui.SetTooltip(help);
    }

    private void StartEditAnimation(AnimationEditPlan.Family family)
    {
        if (_selectedMod is null || _editAnimationRunning) return;
        var mod = _selectedMod;
        var removeStart = _editRemoveStartup;
        var seamless = _editSeamless;
        var physics = (_editSkirt ? SecondaryMotionOptions.Skirt : SecondaryMotionOptions.None)
            | (_editTail ? SecondaryMotionOptions.Tail : SecondaryMotionOptions.None);
        _editAnimationRunning = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var result = await _plugin.AnimationPort.EditAnimationAsync(mod, family.GamePaths, removeStart, physics, seamlessLoop: seamless).ConfigureAwait(false);
                _uiActions.Enqueue(() => SetMessage($"Created '{result.ModName}'. Enable the new copy in Penumbra instead of the original." +
                    (result.UnchangedPhysicsFiles > 0 ? " Some animations needed no extra movement and were kept unchanged." : "") +
                    (result.UnsupportedFiles > 0 ? $" {result.UnsupportedFiles} unsupported variants were left as originally authored. Details are in the log." : ""),
                    false));
            }
            finally { _uiActions.Enqueue(() => _editAnimationRunning = false); }
        });
    }
}
