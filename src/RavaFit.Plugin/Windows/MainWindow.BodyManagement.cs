using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.Utility.Raii;
using RavaFit.Core.Models;

namespace RavaFit.Windows;

internal sealed partial class MainWindow
{
    private const string UserBodyFamily = "Your Bodies";
    private const string ImportBodyFamily = "Import Body";
    private const string SkeletonFamily = "Skeletons";
    private const string AllBodyFamilies = "All families";
    private string _bodyManagementFamily = string.Empty;
    private string _bodyManagementFilter = string.Empty;
    private string _bodyPickerFamily = AllBodyFamilies;
    private string _piercingPickerFamily = AllBodyFamilies;
    private bool _refreshOutfitBodyAnalysis;
    private bool _refreshSwapBodyAnalysis;

    private string BodyFamily(BodyVariantInfo variant)
        => _plugin.Bodies.IsUserBody(variant) ? UserBodyFamily : variant.Collection;

    private string BodyPickerLabel(BodyVariantInfo variant)
        => $"{variant.DisplayBodyName} / {variant.DisplayVariantName}";

    private void DrawBodyCatalogueTab()
    {
        var installed = _plugin.Bodies.AllVariants;
        var families = installed.Where(variant => !_plugin.Bodies.IsUserBody(variant))
            .Select(BodyFamily).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(family => string.Equals(family, "Bibo", StringComparison.OrdinalIgnoreCase) ? 0
                : string.Equals(family, "Gen3", StringComparison.OrdinalIgnoreCase) ? 1 : 2)
            .ThenBy(family => family, StringComparer.OrdinalIgnoreCase)
            .Append(ImportBodyFamily).Append(SkeletonFamily).Append(UserBodyFamily).ToArray();

        if (!families.Contains(_bodyManagementFamily, StringComparer.OrdinalIgnoreCase))
            _bodyManagementFamily = families[0];
        DrawResponsiveSegmentTabs(families.Select(family =>
            (family, string.Equals(_bodyManagementFamily, family, StringComparison.OrdinalIgnoreCase), (Action)(() =>
            {
                if (string.Equals(_bodyManagementFamily, family, StringComparison.OrdinalIgnoreCase)) return;
                _bodyManagementFamily = family;
                _bodyManagementFilter = string.Empty;
                RequestScrollTop();
            }))).ToArray(), 96f);
        ImGuiHelpers.ScaledDummy(7f);

        if (string.Equals(_bodyManagementFamily, ImportBodyFamily, StringComparison.OrdinalIgnoreCase))
        {
            DrawBodyImportTab();
            return;
        }

        if (string.Equals(_bodyManagementFamily, SkeletonFamily, StringComparison.OrdinalIgnoreCase))
        {
            DrawSkeletonLibraryTab();
            return;
        }

        RavaFitUiChrome.DrawSectionTitle(_bodyManagementFamily,
            "Enable or disable whole bodies. All their slots and variants follow the same setting; installed files are never removed.");
        using var card = RavaFitUiChrome.BeginCard("##RavaFitManageBodiesCard");
        var variants = installed.Where(variant =>
            string.Equals(BodyFamily(variant), _bodyManagementFamily, StringComparison.OrdinalIgnoreCase));
        var groups = variants.GroupBy(_plugin.Bodies.BodyKey, StringComparer.OrdinalIgnoreCase)
            .OrderBy(group => group.First().DisplayBodyName, StringComparer.OrdinalIgnoreCase)
            .ThenBy(group => group.Key, StringComparer.OrdinalIgnoreCase).ToArray();
        if (groups.Length == 0)
        {
            RavaFitUiChrome.DrawMutedText(string.Equals(_bodyManagementFamily, UserBodyFamily, StringComparison.OrdinalIgnoreCase)
                ? "No custom bodies added yet. Use Import Body to add your own."
                : "No bodies are installed in this family.");
            return;
        }

        var enabledCount = groups.Count(group => _plugin.Bodies.IsEnabled(group.First()));
        RavaFitUiChrome.DrawMutedText($"{enabledCount} of {groups.Length} bodies enabled");
        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextWithHint("##ManageBodiesSearch", "Search bodies, slots or variants...", ref _bodyManagementFilter, 128);
        ImGuiHelpers.ScaledDummy(5f);

        var visible = groups.Where(group => string.IsNullOrWhiteSpace(_bodyManagementFilter) ||
            group.Any(variant => variant.DisplayBodyName.Contains(_bodyManagementFilter, StringComparison.OrdinalIgnoreCase) ||
                                 variant.DisplayVariantName.Contains(_bodyManagementFilter, StringComparison.OrdinalIgnoreCase) ||
                                 variant.Slot.Contains(_bodyManagementFilter, StringComparison.OrdinalIgnoreCase))).ToArray();
        if (visible.Length == 0)
        {
            RavaFitUiChrome.DrawMutedText("No matching bodies.");
            return;
        }

        var busy = _plugin.Conversion.Busy || _plugin.Customise.Busy || _bodyImportBusy;
        if (busy) RavaFitUiChrome.DrawMutedText("Body availability can be changed when the current operation finishes.");
        if (ImGui.GetContentRegionAvail().X < 520f * ImGuiHelpers.GlobalScale)
        {
            foreach (var group in visible)
            {
                var body = group.First();
                var enabled = _plugin.Bodies.IsEnabled(body);
                using (ImRaii.Disabled(busy))
                {
                    if (ImGui.Checkbox($"##BodyEnabled_{group.Key}", ref enabled) && _plugin.Bodies.SetBodyEnabled(body, enabled))
                    {
                        _plugin.Configuration.DisabledBodyKeys = _plugin.Bodies.DisabledBodyKeys;
                        _plugin.SaveConfiguration();
                        OnBodyAvailabilityChanged();
                    }
                }
                ImGui.SameLine();
                ImGui.TextWrapped(body.DisplayBodyName);
                RavaFitUiChrome.DrawMutedWrappedText($"{group.Count()} variants · {string.Join(", ", BodySlots.All.Where(slot => group.Any(v => string.Equals(v.Slot, slot, StringComparison.OrdinalIgnoreCase))))}");
                ImGui.Separator();
            }
            return;
        }
        if (ImGui.BeginTable("##RavaFitManagedBodies", 4, ImGuiTableFlags.SizingStretchProp | ImGuiTableFlags.RowBg | ImGuiTableFlags.NoSavedSettings))
        {
            ImGui.TableSetupColumn("Enabled", ImGuiTableColumnFlags.WidthFixed, 64f * ImGuiHelpers.GlobalScale);
            ImGui.TableSetupColumn("Body", ImGuiTableColumnFlags.WidthStretch, 1.6f);
            ImGui.TableSetupColumn("Slots", ImGuiTableColumnFlags.WidthStretch, 1f);
            ImGui.TableSetupColumn("Variants", ImGuiTableColumnFlags.WidthFixed, 76f * ImGuiHelpers.GlobalScale);
            ImGui.TableHeadersRow();
            foreach (var group in visible)
            {
                var body = group.First();
                var enabled = _plugin.Bodies.IsEnabled(body);
                ImGui.TableNextRow();
                ImGui.TableNextColumn();
                using (ImRaii.Disabled(busy))
                {
                    if (ImGui.Checkbox($"##BodyEnabled_{group.Key}", ref enabled) && _plugin.Bodies.SetBodyEnabled(body, enabled))
                    {
                        _plugin.Configuration.DisabledBodyKeys = _plugin.Bodies.DisabledBodyKeys;
                        _plugin.SaveConfiguration();
                        OnBodyAvailabilityChanged();
                    }
                }
                ImGui.TableNextColumn();
                ImGui.TextWrapped(body.DisplayBodyName);
                ImGui.TableNextColumn();
                ImGui.TextWrapped(string.Join(", ", BodySlots.All.Where(slot =>
                    group.Any(variant => string.Equals(variant.Slot, slot, StringComparison.OrdinalIgnoreCase)))));
                ImGui.TableNextColumn();
                ImGui.TextUnformatted(group.Count().ToString());
                if (ImGui.IsItemHovered())
                {
                    using (ImRaii.Tooltip())
                    {
                        foreach (var slot in BodySlots.All)
                        {
                            var names = group.Where(variant => string.Equals(variant.Slot, slot, StringComparison.OrdinalIgnoreCase))
                                .Select(variant => variant.DisplayVariantName).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
                            if (names.Length > 0) ImGui.TextWrapped($"{slot}: {string.Join(", ", names)}");
                        }
                    }
                }
            }
            ImGui.EndTable();
        }
    }

    private IReadOnlyList<BodyVariantInfo> FilterByBodyFamily(string id, IReadOnlyList<BodyVariantInfo> available, ref string selected)
    {
        var families = available.Select(BodyFamily).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(family => string.Equals(family, UserBodyFamily, StringComparison.OrdinalIgnoreCase) ? 1 : 0)
            .ThenBy(family => family, StringComparer.OrdinalIgnoreCase).ToArray();
        if (!string.Equals(selected, AllBodyFamilies, StringComparison.OrdinalIgnoreCase) &&
            !families.Contains(selected, StringComparer.OrdinalIgnoreCase)) selected = AllBodyFamilies;
        if (families.Length > 1)
        {
            ImGui.SetNextItemWidth(-1);
            using var combo = ImRaii.Combo($"##{id}Family", selected);
            if (combo.Success)
            {
                foreach (var family in families.Prepend(AllBodyFamilies))
                    if (SelectComboOption(family, string.Equals(family, selected, StringComparison.OrdinalIgnoreCase)))
                        selected = family;
            }
        }
        // Do not filter a unique available family behind a stale selector.
        if (families.Length <= 1) return available;
        var chosen = selected;
        return string.Equals(chosen, AllBodyFamilies, StringComparison.OrdinalIgnoreCase)
            ? available : available.Where(variant => string.Equals(BodyFamily(variant), chosen, StringComparison.OrdinalIgnoreCase)).ToArray();
    }

    internal void OnAssetsActivated()
    {
        // Rebind selections to the newly installed catalogue paths; retaining
        // an object from the previous catalogue can fit against stale assets.
        BodyVariantInfo? Rebind(BodyVariantInfo? selected)
        {
            if (selected is null) return null;
            var key = _plugin.Bodies.BodyKey(selected);
            return _plugin.Bodies.ForSlot(selected.Slot).FirstOrDefault(candidate =>
                string.Equals(_plugin.Bodies.BodyKey(candidate), key, StringComparison.OrdinalIgnoreCase)
                && string.Equals(candidate.VariantId, selected.VariantId, StringComparison.OrdinalIgnoreCase));
        }

        foreach (var row in _outfitRows.Values.Concat(_swapRows.Values))
        {
            row.Source = Rebind(row.Source);
            row.Target = Rebind(row.Target);
            if (row.Source is null) row.SourceUserOverride = false;
        }
        foreach (var row in _accessoryRows.Values.Concat(_swapAccessoryRows.Values))
            foreach (var slot in BodySlots.All)
            {
                row.Sources[slot] = Rebind(row.Sources[slot]);
                row.Targets[slot] = Rebind(row.Targets[slot]);
                if (row.Sources[slot] is null) row.SourceUserOverrides.Remove(slot);
            }
        _customisePiercingBody = Rebind(_customisePiercingBody);
        OnBodyAvailabilityChanged();
        ResetCustomisePreviewData();
        _customiseParts = [];
        _customiseSelectedParts.Clear();
        _customisePartToggleNames.Clear();
        _customisePartColourSlots.Clear();
        _customiseNextColourSlot = 0;
        _customiseInspectionComplete = false;
    }

    private void OnBodyAvailabilityChanged()
    {
        // Manual selections remain when enabled; invalid or inferred selections
        // are cleared so revisiting each conversion tab re-runs source inference
        // under the new catalogue. In-flight and queued results become stale.
        foreach (var row in _outfitRows.Values.Concat(_swapRows.Values))
        {
            row.Cancellation?.Cancel();
            row.Cancellation?.Dispose();
            row.Cancellation = null;
            row.Revision++;
            row.Analysing = false;
            row.Analysis = null;
            row.Status = string.Empty;
            if (row.Target is not null && !_plugin.Bodies.IsEnabled(row.Target)) row.Target = null;
            if (!row.SourceUserOverride || (row.Source is not null && !_plugin.Bodies.IsEnabled(row.Source)))
            {
                row.Source = null;
                row.SourceUserOverride = false;
                row.SourceInferred = false;
                row.SourceAutoPriority = 0;
            }
        }
        foreach (var row in _accessoryRows.Values.Concat(_swapAccessoryRows.Values))
        {
            row.Cancellation?.Cancel();
            row.Cancellation?.Dispose();
            row.Cancellation = null;
            row.Revision++;
            row.Analysing = false;
            row.Analysis = null;
            row.Status = string.Empty;
            foreach (var slot in BodySlots.All)
            {
                if (row.Targets[slot] is { } target && !_plugin.Bodies.IsEnabled(target)) row.Targets[slot] = null;
                if (!row.SourceUserOverrides.Contains(slot) || (row.Sources[slot] is { } source && !_plugin.Bodies.IsEnabled(source)))
                {
                    row.Sources[slot] = null;
                    row.SourceUserOverrides.Remove(slot);
                }
            }
        }
        _refreshOutfitBodyAnalysis = true;
        _refreshSwapBodyAnalysis = true;
        _customisePiercingBodiesKey = string.Empty;
        _customisePiercingBodies = [];
        _customisePiercingBodiesLoading = false;
        if (_customisePiercingBody is not null && !_plugin.Bodies.IsEnabled(_customisePiercingBody))
            _customisePiercingBody = null;
    }

    private void RefreshBodyAnalyses(MainTab tab)
    {
        if (tab == MainTab.Convert && _refreshOutfitBodyAnalysis)
        {
            _refreshOutfitBodyAnalysis = false;
            foreach (var row in _outfitRows.Values.Where(row => row.Selection is not null)) StartOutfitAnalysis(row);
            foreach (var row in _accessoryRows.Values.Where(row => row.Selection is not null)) StartAccessoryAnalysis(row, swap: false);
        }
        else if (tab == MainTab.RaceSwap && _refreshSwapBodyAnalysis)
        {
            _refreshSwapBodyAnalysis = false;
            foreach (var row in _swapRows.Values.Where(row => row.Selection is not null)) StartSwapAnalysis(row);
            foreach (var row in _swapAccessoryRows.Values.Where(row => row.Selection is not null)) StartAccessoryAnalysis(row, swap: true);
        }
    }
}
