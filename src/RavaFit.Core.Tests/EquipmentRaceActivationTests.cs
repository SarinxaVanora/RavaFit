using System.Buffers.Binary;
using System.Text.Json.Nodes;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class EquipmentRaceActivationTests
{
    private const string VieraChest = "chara/equipment/e0042/model/c1801e0042_top.mdl";
    private const string VieraWrist = "chara/accessory/a0042/model/c1801a0042_wrs.mdl";
    private const string RoeChest = "chara/equipment/e0042/model/c0901e0042_top.mdl";

    [Fact]
    public void ReadsSparseEqdpBlocksAndRejectsTruncation()
    {
        // Three entries per block. The middle block is collapsed, and blocks 0/2
        // are stored in reverse order; offsets are entry counts, not byte offsets.
        var table = new byte[24];
        void Write(int offset, ushort value) => BinaryPrimitives.WriteUInt16LittleEndian(table.AsSpan(offset), value);
        Write(0, 0x01); Write(2, 3); Write(4, 3);
        Write(6, 3); Write(8, ushort.MaxValue); Write(10, 0);
        Write(12, 42); Write(14, 17); Write(16, 99);
        Write(18, 7); Write(20, 12); Write(22, 19);
        Assert.Equal(7, EquipmentRaceActivation.ReadGameEntry(table, 0));
        Assert.Equal(12, EquipmentRaceActivation.ReadGameEntry(table, 1));
        Assert.Equal(0, EquipmentRaceActivation.ReadGameEntry(table, 4));
        Assert.Equal(17, EquipmentRaceActivation.ReadGameEntry(table, 7));
        Assert.Equal(0, EquipmentRaceActivation.ReadGameEntry(table, 9));
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ReadGameEntry(table.AsSpan(0, 11), 0));
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ReadGameEntry(table.AsSpan(0, 23), 0));
        Write(2, 0);
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ReadGameEntry(table, 0));
    }

    [Theory]
    [InlineData(VieraChest, "Body", false, 4, 8)]
    [InlineData(VieraWrist, "Wrists", true, 16, 32)]
    [InlineData("chara/equipment/e0042/model/c1801e0042_glv.mdl", "Hands", false, 16, 32)]
    [InlineData("chara/equipment/e0042/model/c1801e0042_dwn.mdl", "Legs", false, 64, 128)]
    [InlineData("chara/equipment/e0042/model/c1801e0042_sho.mdl", "Feet", false, 256, 512)]
    [InlineData("chara/accessory/a0042/model/c1801a0042_rir.mdl", "RFinger", true, 64, 128)]
    [InlineData("chara/accessory/a0042/model/c1801a0042_ril.mdl", "LFinger", true, 256, 512)]
    public void ExactRaceSlotActivationPreservesOnlyActualMaterialBit(string path, string slot, bool accessory, int material, int model)
    {
        using var fixture = new Fixture();
        var target = EquipmentRaceActivation.ParseTarget(path);
        Assert.Equal(slot, target.Slot);
        Assert.Equal(accessory, target.Accessory);
        Assert.Equal(material, target.MaterialBit);
        Assert.Equal(model, target.ModelBit);
        Assert.Equal($"chara/xls/charadb/{(accessory ? "accessory" : "equipment")}deformerparameter/c1801.eqdp", target.EqdpGamePath);
        var document = fixture.Load();
        // Include unrelated entry bits, and verify none are copied into the selected slot's manipulation.
        var otherBits = 1023 & ~(material | model);
        var noMaterial = EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, (ushort)otherBits, null);
        var withMaterial = EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, (ushort)(otherBits | material), null);
        Assert.Equal(model, Entry(noMaterial));
        Assert.Equal(model | material, Entry(withMaterial));
        Assert.Equal("Eqdp", withMaterial!["Type"]!.GetValue<string>());
        Assert.Equal("Female", withMaterial["Manipulation"]!["Gender"]!.GetValue<string>());
        Assert.Equal("Viera", withMaterial["Manipulation"]!["Race"]!.GetValue<string>());
        Assert.Equal(42, withMaterial["Manipulation"]!["SetId"]!.GetValue<int>());
        Assert.Equal(slot, withMaterial["Manipulation"]!["Slot"]!.GetValue<string>());
    }

    [Fact]
    public void ChoosesActualSelectedMetadataInsteadOfGuessingFromSourceOrGame()
    {
        using var fixture = new Fixture();
        var target = EquipmentRaceActivation.ParseTarget(VieraChest);
        fixture.DefaultData["Manipulations"] = new JsonArray(Eqdp(target, 4));
        fixture.Chosen["Manipulations"] = new JsonArray(Eqdp(target, 0), Eqdp(EquipmentRaceActivation.ParseTarget(RoeChest), 4));
        fixture.Other["Manipulations"] = new JsonArray(Eqdp(target, 4));
        var settings = new Dictionary<string, IReadOnlyCollection<string>> { ["Original"] = ["Other"] };
        var document = fixture.SaveAndLoad();
        // The chosen source replaces another selected Single option; zero material from
        // the chosen exact target beats both the game and DefaultData material flags.
        Assert.Equal(8, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 12, settings)));
        Assert.Equal(8, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, null, settings)));
        fixture.Chosen.Remove("Manipulations");
        document = fixture.SaveAndLoad();
        Assert.Equal(12, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 0, settings)));
    }

    [Fact]
    public void UsesPenumbraGroupPriorityAndRefusesUnresolvedConflictingSettings()
    {
        using var fixture = new Fixture();
        var target = EquipmentRaceActivation.ParseTarget(VieraChest);
        fixture.Chosen["Manipulations"] = new JsonArray(Eqdp(target, 0));
        var other = fixture.AddOptional("Higher priority", 20, Eqdp(target, 4));
        var document = fixture.SaveAndLoad();
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 0, null));
        var settings = new Dictionary<string, IReadOnlyCollection<string>> { ["Original"] = ["Chosen"], ["Higher priority"] = ["On"] };
        Assert.Equal(12, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 0, settings)));
        settings["Higher priority"] = ["Off"];
        Assert.Equal(8, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 4, settings)));

        other["Condition"] = new JsonObject { ["Type"] = "Setting", ["Setting"] = fixture.Other["Id"]!.GetValue<string>() };
        document = fixture.SaveAndLoad();
        settings["Higher priority"] = ["On"];
        Assert.Equal(8, Entry(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", target, 4, settings)));
    }

    [Fact]
    public void UnknownDefaultWithoutAuthoritativeMetadataFailsAndBaseRaceNeedsNoActivation()
    {
        using var fixture = new Fixture();
        var document = fixture.Load();
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", EquipmentRaceActivation.ParseTarget(VieraChest), null, null));
        var baseRace = EquipmentRaceActivation.ParseTarget(VieraChest.Replace("c1801", "c0101"));
        Assert.Null(EquipmentRaceActivation.BuildManipulation(document, "Original", "Chosen", baseRace, null, null));
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ParseTarget(VieraChest.Replace("_top", "_wrs")));
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ParseTarget(VieraWrist.Replace("_wrs", "_top")));
        Assert.Throws<InvalidDataException>(() => EquipmentRaceActivation.ParseTarget(VieraChest.Replace("c1801e0042", "c1801e0043")));
    }

    [Fact]
    public async Task RaceWriterActivatesOnlyGeneratedSelectorsAndRefreshesVariantMaterialFromOriginal()
    {
        using var fixture = new Fixture();
        var target = EquipmentRaceActivation.ParseTarget(VieraChest);
        var wrist = EquipmentRaceActivation.ParseTarget(VieraWrist);
        var before = fixture.Load().Root["Groups"]![0]!.ToJsonString();
        var defaults = new Dictionary<string, ushort?> { [VieraChest] = 4, [VieraWrist] = 0 };
        var writer = new PenumbraV4Writer();
        var request = new V4AppendRequest(fixture.Meta, "Original", "Chosen", "M",
            new Dictionary<string, string> { [VieraChest] = "viera.mdl", [VieraWrist] = "wrist.mdl" });
        var added = await writer.AppendRaceSwapOptionsAsync([request], "1801", [], targetEqdpDefaults: defaults);
        Assert.Equal(2, added.Count);
        var document = fixture.Load();
        Assert.Equal(before, document.Root["Groups"]![0]!.ToJsonString());
        var chestGroup = document.Groups.Single(group => group.Node["RavaFitMarker"]?.GetValue<string>() == $"RavaFit racial model: {VieraChest}");
        var wristGroup = document.Groups.Single(group => group.Node["RavaFitMarker"]?.GetValue<string>() == $"RavaFit racial model: {VieraWrist}");
        Assert.Empty(chestGroup.Options[0].Node["Manipulations"]!.AsArray());
        Assert.Equal(12, Entry(chestGroup.Options[1].Node["Manipulations"]![0]!.AsObject()));
        Assert.Equal(32, Entry(wristGroup.Options[1].Node["Manipulations"]![0]!.AsObject()));

        // Existing selected generated variant is being replaced by this new variant, so its
        // snapshot cannot override changed original target flags for the new group choice.
        var root = JsonNode.Parse(File.ReadAllText(fixture.Meta))!.AsObject();
        root["Groups"]![0]!["Options"]![0]!["Manipulations"] = new JsonArray(Eqdp(target, 0));
        File.WriteAllText(fixture.Meta, root.ToJsonString());
        var settings = new Dictionary<string, IReadOnlyCollection<string>> { ["Original"] = ["Chosen"], [chestGroup.Name] = ["M"] };
        await writer.AppendRaceSwapOptionsAsync([request with { NewOptionName = "L", ModelRedirections = new Dictionary<string, string> { [VieraChest] = "viera-large.mdl" } }],
            "1801", [], targetEqdpDefaults: defaults, activeSettings: settings);
        document = fixture.Load();
        chestGroup = document.Groups.Single(group => group.Id == chestGroup.Id);
        Assert.Equal(8, Entry(chestGroup.Options[2].Node["Manipulations"]![0]!.AsObject()));
        Assert.Equal(12, Entry(chestGroup.Options[1].Node["Manipulations"]![0]!.AsObject()));
    }

    private static int Entry(JsonObject? node) => node!["Manipulation"]!["Entry"]!.GetValue<int>();
    private static JsonObject Eqdp(EquipmentRaceActivationTarget target, int entry)
        => new()
        {
            ["Type"] = "Eqdp", ["Manipulation"] = new JsonObject
            {
                ["Gender"] = target.Race.Gender, ["Race"] = target.MetaRace, ["SetId"] = (int)target.SetId,
                ["Slot"] = target.Slot, ["Entry"] = entry,
            },
        };

    private sealed class Fixture : IDisposable
    {
        private readonly string _root = Path.Combine(Path.GetTempPath(), "EqdpActivationTests", Guid.NewGuid().ToString("N"));
        private readonly JsonObject _data;
        public string Meta { get; }
        public JsonObject DefaultData => _data["DefaultData"]!.AsObject();
        public JsonObject Chosen => _data["Groups"]![0]!["Options"]![0]!.AsObject();
        public JsonObject Other => _data["Groups"]![0]!["Options"]![1]!.AsObject();
        public Fixture()
        {
            Directory.CreateDirectory(_root);
            Meta = Path.Combine(_root, "meta.json");
            _data = new JsonObject
            {
                ["FileVersion"] = 4,
                ["DefaultData"] = new JsonObject(),
                ["Groups"] = new JsonArray(new JsonObject
                {
                    ["Name"] = "Original", ["Id"] = Guid.NewGuid().ToString("D"), ["Type"] = "Single", ["Priority"] = 5,
                    ["Options"] = new JsonArray(
                        new JsonObject { ["Name"] = "Chosen", ["Id"] = Guid.NewGuid().ToString("D") },
                        new JsonObject { ["Name"] = "Other", ["Id"] = Guid.NewGuid().ToString("D") }),
                }),
            };
            SaveAndLoad();
        }
        public JsonObject AddOptional(string name, int priority, JsonObject manipulation)
        {
            var group = new JsonObject
            {
                ["Name"] = name, ["Type"] = "Single", ["Id"] = Guid.NewGuid().ToString("D"), ["Priority"] = priority,
                ["Options"] = new JsonArray(
                    new JsonObject { ["Name"] = "Off", ["Id"] = Guid.NewGuid().ToString("D") },
                    new JsonObject { ["Name"] = "On", ["Id"] = Guid.NewGuid().ToString("D"), ["Manipulations"] = new JsonArray(manipulation) }),
            };
            _data["Groups"]!.AsArray().Add(group);
            return group;
        }
        public PenumbraV4Document SaveAndLoad() { File.WriteAllText(Meta, _data.ToJsonString()); return Load(); }
        public PenumbraV4Document Load() => PenumbraV4Document.Load(Meta);
        public void Dispose() { try { Directory.Delete(_root, true); } catch { } }
    }
}
