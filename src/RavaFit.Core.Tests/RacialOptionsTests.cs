using System.Text.Json.Nodes;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class RacialOptionsTests
{
    private const string OriginModel = "chara/equipment/e0001/model/c0201e0001_top.mdl";
    private const string OriginTexture = "chara/equipment/e0001/texture/shared.tex";
    private const string VieraChest = "chara/equipment/e0001/model/c1801e0001_top.mdl";
    private const string VieraLegs = "chara/equipment/e0001/model/c1801e0001_dwn.mdl";
    private const string RoeChest = "chara/equipment/e0001/model/c0901e0001_top.mdl";
    private const string VieraWrist = "chara/accessory/a0123/model/c1801a0123_wrs.mdl";

    [Fact]
    public async Task RacialPortsAreIndependentAndOffByDefaultWithOriginalMetadataUntouched()
    {
        using var fixture = new Fixture();
        var before = PenumbraV4Document.Load(fixture.Meta);
        var original = before.GetGroup("Original").Node.ToJsonString();
        var defaults = before.Root["DefaultData"]!.ToJsonString();
        var source = before.GetOption(before.GetGroup("Original"), "Source");
        var writer = new PenumbraV4Writer();

        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Viera Body", (VieraChest, "viera/top.mdl"))], "1801", []);
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Roe Body", (RoeChest, "roe/top.mdl"))], "0901", []);
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Viera Legs", (VieraLegs, "viera/legs.mdl"))], "1801", []);
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Viera Bracelet", (VieraWrist, "viera/wrs.mdl"))], "1801", []);

        var after = PenumbraV4Document.Load(fixture.Meta);
        Assert.Equal(original, after.GetGroup("Original").Node.ToJsonString());
        Assert.Equal(defaults, after.Root["DefaultData"]!.ToJsonString());
        Assert.True(after.Root["FutureUnknownField"]!["KeepMe"]!.GetValue<bool>());
        var groups = after.Groups.Where(group => group.Name != "Original").ToArray();
        Assert.Equal(4, groups.Length);
        var expected = new[] { VieraChest, RoeChest, VieraLegs, VieraWrist };
        foreach (var group in groups)
        {
            Assert.Equal("Single", group.Type);
            Assert.Equal(0, group.Node["DefaultSettings"]!.GetValue<int>());
            Assert.Equal("Original / Off", group.Options[0].Name);
            Assert.Empty(group.Options[0].Node["Files"]!.AsObject());
            var generated = Assert.Single(group.Options.Skip(1));
            Assert.Equal(source.Id!.Value.ToString("D"), generated.Node["Condition"]!["Setting"]!.GetValue<string>());
            var files = generated.Node["Files"]!.AsObject();
            var file = Assert.Single(files);
            Assert.Contains(file.Key, expected);
            Assert.False(files.ContainsKey(OriginModel));
            Assert.False(files.ContainsKey(OriginTexture)); // inherited from selected original, not cloned
        }

        // Simulate the enabled collection: all four independent target selectors coexist with source settings.
        var selected = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            [OriginModel] = "source/top.mdl",
            [OriginTexture] = "shared.tex",
        };
        foreach (var group in groups)
            foreach (var pair in group.Options[1].Node["Files"]!.AsObject())
                Assert.True(selected.TryAdd(pair.Key, pair.Value!.GetValue<string>()));
        Assert.Equal(6, selected.Count);
        Assert.NotNull(after.Root["PageNames"]!.AsObject().SingleOrDefault(pair => pair.Value?.GetValue<string>() == "Race / Gender Ports").Value);
    }

    [Fact]
    public async Task ModelOnlyPortsCanBeSelectedWithAnotherSourceBodyAndHaveFriendlyDescriptions()
    {
        using var fixture = new Fixture();
        var root = JsonNode.Parse(File.ReadAllText(fixture.Meta))!.AsObject();
        var origin = root["Groups"]![0]!.AsObject();
        var source = origin["Options"]![0]!.AsObject();
        source.Remove("Manipulations");
        source.Remove("FileSwaps");
        source["Files"] = new JsonObject { [OriginModel] = "source/top.mdl" };
        var originalId = source["Id"]!.GetValue<string>();
        // The user's ordinary body selection is already a different option.
        origin["DefaultSettings"] = 1;
        File.WriteAllText(fixture.Meta, root.ToJsonString());
        var writer = new PenumbraV4Writer();
        await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Example Body - Female Viera", (VieraChest, "viera/top.mdl"))], "1801", []);
        await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Example Body - Male Roegadyn", (RoeChest, "roe/top.mdl"))], "0901", []);
        var after = PenumbraV4Document.Load(fixture.Meta);
        Assert.Equal(1, after.GetGroup("Original").Node["DefaultSettings"]!.GetValue<int>());
        foreach (var group in after.Groups.Where(g => g.Name != "Original"))
        {
            Assert.Null(group.Options[1].Node["Condition"]);
            Assert.DoesNotContain(originalId, group.Options[1].Node["Description"]!.GetValue<string>());
            Assert.DoesNotContain("chara/", group.Node["Description"]!.GetValue<string>());
            Assert.DoesNotContain("(e0001)", group.Name);
            Assert.DoesNotContain("Female Viera", group.Options[1].Name);
        }
        // A Penumbra save may drop private extension fields. Stable IDs and the
        // selector's actual MDL redirect still identify the existing port.
        var saved = after.Root.DeepClone().AsObject();
        foreach (var group in saved["Groups"]!.AsArray().OfType<JsonObject>())
        {
            group.Remove("RavaFitMarker");
            foreach (var option in group["Options"]!.AsArray().OfType<JsonObject>()) option.Remove("RavaFitMarker");
        }
        File.WriteAllText(fixture.Meta, saved.ToJsonString());
        Assert.True(PenumbraV4Writer.HasRacialOption(PenumbraV4Document.Load(fixture.Meta),
            "Original", "Source", VieraChest, "Example Body - Female Viera"));
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Second Body", (VieraChest, "viera/second.mdl"))], "1801", []);
        after = PenumbraV4Document.Load(fixture.Meta);
        Assert.Equal(3, FindTarget(after, VieraChest).Options.Count);
        Assert.Equal(3, after.Groups.Count);
    }

    [Fact]
    public async Task RavaFitAttributeControlsStayAvailableOnIndependentPort()
    {
        using var fixture = new Fixture();
        var root = JsonNode.Parse(File.ReadAllText(fixture.Meta))!.AsObject();
        var source = root["Groups"]![0]!["Options"]![0]!.AsObject();
        source.Remove("FileSwaps");
        source["Files"] = new JsonObject { [OriginModel] = "source/top.mdl" };
        source["Manipulations"] = new JsonArray(new JsonObject
        {
            ["Type"] = "Atr", ["Manipulation"] = new JsonObject { ["Attribute"] = "atrx_ravafit_test", ["Entry"] = false },
        });
        var parent = source["Id"]!.GetValue<string>();
        root["Groups"]!.AsArray().Add(new JsonObject
        {
            ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Visibility", ["Type"] = "Multi",
            ["Description"] = $"RavaFit attribute visibility: {parent}",
            ["Condition"] = new JsonObject { ["Type"] = "Setting", ["Setting"] = parent },
            ["DefaultSettings"] = 1, ["Options"] = new JsonArray(new JsonObject
            {
                ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Show detail", ["Manipulations"] = new JsonArray(new JsonObject
                {
                    ["Type"] = "Atr", ["Manipulation"] = new JsonObject { ["Attribute"] = "atrx_ravafit_test", ["Entry"] = true },
                }),
            }),
        });
        File.WriteAllText(fixture.Meta, root.ToJsonString());
        await new PenumbraV4Writer().AppendRaceSwapOptionsAsync(
            [fixture.Request("Viera Body", (VieraChest, "viera/top.mdl"))], "1801", []);
        var after = PenumbraV4Document.Load(fixture.Meta);
        var option = FindTarget(after, VieraChest).Options[1];
        Assert.Null(option.Node["Condition"]);
        Assert.Equal(1801, option.Node["Manipulations"]![0]!["Manipulation"]!["GenderRaceCondition"]!.GetValue<int>());
        var control = Assert.Single(after.Groups, g => g.Name == "Visibility · Viera Body");
        Assert.Equal(option.Id!.Value.ToString("D"), control.Node["Condition"]!["Setting"]!.GetValue<string>());
        Assert.Equal(1801, control.Options[0].Node["Manipulations"]![0]!["Manipulation"]!["GenderRaceCondition"]!.GetValue<int>());
        Assert.DoesNotContain(option.Id.Value.ToString("D"), control.Node["Description"]!.GetValue<string>());
    }

    [Fact]
    public async Task SamePathVariantsAreExclusiveButDifferentSlotsInSameBatchRemainIndependent()
    {
        using var fixture = new Fixture();
        var writer = new PenumbraV4Writer();
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Body M", (VieraChest, "m/chest.mdl"), (VieraLegs, "m/legs.mdl"))], "1801", []);
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Body L", (VieraChest, "l/chest.mdl"))], "1801", []);
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Another Legs", (VieraLegs, "legs/alt.mdl"))], "1801", []);

        var after = PenumbraV4Document.Load(fixture.Meta);
        var chest = FindTarget(after, VieraChest);
        var legs = FindTarget(after, VieraLegs);
        Assert.NotEqual(chest.Id, legs.Id);
        Assert.Equal(new[] { "Original / Off", "Body M", "Body L" }, chest.Options.Select(option => option.Name));
        Assert.Equal(new[] { "Original / Off", "Body M", "Another Legs" }, legs.Options.Select(option => option.Name));
        Assert.True(PenumbraV4Writer.HasRacialOption(after, "Original", "Source", VieraChest, "Body M"));
        Assert.False(PenumbraV4Writer.HasRacialOption(after, "Original", "Source", RoeChest, "Body M"));
        var bytes = File.ReadAllBytes(fixture.Meta);
        await Assert.ThrowsAsync<InvalidOperationException>(() => writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Body M", (VieraChest, "duplicate.mdl"))], "1801", []));
        Assert.Equal(bytes, File.ReadAllBytes(fixture.Meta));
    }

    [Fact]
    public async Task SourceAlternativesShareSameExactPathSelectorWithoutNameCollision()
    {
        using var fixture = new Fixture();
        var writer = new PenumbraV4Writer();
        await writer.AppendRaceSwapOptionsAsync([fixture.Request("Body M", (VieraChest, "source/target.mdl"))], "1801", []);
        var request = fixture.Request("Body M", (VieraChest, "other/target.mdl")) with { SourceOptionKey = "Other" };
        await writer.AppendRaceSwapOptionsAsync([request], "1801", []);
        var after = PenumbraV4Document.Load(fixture.Meta);
        var group = FindTarget(after, VieraChest);
        Assert.Equal(3, group.Options.Count);
        Assert.NotEqual(group.Options[1].Name, group.Options[2].Name);
        Assert.NotNull(group.Options[1].Node["Condition"]);
        Assert.Null(group.Options[2].Node["Condition"]);
        Assert.True(PenumbraV4Writer.HasRacialOption(after, "Original", "Other", VieraChest, "Body M"));
    }

    [Fact]
    public async Task RaceTargetBodySupportIsScopedAndGlobalImcIsOptInSharedOnce()
    {
        using var fixture = new Fixture();
        var writer = new PenumbraV4Writer();
        var support = new JsonObject
        {
            ["Name"] = "Required support", ["Type"] = "Single",
            ["Options"] = new JsonArray(new JsonObject
            {
                ["Name"] = "Required", ["Files"] = new JsonObject
                {
                    ["chara/body/target.mtrl"] = "body/support.mtrl",
                    [OriginTexture] = "wrong.tex",
                },
            }),
        };
        var selection = new JsonObject
        {
            ["Name"] = "Colour", ["Type"] = "Single", ["DefaultSettings"] = 1,
            ["Options"] = new JsonArray(
                new JsonObject { ["Name"] = "Gold", ["Files"] = new JsonObject { ["chara/body/colour.tex"] = "gold.tex" } },
                new JsonObject { ["Name"] = "Silver", ["Files"] = new JsonObject { ["chara/body/colour.tex"] = "silver.tex" } }),
        };
        var imc = CreateImc();
        var first = await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Body M", (VieraChest, "viera/chest.mdl"))], "1801",
            [fixture.Body("Body M", VieraChest, "support", support),
             fixture.Body("Body M", VieraChest, "selection", selection),
             fixture.Body("Body M", VieraChest, "imc", imc)]);
        Assert.Contains("conflicting target-body support", Assert.Single(first).Warning);
        Assert.Contains("disabled by default", first[0].Warning);

        var firstDoc = PenumbraV4Document.Load(fixture.Meta);
        var parent = firstDoc.GetOption(FindTarget(firstDoc, VieraChest), first[0].NewOptionId.ToString("D"));
        var files = parent.Node["Files"]!.AsObject();
        Assert.Equal("body/support.mtrl", files["chara/body/target.mtrl"]!.GetValue<string>());
        Assert.False(files.ContainsKey(OriginTexture));
        var colourGroup = Assert.Single(firstDoc.Groups, group => group.Name.Contains("Piercing Colour", StringComparison.Ordinal));
        Assert.Equal(1, colourGroup.Node["DefaultSettings"]!.GetValue<int>());
        Assert.Contains(parent.Id!.Value.ToString("D"), colourGroup.Node["Condition"]!.ToJsonString());

        var second = await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Body M", (RoeChest, "roe/chest.mdl"))], "0901",
            [fixture.Body("Body M", RoeChest, "imc", imc),
             fixture.Body("Body M", RoeChest, "selection", selection)]);
        Assert.Contains("shared between", Assert.Single(second).Warning);
        var after = PenumbraV4Document.Load(fixture.Meta);
        var shared = Assert.Single(after.Groups, group => group.Type == "Imc");
        var sharedColour = Assert.Single(after.Groups, group => group.Name.Contains("Piercing Colour", StringComparison.Ordinal));
        Assert.Equal("Or", sharedColour.Node["Condition"]!["Type"]!.GetValue<string>());
        Assert.Contains(first[0].NewOptionId.ToString("D"), sharedColour.Node["Condition"]!.ToJsonString());
        Assert.Contains(second[0].NewOptionId.ToString("D"), sharedColour.Node["Condition"]!.ToJsonString());
        Assert.Equal("Or", shared.Node["Condition"]!["Type"]!.GetValue<string>());
        Assert.Contains(first[0].NewOptionId.ToString("D"), shared.Node["Condition"]!.ToJsonString());
        Assert.Contains(second[0].NewOptionId.ToString("D"), shared.Node["Condition"]!.ToJsonString());
        Assert.Equal(1, shared.Node["Identifier"]!["PrimaryId"]!.GetValue<int>());
        var disabled = shared.Options.Select((option, index) => (option, index))
            .Single(pair => pair.option.Node["IsDisableSubMod"]?.GetValue<bool>() == true);
        Assert.NotEqual(0UL, shared.Node["DefaultSettings"]!.GetValue<ulong>() & (1UL << disabled.index));

        var changed = CreateImc();
        changed["Options"]![0]!["AttributeMask"] = 2;
        var third = await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Body L", (RoeChest, "roe/large.mdl"))], "0901",
            [fixture.Body("Body L", RoeChest, "imc", changed)]);
        Assert.Contains("incompatible control was preserved", Assert.Single(third).Warning);
        Assert.Single(PenumbraV4Document.Load(fixture.Meta).Groups, group => group.Type == "Imc");
    }

    [Fact]
    public async Task ExistingDirectImcMetadataIsPreservedWithoutAddingCompetingAuthority()
    {
        using var fixture = new Fixture();
        var root = JsonNode.Parse(File.ReadAllText(fixture.Meta))!.AsObject();
        root["DefaultData"]!["Manipulations"] = new JsonArray(new JsonObject
        {
            ["Type"] = "Imc", ["Manipulation"] = new JsonObject
            {
                ["PrimaryId"] = 1, ["ObjectType"] = "Equipment", ["EquipSlot"] = "Body", ["Variant"] = 1,
                ["Entry"] = new JsonObject { ["MaterialId"] = 2, ["AttributeMask"] = 17 },
            },
        });
        File.WriteAllText(fixture.Meta, root.ToJsonString());
        var writer = new PenumbraV4Writer();
        var result = await writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Body M", (VieraChest, "viera/top.mdl"))], "1801",
            [fixture.Body("Body M", VieraChest, "imc", CreateImc())]);
        Assert.Contains("Existing equipment-wide IMC metadata", Assert.Single(result).Warning);
        var after = PenumbraV4Document.Load(fixture.Meta);
        Assert.DoesNotContain(after.Groups, group => group.Type == "Imc");
        Assert.True(JsonNode.DeepEquals(root["DefaultData"], after.Root["DefaultData"]));
    }

    [Fact]
    public async Task WrongRaceOrDuplicateTransactionDoesNotModifyMeta()
    {
        using var fixture = new Fixture();
        var writer = new PenumbraV4Writer();
        var before = File.ReadAllBytes(fixture.Meta);
        await Assert.ThrowsAsync<InvalidDataException>(() => writer.AppendRaceSwapOptionsAsync(
            [fixture.Request("Wrong", (RoeChest, "bad.mdl"))], "1801", []));
        Assert.Equal(before, File.ReadAllBytes(fixture.Meta));
    }

    private static V4GroupInfo FindTarget(PenumbraV4Document document, string path)
        => Assert.Single(document.Groups, group => group.Node["RavaFitMarker"]?.GetValue<string>() == $"RavaFit racial model: {path}");

    private static JsonObject CreateImc() => new()
    {
        ["Type"] = "Imc", ["Name"] = "Piercings", ["DefaultSettings"] = 0,
        ["Identifier"] = new JsonObject
        {
            ["ObjectType"] = "Equipment", ["PrimaryId"] = 0, ["SecondaryId"] = 0,
            ["EquipSlot"] = "Body", ["BodySlot"] = "Unknown", ["Variant"] = 1,
        },
        ["DefaultEntry"] = new JsonObject { ["MaterialId"] = 1, ["AttributeMask"] = 0 },
        ["AllVariants"] = true, ["OnlyAttributes"] = true,
        ["Options"] = new JsonArray(new JsonObject { ["Name"] = "Piercing", ["AttributeMask"] = 1 }),
    };

    private sealed class Fixture : IDisposable
    {
        private readonly string _root = Path.Combine(Path.GetTempPath(), "RavaFitRacialTests", Guid.NewGuid().ToString("N"));
        public string Meta { get; }
        public Fixture()
        {
            Directory.CreateDirectory(_root);
            Meta = Path.Combine(_root, "meta.json");
            File.WriteAllText(Meta, new JsonObject
            {
                ["FileVersion"] = 4, ["Name"] = "Fixture", ["PageNames"] = new JsonObject { ["0"] = "Creator" },
                ["DefaultData"] = new JsonObject { ["Files"] = new JsonObject { ["default.tex"] = "default.tex" } },
                ["Groups"] = new JsonArray(new JsonObject
                {
                    ["Id"] = Guid.NewGuid().ToString("D"), ["Type"] = "Single", ["Name"] = "Original", ["Page"] = 0,
                    ["Priority"] = 8, ["DefaultSettings"] = 0, ["UnrecognisedMetadata"] = "keep",
                    ["Options"] = new JsonArray(
                        new JsonObject
                        {
                            ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Source",
                            ["Files"] = new JsonObject { [OriginModel] = "source/top.mdl", [OriginTexture] = "shared.tex" },
                            ["FileSwaps"] = new JsonObject { ["x.tex"] = "y.tex" },
                            ["Manipulations"] = new JsonArray(new JsonObject { ["Type"] = "MetadataFixture" }),
                        },
                        new JsonObject { ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Other",
                            ["Files"] = new JsonObject { [OriginModel] = "other/top.mdl" } }),
                }),
                ["FutureUnknownField"] = new JsonObject { ["KeepMe"] = true },
            }.ToJsonString());
        }

        public V4AppendRequest Request(string name, params (string GamePath, string Relative)[] models)
            => new(Meta, "Original", "Source", name, models.ToDictionary(model => model.GamePath, model => model.Relative));
        public V4TargetBodyGroupRequest Body(string name, string path, string key, JsonObject group)
            => new("Original", name, "Example Body", BodySlots.Chest, path, key, group);
        public void Dispose() { try { Directory.Delete(_root, true); } catch { } }
    }
}
