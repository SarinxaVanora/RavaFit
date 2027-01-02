using System.Text.Json.Nodes;
using RavaFit.Core.Conversion;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class QuickOutfitTests
{
    private const string Top = "chara/equipment/e6183/model/c0201e6183_top.mdl";
    private static BodyVariantInfo Body(string id, string slot, string size)
        => new("Bibo", id, id, slot, $"{id}.{slot.ToLowerInvariant()}.{size}", size, "Bodies.rbody", null, ["0201"]);
    [Theory]
    [InlineData("Chest", "buff-medium", "medium-buff")]
    [InlineData("Legs", "small-watermelon-crushers-a", "small-watermelon-crushers-a")]
    [InlineData("Legs", "yiggle-skull-crushers-c", "yiggle-skull-crushers-c")]
    [InlineData("Hands", "yiggle-long-nails", "yiggle-long-nails")]
    [InlineData("Feet", "yiggle-rue-feet", "yiggle-feet")]
    public void MatchingPreservesAuthoredVariantsInBothDirections(string slot, string rue, string yab)
    {
        var r = Body("rue", slot, rue); var y = Body("yab", slot, yab);
        Assert.Equal(y, QuickOutfitPlan.Counterpart(r, "yab", "1801", [y, Body("yab", slot, "default")]));
        Assert.Equal(r, QuickOutfitPlan.Counterpart(y, "rue", "0201", [r]));
        Assert.Null(QuickOutfitPlan.Counterpart(r, "yab", "1201", [y]));
    }
    [Fact]
    public void NoSilentSizeFallbackOrAmbiguousSelection()
    {
        var r = Body("rue", "Chest", "buff-medium");
        Assert.Null(QuickOutfitPlan.Counterpart(r, "yab", "0201", [Body("yab", "Chest", "medium")]));
        var y = Body("yab", "Chest", "medium-buff");
        Assert.Null(QuickOutfitPlan.Counterpart(r, "yab", "0201", [y, y with { RBodyPath = "Other.rbody" }]));
    }
    [Theory]
    [InlineData(Top, "Chest")]
    [InlineData("chara/accessory/a0123/model/c0201a0123_wrs.mdl", "Wrists")]
    [InlineData("chara/human/c0201/obj/hair/h0001/model/c0201h0001_hir.mdl", null)]
    [InlineData("chara/weapon/w0001/obj/body/b0001/model/w0001b0001.mdl", null)]
    public void OnlyEquippedEquipmentAndAccessoryModels(string path, string? slot)
        => Assert.Equal(slot, QuickOutfitPlan.WornSlot(path));

    [Fact]
    public async Task WeightCorrectionIsOptInAndPreservesTheActiveSourceAndOtherOptions()
    {
        using var f = new Fixture();
        var doc = PenumbraV4Document.Load(f.Meta);
        var origin = doc.GetGroup("Sizes");
        var source = doc.GetOption(origin, "Medium");
        var mod = new PenumbraModInfo("Dress", "Dress", f.Root);
        var settings = new Dictionary<string, IReadOnlyCollection<string>> { ["Sizes"] = ["Medium"] };
        var actual = Path.Combine(f.Root, "m.mdl");
        var model = QuickOutfitPlan.Resolve(mod, doc, settings, Top, actual);
        Assert.NotNull(model);
        Assert.Null(QuickOutfitPlan.Resolve(mod, doc, settings, Top, Path.Combine(f.Root, "l.mdl")));
        var original = origin.Node.ToJsonString();
        var created = await new PenumbraV4Writer().AppendWeightCorrectionAsync(f.Meta,
            [new WeightCorrectionRedirect(model!.GroupKey, model.OptionKey, Top, "m.mdl", "corrected.mdl")]);
        var after = PenumbraV4Document.Load(f.Meta);
        Assert.Equal(original, after.GetGroup("Sizes").Node.ToJsonString());
        var overlay = after.GetGroup(created.GroupName);
        Assert.Equal(0, overlay.Node["DefaultSettings"]!.GetValue<int>());
        var on = after.GetOption(overlay, created.OptionName);
        Assert.Equal(source.Id!.Value.ToString("D"), on.Node["Condition"]!["Setting"]!.GetValue<string>());
        Assert.Equal("corrected.mdl", on.Node["Files"]![Top]!.GetValue<string>());
        Assert.Single(on.Node["Files"]!.AsObject());
        Assert.False(on.Node["Description"]!.GetValue<string>().Contains(source.Id.Value.ToString("D")));
    }

    [Fact]
    public async Task DefaultOnlyModCanGetAReversibleConvertedOptionWithoutChangingDefaultData()
    {
        using var f = new Fixture(defaultOnly: true);
        var doc = PenumbraV4Document.Load(f.Meta);
        var original = doc.Root["DefaultData"]!.ToJsonString();
        var model = QuickOutfitPlan.Resolve(new PenumbraModInfo("Dress", "Dress", f.Root), doc,
            new Dictionary<string, IReadOnlyCollection<string>>(), Top, Path.Combine(f.Root, "m.mdl"));
        Assert.NotNull(model);
        Assert.Equal(PenumbraV4Document.DefaultSourceOptionKey, model!.OptionKey);
        var writer = new PenumbraV4Writer();
        await writer.AppendClonedOptionAsync(new V4AppendRequest(f.Meta, model.GroupKey, model.OptionKey,
            "YAB Medium", new Dictionary<string,string> { [Top] = "converted.mdl" }));
        var after = PenumbraV4Document.Load(f.Meta);
        Assert.Equal(original, after.Root["DefaultData"]!.ToJsonString());
        var group = after.GetGroup(PenumbraV4Document.DefaultSourceGroupKey);
        Assert.Equal(new[] { "Original", "YAB Medium" }, group.Options.Select(o => o.Name));
        Assert.Equal(0, group.Node["DefaultSettings"]!.GetValue<int>());
        Assert.Equal("converted.mdl", group.Options[1].Node["Files"]![Top]!.GetValue<string>());
    }

    private sealed class Fixture : IDisposable
    {
        public string Root { get; } = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        public string Meta => Path.Combine(Root, "meta.json");
        public Fixture(bool defaultOnly = false)
        {
            Directory.CreateDirectory(Root);
            var root = new JsonObject { ["FileVersion"] = 4, ["Name"] = "Dress", ["Groups"] = new JsonArray() };
            if (defaultOnly) root["DefaultData"] = new JsonObject { ["Files"] = new JsonObject { [Top] = "m.mdl", ["texture.tex"] = "texture.tex" } };
            else root["Groups"]!.AsArray().Add(new JsonObject
            {
                ["Id"] = Guid.NewGuid().ToString("D"), ["Type"] = "Single", ["Name"] = "Sizes",
                ["Options"] = new JsonArray(
                    new JsonObject { ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Medium", ["Files"] = new JsonObject { [Top] = "m.mdl" } },
                    new JsonObject { ["Id"] = Guid.NewGuid().ToString("D"), ["Name"] = "Large", ["Files"] = new JsonObject { [Top] = "l.mdl" } }),
            });
            File.WriteAllText(Meta, root.ToJsonString());
            File.WriteAllBytes(Path.Combine(Root, "m.mdl"), [1, 2, 3]);
            File.WriteAllBytes(Path.Combine(Root, "l.mdl"), [4, 5, 6]);
        }
        public void Dispose() => Directory.Delete(Root, true);
    }
}
