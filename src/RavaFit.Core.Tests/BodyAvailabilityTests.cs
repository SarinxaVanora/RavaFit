using RavaFit.Core;
using RavaFit.Core.Models;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class BodyAvailabilityTests
{
    private static BodyVariantInfo Variant(string collection = "Bibo", string id = "yab", string name = "Yet Another Body",
        string slot = BodySlots.Chest, string variant = "medium", string variantName = "Medium", string path = "Bodies.rbody")
        => new(collection, id, name, slot, variant, variantName, path, null, ["0201"]);

    [Fact]
    public void ToggleAppliesToAllSlotsAndVariantsWithoutRemovingCatalogueEntries()
    {
        var catalogue = new[]
        {
            Variant(), Variant(slot: BodySlots.Legs, variant: "watermelon"),
            Variant(slot: BodySlots.Hands, variant: "default"), Variant(slot: BodySlots.Feet, variant: "default"),
            Variant(id: "neolithe", name: "Neolithe")
        };
        var availability = new BodyAvailability();
        string Key(BodyVariantInfo body) => BodyAvailability.Identity(body, false);
        Assert.All(catalogue, body => Assert.True(availability.IsEnabled(Key(body))));
        Assert.True(availability.SetEnabled(Key(catalogue[0]), false));
        Assert.False(availability.SetEnabled(Key(catalogue[1]), false));
        Assert.Equal("neolithe", Assert.Single(catalogue, body => availability.IsEnabled(Key(body))).BodyId);
        Assert.Equal(5, catalogue.Length);
        Assert.True(availability.SetEnabled(Key(catalogue[3]), true));
        Assert.All(catalogue, body => Assert.True(availability.IsEnabled(Key(body))));
        Assert.Empty(availability.DisabledKeys);
    }

    [Fact]
    public void PreferencePersistsAcrossRenamedVariantsAndAssetUpdates()
    {
        var original = Variant();
        var key = BodyAvailability.Identity(original, false);
        var availability = new BodyAvailability();
        availability.SetEnabled(key, false);
        var restored = new BodyAvailability(availability.DisabledKeys);
        var updated = Variant(collection: "BIBO", id: "YAB", name: "YAB new display name", path: "NewBodies.rbody",
            slot: BodySlots.Feet, variant: "other", variantName: "New variant");
        Assert.False(restored.IsEnabled(BodyAvailability.Identity(updated, false)));
        Assert.True(restored.IsEnabled(BodyAvailability.Identity(updated, true)));
        Assert.True(restored.IsEnabled(BodyAvailability.Identity(updated with { Collection = "Gen3" }, false)));
        Assert.True(restored.IsEnabled(BodyAvailability.Identity(updated with { BodyId = "other" }, false)));
        Assert.Equal(availability.Stamp, restored.Stamp);
        Assert.True(restored.SetEnabled(key, true));
        Assert.NotEqual(availability.Stamp, restored.Stamp);
    }

    [Fact]
    public void DisplayLabelsStripOnlyRedundantFamilySuffixes()
    {
        var body = Variant(collection: "Gen3", name: "Body (Gen 3)", variantName: "Medium (Gen3)");
        Assert.Equal("Body", body.DisplayBodyName);
        Assert.Equal("Medium", body.DisplayVariantName);
        Assert.Equal("Body (Gen 3)", body.BodyName);
        Assert.Equal("Medium (Gen3)", body.VariantName);
        var tbse = Variant(collection: "Male", name: "The Body SE (TBSE)", variantName: "SFW - Briefs (bulge only)");
        Assert.Equal(tbse.BodyName, tbse.DisplayBodyName);
        Assert.Equal(tbse.VariantName, tbse.DisplayVariantName);
        var size = tbse with { VariantName = "Medium (TBSE-H)" };
        Assert.Equal(size.VariantName, size.DisplayVariantName);
        var custom = body with { Collection = "Custom", BodyName = "Imported (Custom)" };
        Assert.Equal(custom.BodyName, custom.DisplayBodyName);
    }
}
