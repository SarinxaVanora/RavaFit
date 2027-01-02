using RavaFit.Core.Conversion;
using RavaFit.Core.Models;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AccessorySourceSelectionTests
{
    private static BodyVariantInfo Body(string family)
        => new("Bibo", family, family, "Chest", family + ".chest.medium", "Medium", "Bodies.rbody", null, ["0201"]);

    [Theory]
    [InlineData(false, false, true, true)]
    [InlineData(true, false, true, false)]
    [InlineData(false, true, true, false)]
    [InlineData(false, false, false, false)]
    [InlineData(false, null, true, false)]
    public void OutfitContextAppliesOnlyToCompatibleBodylessAutomaticSelections(
        bool manual, bool? embedded, bool compatible, bool inherit)
    {
        var inferred = Body("inferred");
        var outfit = Body("outfit");
        Assert.Same(inherit ? outfit : inferred,
            AccessorySourceSelection.Resolve(inferred, manual, embedded, outfit, _ => compatible));
    }

    [Fact]
    public void NoOutfitContextRetainsIndependentAccessoryMatch()
    {
        var inferred = Body("inferred");
        Assert.Same(inferred, AccessorySourceSelection.Resolve(inferred, false, false, null, _ => true));
    }
}
