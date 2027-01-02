using System.Text.Json;
using RavaFit.Core.Conversion;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class ConversionWarningSummaryTests
{
    [Fact]
    public void MinorContactsAreNotRepeatedOrTechnical()
    {
        using var json = JsonDocument.Parse("""
        {"model_slot":"Hands","quality_qualified":true,"warnings":[
          "Minor source-relative clearance contacts on mesh 1.0: 203 crossing faces, 29 inward vertices; 0.33% exterior affected area, 2.93 mm p95 / 3.79 mm maximum sampled penetration. Inspect in game.",
          "Minor serialized native clearance contacts in mesh 1.0: 0.33% exterior affected area, 2.93 mm p95 / 3.79 mm maximum sampled penetration. Inspect in game."]}
        """);
        Assert.Equal("Minor potential clipping in the gloves. Check the fit in game.",
            Assert.Single(ConversionWarningSummary.Describe(json.RootElement)));
    }

    [Fact]
    public void ZeroContactIsNotAnActionableWarning()
    {
        using var json = JsonDocument.Parse("""
        {"model_slot":"Legs","quality_qualified":true,"warnings":[
          "Minor source-relative clearance contacts on mesh 1.2: 2 crossing faces, 0 inward vertices; 0.00% exterior affected area, 0.00 mm p95 / 0.00 mm maximum sampled penetration. Inspect in game."]}
        """);
        Assert.Empty(ConversionWarningSummary.Describe(json.RootElement));
    }

    [Fact]
    public void PreviewFailureAndUnknownWarningRemainVisible()
    {
        using var json = JsonDocument.Parse("""
        {"model_slot":"Chest","quality_qualified":false,"warnings":["details with raw technical ids"]}
        """);
        var result = ConversionWarningSummary.Describe(json.RootElement);
        Assert.Contains(result, x => x.Contains("did not pass all fit checks"));
        Assert.Contains(result, x => x.Contains("Dalamud log"));
        Assert.DoesNotContain(result, x => x.Contains("technical ids"));
    }
}
