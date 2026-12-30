using System.Text.Json;
using RavaFit.Core.Conversion;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class NativeBodyTransplantPolicyTests
{
    [Theory]
    [InlineData(false, "{\"transplant_target_body\":true}", false)]
    [InlineData(true, "{\"transplant_target_body\":false}", false)]
    [InlineData(true, "{\"transplant_target_body\":true,\"transplant\":{\"enabled\":false}}", false)]
    [InlineData(true, "{\"transplant\":{\"enabled\":true,\"inserted\":[]}}", false)]
    [InlineData(true, "{\"transplant_target_body\":true,\"transplant\":{\"enabled\":true,\"inserted\":[\"mesh\"]}}", true)]
    [InlineData(true, "{}", true)]
    public void SolverBodyAuthorityControlsGraftAndMetadata(bool requested, string reply, bool expected)
    {
        using var json = JsonDocument.Parse(reply);
        Assert.Equal(expected, NativeBodyTransplantPolicy.ShouldTransplant(requested, json.RootElement));
    }
}
