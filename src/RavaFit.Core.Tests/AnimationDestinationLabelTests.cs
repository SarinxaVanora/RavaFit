using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationDestinationLabelTests
{
    [Fact]
    public void ConvertedDescriptionLeadsWithActualDestinationNotOriginalCommand()
    {
        const string target = "chara/human/c1801/animation/a0001/bt_common/emote/dance03_loop.pap";
        var label = AnimationDestinationLabel.ExplicitName("  Chosen   dance / loop ", [target]);
        Assert.Equal("Chosen dance / loop",label);
        Assert.Equal(" - Replaces Chosen dance / loop",AnimationDestinationLabel.Suffix(label));
        var original = "Originally replaces /beesknees";
        var description = AnimationDestinationLabel.WithOriginalDescription(original,"Credits preserved.",AnimationDestinationLabel.Describe(label,[target]));
        Assert.StartsWith("Actual replacement: Chosen dance / loop.", description);
        Assert.Contains(target,description);
        Assert.Contains("Original mod description (its previous replacement may differ):\n"+original,description);
    }

    [Fact]
    public void UnnamedExplicitChoiceUsesExactFileIdentityAndDoesNotInventCommand()
    {
        Assert.Equal("dance03_loop",AnimationDestinationLabel.ExplicitName(null,["chara/human/c0101/animation/a0001/bt_common/emote/dance03_loop.pap"]));
        Assert.Null(AnimationDestinationLabel.ExplicitName(null,null));
        Assert.Equal(string.Empty,AnimationDestinationLabel.Suffix(null));
    }
}
