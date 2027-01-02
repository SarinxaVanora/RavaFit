using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationPreviewTransportTests
{
    [Fact]
    public void StartsAdvancesPausesAndRestarts()
    {
        float start=AnimationPreviewTransport.Start(0,0,10,false);
        Assert.Equal(0,start);
        var next=AnimationPreviewTransport.Advance(start,.1,1,0,10,false);
        Assert.True(next.Playing);
        Assert.Equal(.1f,next.Time,5);
        Assert.Equal(next.Time,AnimationPreviewTransport.Start(next.Time,0,10,false));
        Assert.Equal(0,AnimationPreviewTransport.Start(next.Time,0,10,true));
        Assert.Equal(0,AnimationPreviewTransport.Start(10,0,10,false));
    }

    [Fact]
    public void RangeRepeatAndEndBehaveCorrectly()
    {
        Assert.Equal(2,AnimationPreviewTransport.Start(0,2,3,false));
        var end=AnimationPreviewTransport.Advance(2.9f,.1,2,2,3,false);
        Assert.False(end.Playing);
        Assert.Equal(3,end.Time);
        var repeat=AnimationPreviewTransport.Advance(2.9f,.1,2,2,3,true);
        Assert.True(repeat.Playing);
        Assert.Equal(2.1f,repeat.Time,5);
    }
}
