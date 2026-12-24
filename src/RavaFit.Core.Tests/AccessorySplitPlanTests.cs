using RavaFit.Core.Customise;
using RavaFit.Core.Models;
using Xunit;

namespace RavaFit.Core.Tests;

public class AccessorySplitPlanTests
{
    [Fact]
    public void BuildsExactRaceTargetAndRejectsFallbackOrSameSlot()
    {
        const string source = "chara/equipment/e0123/model/c1801e0123_top.mdl";
        Assert.Equal("chara/accessory/a0123/model/c1801a0123_wrs.mdl", AccessorySplitPlan.TargetPath(source, 123, AccessoryModelSlots.Wrists));
        Assert.False(AccessorySplitPlan.IsDistinctTarget(source, "chara/accessory/a0123/model/c0201a0123_wrs.mdl"));
        const string sourceAccessory = "chara/accessory/a0123/model/c1801a0123_wrs.mdl";
        Assert.Null(AccessorySplitPlan.TargetPath(sourceAccessory, 123, AccessoryModelSlots.Wrists));
        Assert.Null(AccessorySplitPlan.TargetPath(sourceAccessory, 456, AccessoryModelSlots.Wrists));
        Assert.NotNull(AccessorySplitPlan.TargetPath(sourceAccessory, 456, AccessoryModelSlots.LeftRing));
    }

    [Fact]
    public void OffersOnlyPartitionsThatLeaveOriginalGeometryAndHaveUsableMaterial()
    {
        AccessorySplitPart[] parts = [new(1, true, "mt_a.mtrl"), new(2, true, "mt_b.mtrl"), new(3, true, "")];
        Assert.True(AccessorySplitPlan.CanPartition(parts));
        Assert.True(AccessorySplitPlan.CanSplit(parts, [1, 2]));
        Assert.False(AccessorySplitPlan.CanSplit(parts, [3]));
        Assert.False(AccessorySplitPlan.CanSplit(parts, [1, 2, 3]));
        Assert.False(AccessorySplitPlan.CanSplit(parts, [7]));
        Assert.False(AccessorySplitPlan.CanSplit(parts, []));
        Assert.False(AccessorySplitPlan.CanPartition([parts[0]]));
        Assert.False(AccessorySplitPlan.CanPartition([parts[0], new(4, false, "mt_a.mtrl")]));
        Assert.False(AccessorySplitPlan.CanPartition([parts[0], parts[0]]));
    }
}
