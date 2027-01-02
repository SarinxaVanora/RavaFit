using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using System.Text.Json.Nodes;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationEditorSourceTests
{
    private const string Path1801="chara/human/c1801/animation/a0001/bt_common/emote/dance16_loop.pap";

    [Fact]
    public void LocalEditorUsesActualAuthoredHeaderWithoutStandaloneGameFile()
    {
        var bytes=new byte[107]; Encoding.ASCII.GetBytes("pap ").CopyTo(bytes,0);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8),1);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(10),801);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(14),26);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(18),66);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(22),106);
        Encoding.ASCII.GetBytes("cbem_dance16_2lp").CopyTo(bytes,26);
        var identity=AnimationEditorSource.Read(Path1801,bytes);
        Assert.Equal("1801",identity.MappedRaceCode);
        Assert.Equal("0801",identity.AuthoredHeader.RaceCode);
        Assert.Equal("cbem_dance16_2lp",identity.AuthoredHeader.Names.Single());
        Assert.Equal(Path1801,identity.GamePath);
        Assert.Throws<InvalidDataException>(()=>AnimationEditorSource.Read(Path1801.Replace("1801","9999"),bytes));
    }

    [Fact]
    public void ModMetadataFilterAcceptsPapMappingsNotNamesOrEquipmentOrSounds()
    {
        var outfit=JsonNode.Parse("""
          {"Name":"Dance attire","FileVersion":4,"DefaultData":{"Files":{"chara/equipment/e1234/model/c0201e1234_top.mdl":"dance.pap","sound/dance.scd":"x.scd"}}}
          """)!;
        var animation=JsonNode.Parse("""
          {"Name":"Misc","FileVersion":4,"Groups":[{"Options":[{"Files":{"chara/human/c1801/animation/a0001/bt_common/emote/dance16_loop.pap":"local.bin"}},{"FileSwaps":{"CHARA/HUMAN/C0201/ANIMATION/A0001/BT_COMMON/EMOTE/DANCE16_LOOP.PAP":"chara/human/c0801/animation/a0001/bt_common/emote/dance16_loop.pap","chara/human/c9999/animation/a0001/bt_common/emote/dance17_loop.pap":"invalid","chara/human/c1801/animation/a0001/../dance17_loop.pap":"invalid"}}]}]}
          """)!;
        Assert.Empty(AnimationEditorSource.MappedPlayerAnimations(outfit));
        Assert.Equal(new[]{Path1801.Replace("1801","0201"),Path1801},AnimationEditorSource.MappedPlayerAnimations(animation));
        Assert.Equal(new[]{Path1801},AnimationEditorSource.MappedPlayerAnimations(animation,localFilesOnly:true));
    }

    [Fact]
    public void ActualSuppliedModRouteRegression()
    {
        // The real private mod archive stays outside the source repository.
        // Set the environment variable during a replay to exercise its exact
        // metadata and PAP payloads through the same editor entry helpers.
        var archivePath=Environment.GetEnvironmentVariable("RAVAFIT_EDITOR_TEST_MOD");
        if(string.IsNullOrWhiteSpace(archivePath)) return;
        using var archive=ZipFile.OpenRead(archivePath);
        using var meta=archive.GetEntry("meta.json")!.Open();
        var root=JsonNode.Parse(meta)!.AsObject();
        var paths=AnimationEditorSource.MappedPlayerAnimations(root);
        Assert.Equal(7,paths.Count);
        Assert.Contains(Path1801,paths);
        foreach(var gamePath in paths)
        {
            var variant=Assert.Single(AnimationEditPlan.EditableVariants(root,gamePath));
            using var file=archive.GetEntry(variant.Source.SourceReference.Replace('\\','/'))!.Open();
            using var buffer=new MemoryStream();
            file.CopyTo(buffer); var bytes=buffer.ToArray();
            var identity=AnimationEditorSource.Read(gamePath,bytes);
            Assert.Equal("0801",identity.AuthoredHeader.RaceCode);
            Assert.Equal("cbem_dance16_2lp",identity.AuthoredHeader.Names.Single());
            Assert.Equal(gamePath,identity.GamePath);
            Assert.Equal(1,identity.AuthoredHeader.AnimationCount);
            Assert.Equal(0,identity.AuthoredHeader.HavokIndices.Single());
            var footer=BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(22));
            Assert.True(PapEditableTiming.CanResize(bytes.AsSpan(footer),identity.AuthoredHeader.Names.Single()));
            // Original clip path remains evidence rather than being replaced
            // with the game's PLT physical path.
            var oldReference=variant.Source.SourceReference;
            AnimationEditPlan.SetGenerated(variant,"ravafit/edited.pap");
            Assert.Equal("ravafit/edited.pap",Assert.Single(AnimationEditPlan.EditableVariants(root,gamePath)).Source.SourceReference);
            AnimationEditPlan.SetGenerated(variant,oldReference);
        }
    }
}
