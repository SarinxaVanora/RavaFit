using System.IO.Compression;
using RavaFit.Core.Models;
using RavaFit.Core.Skeletons;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AutomaticRigTests
{
    private static RigEvidence Rig(string id, params string[] bones) => new(id, bones);

    [Fact]
    public void ExactBoneEvidenceNotFamilyNamesDeterminesCompatibility()
    {
        var needed = new[] { "j_kosi", "iv_shiri_l" };
        Assert.False(AutomaticRigPolicy.Covers(Rig("YAB matching display name", "j_kosi"), needed));
        Assert.True(AutomaticRigPolicy.Covers(Rig("Unrelated name", "j_kosi", "iv_shiri_l"), needed));
        Assert.False(AutomaticRigPolicy.Covers(Rig("case mismatch", "j_kosi", "IV_SHIRI_L"), needed));
        Assert.Equal("exact", AutomaticRigPolicy.Fallback([
            Rig("too broad", "j_kosi", "iv_shiri_l", "other"), Rig("wrong", "j_kosi"), Rig("exact", "j_kosi", "iv_shiri_l")
        ], needed)!.Identity);
        Assert.Null(AutomaticRigPolicy.Fallback([Rig("wrong", "j_kosi")], needed));
    }

    [Fact]
    public void ConflictingSavedOrEquallyPlausibleDistinctRigsFailClosed()
    {
        var needed = new[] { "j_kosi" };
        var a = Rig("a", "j_kosi", "a");
        var b = Rig("b", "j_kosi", "b");
        Assert.Throws<InvalidOperationException>(() => AutomaticRigPolicy.Saved([a,b], needed));
        Assert.Throws<InvalidOperationException>(() => AutomaticRigPolicy.Fallback([a,b], needed));
        Assert.Equal("a", AutomaticRigPolicy.Saved([a,a], needed)!.Identity);
        Assert.Equal("a", AutomaticRigPolicy.Fallback([a,a], needed)!.Identity);
        Assert.Equal("a", AutomaticRigPolicy.Saved([a,Rig("incompatible", "x")], needed)!.Identity);
        Assert.Null(AutomaticRigPolicy.Saved([Rig("incompatible", "x")], needed));
    }

    [Fact]
    public async Task AutomaticSelectionPrefersCompatibleActiveOrVanillaAndDoesNotNeedAUserChoice()
    {
        var rigs = new Dictionary<string, RigEvidence>
        {
            [SkeletonLibrary.Resolved] = Rig("active-custom", "j_kosi", "iv_shiri_l"),
            [SkeletonLibrary.Vanilla] = Rig("vanilla", "j_kosi"),
            ["bundled"] = Rig("bundled", "j_kosi", "iv_shiri_l", "custom_only"),
            ["saved"] = Rig("saved", "j_kosi", "iv_shiri_l"),
            ["stale"] = Rig("stale", "unrelated"),
        };
        var inspected = new List<string>();
        Task<RigEvidence?> Inspect(string id)
        {
            inspected.Add(id);
            return Task.FromResult(rigs.GetValueOrDefault(id));
        }

        Assert.Equal("active-custom", (await AutomaticRigPolicy.SelectAsync(["j_kosi", "iv_shiri_l"], [], ["bundled"], false, Inspect))!.Identity);
        Assert.Equal(new[] { SkeletonLibrary.Resolved }, inspected);
        inspected.Clear();
        Assert.Equal("vanilla", (await AutomaticRigPolicy.SelectAsync(["j_kosi"], [], ["bundled"], true, Inspect))!.Identity);
        Assert.Equal(new[] { SkeletonLibrary.Vanilla }, inspected);
        inspected.Clear();
        rigs[SkeletonLibrary.Resolved] = Rig("incompatible", "other");
        Assert.Equal("vanilla", (await AutomaticRigPolicy.SelectAsync(["j_kosi"], [], ["bundled"], false, Inspect))!.Identity);
        Assert.Equal(new[] { SkeletonLibrary.Resolved, SkeletonLibrary.Vanilla }, inspected);
        Assert.Equal("saved", (await AutomaticRigPolicy.SelectAsync(["j_kosi", "iv_shiri_l"], ["saved"], ["bundled"], false, Inspect))!.Identity);
        Assert.Equal("bundled", (await AutomaticRigPolicy.SelectAsync(["j_kosi", "custom_only"], ["stale"], ["bundled"], false, Inspect))!.Identity);
    }

    [Fact]
    public void CatalogueBoneEvidenceFollowsExactPayloadAndSharedFootAlias()
    {
        var path = Path.Combine(Path.GetTempPath(), $"rava-rig-evidence-{Guid.NewGuid():N}.rbody");
        try
        {
            using (var archive = ZipFile.Open(path, ZipArchiveMode.Create))
            {
                void Write(string name, string json) { using var writer = new StreamWriter(archive.CreateEntry(name).Open()); writer.Write(json); }
                Write("manifest.json", """{"format":"RBODY","version":3,"collection":"Fixture"}""");
                Write("catalogue.json", """
                {"bodies":[{"id":"b","display_name":"Misleading name","slots":{
                    "Chest":[{"id":"a","race_payloads":[
                        {"race_code":"0201","solver_payload_id":"mid"},
                        {"race_code":"1801","solver_payload_id":"viera"},
                        {"race_code":"1001","solver_payload_id":"missing"}]}],
                    "Feet":[{"id":"f","race_payloads":[{"race_code":"1101","solver_payload_id":"feet"}]}]
                }}]}
                """);
                Write("payload_index.json", """
                {"mid":{"joint_names":["j_kosi","iv_mune_l"]},
                 "viera":{"joint_names":["j_kosi","custom_viera"]},
                 "feet":{"joint_names":["j_asi_d_l","j_asi_e_l"]}}
                """);
            }
            var catalogue = BodyCatalogueReader.Read(path);
            var chest = catalogue.Variants.Single(v => v.Slot == BodySlots.Chest);
            var feet = catalogue.Variants.Single(v => v.Slot == BodySlots.Feet);
            Assert.Equal(new[] { "j_kosi", "custom_viera" }, chest.RigBonesForCharacter("1801"));
            Assert.Equal(new[] { "j_kosi", "iv_mune_l" }, chest.RigBonesForCharacter("0201"));
            Assert.Equal(new[] { "j_kosi", "iv_mune_l" }, chest.RigBonesForCharacter("1401"));
            Assert.Null(chest.RigBonesForCharacter("1001"));
            Assert.Equal("1101", CharacterRaceCatalog.ResolveBodyPayloadRace(feet, "1201"));
            Assert.Equal(new[] { "j_asi_d_l", "j_asi_e_l" }, feet.RigBonesForCharacter("1201"));
            Assert.Null(feet.RigBonesForCharacter("0201"));
        }
        finally { File.Delete(path); }
    }
}
