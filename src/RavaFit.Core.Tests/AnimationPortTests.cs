using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using System.Text.Json.Nodes;
using RavaFit.Core.Animation;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AnimationPortTests
{
    private static string Pap(string race, string name) => $"chara/human/c{race}/animation/a0001/nonresident/emot/{name}.pap";

    [Fact]
    public void DefaultRedirectsAreExactTargetRaceAndSameMotion()
    {
        var source = Pap("0201", "wave_loop");
        var target = Pap("0901", "wave_loop");
        var plan = AnimationPathPlan.Build([source], "0201", "0901", exists: path => path == target);
        Assert.Equal(target, plan[source]);
        Assert.Throws<FileNotFoundException>(() => AnimationPathPlan.Build([source], "0201", "0901", exists: _ => false));
    }

    [Fact]
    public void ExplicitTargetReplacesSelectedPapsIncludingPhaseFamilies()
    {
        var source = new[] { Pap("0201", "wave_loop"), Pap("0201", "wave_end"), Pap("0201", "wave_start") };
        var target = new[] { Pap("1801", "dance_start"), Pap("1801", "dance_loop"), Pap("1801", "dance_end") };
        var plan = AnimationPathPlan.Build(source, "0201", "1801", target, path => target.Contains(path));
        Assert.Equal(target[1], plan[source[0]]);
        Assert.Equal(target[2], plan[source[1]]);
        Assert.Equal(target[0], plan[source[2]]);
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.Build(source, "0201", "1601", target));
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.Build(source, "0201", "1801", [target[0], target[1]]));
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.Build(source, "0201", "1801",
            [target[0], target[1], Pap("1801", "different_loop")]));
        Assert.Throws<FileNotFoundException>(() => AnimationPathPlan.Build(source, "0201", "1801", target,
            path => path != target[1]));
    }

    [Fact]
    public void ExplicitSingleEntryMayReplaceDifferentMotionButNeverDifferentRace()
    {
        var src = Pap("0701", "single_pose");
        var dst = Pap("1401", "chosen_emote");
        Assert.Equal(dst, AnimationPathPlan.Build([src], "0701", "1401", [dst])[src]);
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.Build([src], "0701", "1401", [Pap("0201", "chosen_emote")]));
    }

    [Fact]
    public void ReplacementChoicesExcludeWrongRaceMissingFilesAndMismatchedPhases()
    {
        var source = new[] { Pap("0201", "wave_start"), Pap("0201", "wave_loop"), Pap("0201", "wave_end") };
        var valid = new[] { Pap("1801", "dance_loop"), Pap("1801", "dance_start"), Pap("1801", "dance_end") };
        var wrongRace = valid.Select(path => AnimationPathPlan.RewriteRace(path, "1401")).ToArray();
        var wrongPhase = new[] { valid[0], valid[1], Pap("1801", "dance_stop") };
        var duplicatePhase = new[] { valid[0], valid[1], Pap("1801", "other_loop") };
        var missingFile = new[] { valid[0], valid[1], Pap("1801", "missing_end") };
        var completeSource = source.Select(path => AnimationPathPlan.RewriteRace(path, "1801")).ToArray();
        var available = valid.Concat(wrongPhase).Concat(duplicatePhase).ToHashSet(StringComparer.OrdinalIgnoreCase);

        Assert.NotNull(AnimationPathPlan.TryBuildCompatible(source, "0201", "1801", valid, out _, available.Contains));
        foreach (var invalid in new[] { wrongRace, wrongPhase, duplicatePhase, missingFile, [] })
        {
            Assert.Null(AnimationPathPlan.TryBuildCompatible(source, "0201", "1801", invalid, out var reason, available.Contains));
            Assert.NotEmpty(reason);
        }
        // Same-on-target must not remain selectable if the exact original paths are absent.
        Assert.Null(AnimationPathPlan.TryBuildCompatible(source, "0201", "1801", null, out _, available.Contains));
        Assert.NotNull(AnimationPathPlan.TryBuildCompatible(source, "0201", "1801", null, out _, completeSource.Contains));
    }

    [Fact]
    public void ReplacementChoicesCheckActualPapHeadersForEveryMappedVariant()
    {
        var source = Pap("0201", "wave");
        var target = Pap("1801", "wave");
        var singleSource = PapTargetHeader.Read(PapFixture(201, 0, [("wave", 0, 0, 0)]));
        var alternativeSource = PapTargetHeader.Read(PapFixture(201, 0, [("wave_alt", 0, 0, 0)]));
        var validTarget = PapTargetHeader.Read(PapFixture(1801, 0, [("chosen", 0, 0, 0)]));
        var sharedTarget = PapTargetHeader.Read(PapFixture(201, 0, [("chosen", 0, 0, 0)]));
        var multiTarget = PapTargetHeader.Read(PapFixture(1801, 0, [("chosen", 0, 0, 0), ("second", 0, 1, 0)]));
        var multiSource = PapTargetHeader.Read(PapFixture(201, 0, [("wave", 0, 0, 0), ("second", 0, 1, 0)]));
        var sourceHeaders = new[] { singleSource, alternativeSource };
        var targets = new[] { validTarget, sharedTarget, multiTarget };
        foreach (var header in targets)
        {
            var plan = AnimationPathPlan.TryBuildCompatible([source], "0201", "1801", [target], out _,
                validatePair: (_, _) =>
                {
                    foreach (var src in sourceHeaders) src.ValidateSelectedTarget(header, "1801");
                });
            Assert.Equal(header == validTarget, plan is not null);
        }

        // A target may be compatible with one option but not another in the same mod.
        Assert.Null(AnimationPathPlan.TryBuildCompatible([source], "0201", "1801", [target], out _,
            validatePair: (_, _) =>
            {
                singleSource.ValidateSelectedTarget(validTarget, "1801");
                multiSource.ValidateSelectedTarget(validTarget, "1801");
            }));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ExistingTargetMappingCannotEraseNewRedirectRegardlessOfJsonOrder(bool reverse)
    {
        var source = Pap("0201", "idle");
        var target = Pap("0901", "idle");
        var existing = new JsonObject { [source] = "source.pap", [target] = "old-target.pap", ["some/other.file"] = "keep.file" };
        (string OldKey, string? NewKey, JsonNode? Value)[] changes =
        [
            (source, target, JsonValue.Create("RavaFit/AnimationPort/0901/generated.pap")),
            (target, null, null),
        ];
        AnimationPathPlan.ReplaceMappings(existing, reverse ? changes.Reverse() : changes);
        Assert.Null(existing[source]);
        Assert.Equal("RavaFit/AnimationPort/0901/generated.pap", existing[target]!.GetValue<string>());
        Assert.Equal("keep.file", existing["some/other.file"]!.GetValue<string>());
    }

    [Fact]
    public void ConflictingRedirectsAreRejectedCaseInsensitively()
    {
        var target = Pap("0901", "idle");
        var existing = new JsonObject { [target.ToUpperInvariant()] = "one.pap" };
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.SetMapping(existing, target, JsonValue.Create("two.pap")!));
    }

    [Fact]
    public void SourceHeaderRaceAndTargetMetadataAreIndependentOfGameRedirect()
    {
        // Synthetic fixtures have the documented PAP header and info table structure,
        // not proprietary game HKX/TMB content. Retargeting must preserve source index and
        // payload bytes while stamping the selected target's skeleton and animation lookup.
        var source = PapFixture(201, 1, [("source_motion", (short)2, (short)7, 0)]);
        var target = PapFixture(901, 3, [("target_motion", (short)4, (short)0, 1)]);
        var sourceIdentity = PapTargetHeader.Read(source);
        var targetIdentity = PapTargetHeader.Read(target);
        var oldPayload = source.AsSpan(66).ToArray();
        sourceIdentity.ApplySelectedTarget(source, targetIdentity, "0901");
        var outputIdentity = PapTargetHeader.Read(source);
        Assert.Equal("0201", sourceIdentity.RaceCode);
        Assert.Equal("0901", outputIdentity.RaceCode);
        Assert.Equal(3, outputIdentity.Variant);
        Assert.Equal(new[] { "target_motion" }, outputIdentity.Names);
        Assert.Equal(new short[] { 7 }, outputIdentity.HavokIndices);
        Assert.Equal(4, BinaryPrimitives.ReadInt16LittleEndian(source.AsSpan(58, 2)));
        Assert.Equal(1, BinaryPrimitives.ReadInt32LittleEndian(source.AsSpan(62, 4)));
        Assert.Equal(oldPayload, source.AsSpan(66).ToArray());
        Assert.Throws<InvalidDataException>(() => sourceIdentity.ValidateSelectedTarget(targetIdentity, "0801"));
    }

    [Fact]
    public void AmbiguousMultiEntryPapOrWrongTargetIsRejectedBeforeRewrite()
    {
        var source = PapTargetHeader.Read(PapFixture(201, 1, [("motion_one", 1, 0, 0), ("motion_two", 1, 1, 0)]));
        var wrongOrder = PapTargetHeader.Read(PapFixture(901, 2, [("motion_two", 1, 0, 0), ("motion_one", 1, 1, 0)]));
        var missing = PapTargetHeader.Read(PapFixture(901, 2, [("motion_one", 1, 0, 0)]));
        Assert.Throws<InvalidDataException>(() => source.ValidateSelectedTarget(wrongOrder, "0901"));
        Assert.Throws<InvalidDataException>(() => source.ValidateSelectedTarget(missing, "0901"));
    }

    [Fact]
    public void AbackFullAndUpperPapsTargetVieraModelIdAndExactPhysicalRedirects()
    {
        // The observed failing port had correct c1801 redirects but retained ModelId 201
        // in both entries. This synthetic reproduction encodes the same header shape and
        // logical game paths, without embedding the user's game assets.
        var source = new[] {
            "chara/human/c0201/animation/a0001/bt_common/emote/act_emot13.pap",
            "chara/human/c0201/animation/a0001/bt_common/emote/u_act_emot13.pap",
        };
        var target = source.Select(path => AnimationPathPlan.RewriteRace(path, "1801")).ToArray();
        var mappings = AnimationPathPlan.Build(source, "0201", "1801", target);
        var metadata = new JsonObject { ["DefaultData"] = new JsonObject { ["Files"] = new JsonObject() } };
        var files = metadata["DefaultData"]!["Files"]!.AsObject();
        var written = new HashSet<string>();
        for (int i = 0; i < source.Length; i++)
        {
            var name = i == 0 ? "cbem_act_emot13" : "cbep_u_act_emot13";
            var oldPap = PapFixture(201, 0, [(name, (short)(i * 2), 0, 0)]);
            var actualTargetHeader = PapTargetHeader.Read(PapFixture(1801, 0, [(name, (short)(i * 2), 0, 0)]));
            var originalHeader = PapTargetHeader.Read(oldPap);
            Assert.Equal("0201", originalHeader.RaceCode);
            originalHeader.ApplySelectedTarget(oldPap, actualTargetHeader, "1801");
            Assert.Equal("1801", PapTargetHeader.Read(oldPap).RaceCode);
            var relative = "ravafit/animationport/1801/" + Path.GetFileName(target[i]);
            files[mappings[source[i]]] = relative;
            written.Add(relative);
        }
        AnimationPathPlan.ValidateGeneratedMappings(metadata, target, written.Contains);
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.ValidateGeneratedMappings(metadata, target, _ => false));
        files.Remove(target[0]);
        files[source[0]] = "ravafit/animationport/1801/act_emot13.pap";
        Assert.Throws<InvalidDataException>(() => AnimationPathPlan.ValidateGeneratedMappings(metadata, target, written.Contains));
    }

    [Fact]
    public void DifferentEmoteFamilyKeepsFullAndUpperBodyRoles()
    {
        var source = new[] { Pap("0201", "act_emot13"), Pap("0201", "u_act_emot13") };
        var target = new[] { Pap("1801", "u_act_emot99"), Pap("1801", "act_emot99") };
        var mappings = AnimationPathPlan.Build(source, "0201", "1801", target);
        Assert.Equal(target[1], mappings[source[0]]);
        Assert.Equal(target[0], mappings[source[1]]);
    }

    [Fact]
    public void DifferentBindScaleAndSourceScaleKeysDoNotChangeTargetProportions()
    {
        var source = new AnimationRetargetMath.Pose(new Vector3(0, 1, 0), Quaternion.Identity, new Vector3(1.8f, 0.5f, 2.1f));
        var target = new AnimationRetargetMath.Pose(new Vector3(0, 2, 0), Quaternion.Identity, new Vector3(0.7f, 1.2f, 0.85f));
        var key = source with { Translation = new Vector3(0.5f, 1.25f, 0), Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, 0.6f), Scale = new Vector3(4, 3, 2) };
        var output = AnimationRetargetMath.Retarget(key, source, target);
        Assert.Equal(target.Scale, output.Scale);
        Assert.Equal(new Vector3(1, 2.5f, 0), output.Translation);
        Assert.True(MathF.Abs(Quaternion.Dot(key.Rotation, output.Rotation)) > 0.9999f);
        var second = AnimationRetargetMath.Retarget(key with { Scale = new Vector3(0.1f, 8, 6) }, source, target);
        Assert.Equal(output, second);
        var rest = AnimationRetargetMath.Retarget(source, source, target);
        Assert.Equal(target.Translation, rest.Translation);
        Assert.Equal(target.Scale, rest.Scale);
    }

    [Fact]
    public void AdditiveKeysUseUnitScaleRatherThanAddingTargetRestTwice()
    {
        var source = new AnimationRetargetMath.Pose(new Vector3(0, 1, 0), Quaternion.Identity, new Vector3(2));
        var target = new AnimationRetargetMath.Pose(new Vector3(0, 3, 0), Quaternion.Identity, new Vector3(0.5f));
        var key = new AnimationRetargetMath.Pose(Vector3.UnitX, Quaternion.Identity, new Vector3(3));
        var output = AnimationRetargetMath.Retarget(key, source, target, additive: true);
        Assert.Equal(new Vector3(3, 0, 0), output.Translation);
        Assert.Equal(Vector3.One, output.Scale);
        Assert.True(MathF.Abs(Quaternion.Dot(Quaternion.Identity, output.Rotation)) > 0.9999f);
    }

    private static byte[] PapFixture(ushort race, byte variant, (string Name, short Type, short Index, int Face)[] entries)
    {
        int info = 26, hkx = info + entries.Length * 40, footer = hkx + 64;
        var bytes = new byte[footer + 16];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 0x20706170);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), 0x20001);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8), (ushort)entries.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(10), race);
        bytes[13] = variant;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(14), info);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(18), hkx);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(22), footer);
        for (var i = 0; i < entries.Length; i++)
        {
            var entry = entries[i];
            var row = bytes.AsSpan(info + i * 40, 40);
            Encoding.UTF8.GetBytes(entry.Name).CopyTo(row);
            BinaryPrimitives.WriteInt16LittleEndian(row[32..], entry.Type);
            BinaryPrimitives.WriteInt16LittleEndian(row[34..], entry.Index);
            BinaryPrimitives.WriteInt32LittleEndian(row[36..], entry.Face);
        }
        for (int i = hkx; i < bytes.Length; i++) bytes[i] = (byte)(i % 251);
        return bytes;
    }
}
