using System.Text.Json.Nodes;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using Xunit;

namespace RavaFit.Core.Tests;

public class ModOptionCategoryTests
{
    [Fact]
    public void BodyAndRaceGroupsUseOptionIntentNotRaceCodesInGamePaths()
    {
        var bodies = Group("""
            {"Name":"Body Size","Type":"Single","Options":[
              {"Name":"YAB Medium","Files":{"chara/equipment/e0042/model/c0201e0042_top.mdl":"size.mdl","chara/equipment/e0042/texture/a.tex":"a.tex"},
               "Manipulations":[{"Type":"Atr","Manipulation":{"Attribute":"rf_toggle","Entry":false}}]},
              {"Name":"Default","Files":{}},
              {"Name":"Texture only","Files":{"chara/equipment/e0042/material/v0001/mt_a.mtrl":"alt.mtrl"}}
            ]}
            """);
        Assert.Equal(new[] { ModOptionCategory.BodyVariants, ModOptionCategory.BodyVariants, ModOptionCategory.TexturesMaterials },
            ModOptionCategoryClassifier.ClassifyGroup(bodies));
        var race = Group("""
            {"Name":"Race / Gender","Type":"Single","Options":[
              {"Name":"Viera","Files":{"chara/equipment/e0042/model/c1801e0042_top.mdl":"model.mdl"}},
              {"Name":"Miqo'te","FileSwaps":{"chara/equipment/e0042/model/c0801e0042_top.mdl":"chara/equipment/e0042/model/c0201e0042_top.mdl"}}
            ]}
            """);
        Assert.All(ModOptionCategoryClassifier.ClassifyGroup(race), category => Assert.Equal(ModOptionCategory.RaceGender, category));
        var unlabeled = Group("""
            {"Name":"Extras","Type":"Single","Options":[{"Name":"Cape","Files":{"chara/equipment/e0042/model/c1801e0042_top.mdl":"cape.mdl"}}]}
            """);
        Assert.Equal(ModOptionCategory.Other, Assert.Single(ModOptionCategoryClassifier.ClassifyGroup(unlabeled)));
    }

    [Fact]
    public void ActualMaterialAndVisibilityDataClassifyWithoutHelpfulNames()
    {
        var materials = Group("""
            {"Name":"Choice","Type":"Single","Options":[
              {"Name":"Original"},
              {"Name":"B","Files":{"chara/texture/example.TEX":"replacement.bin"}},
              {"Name":"C","FileSwaps":{"chara/material/mt_a.mtrl":"chara/material/mt_b.mtrl"}}
            ]}
            """);
        Assert.All(ModOptionCategoryClassifier.ClassifyGroup(materials), category => Assert.Equal(ModOptionCategory.TexturesMaterials, category));

        var visibility = Group("""
            {"Name":"Extra controls","Type":"Multi","Options":[
              {"Name":"Bow","Manipulations":[{"Type":"Atr","Manipulation":{"Attribute":"rf_bow","Entry":true}}]},
              {"Name":"Default"}
            ]}
            """);
        Assert.All(ModOptionCategoryClassifier.ClassifyGroup(visibility), category => Assert.Equal(ModOptionCategory.Visibility, category));

        var legacy = Group("""
            {"Name":"Straps","Type":"Single","Description":"RavaFit visibility control: chara/equipment/example.mdl","Options":[
              {"Name":"Show","Files":{}},{"Name":"Hide","Files":{"chara/equipment/example.mdl":"hidden.mdl"}}
            ]}
            """);
        Assert.All(ModOptionCategoryClassifier.ClassifyGroup(legacy), category => Assert.Equal(ModOptionCategory.Visibility, category));
    }

    [Fact]
    public void ImcChangesDistinguishMaterialsFromAttributesAndDoNotGuessMixedEntries()
    {
        var imc = Group("""
            {"Name":"Variants","Type":"Imc","DefaultEntry":{"MaterialId":1,"AttributeMask":0},"Options":[
              {"Name":"A","MaterialId":2,"AttributeMask":0},
              {"Name":"B","Entry":{"MaterialId":1,"AttributeMask":4}},
              {"Name":"C","MaterialId":2,"AttributeMask":4},
              {"Name":"Default","MaterialId":1,"AttributeMask":0}]}
            """);
        Assert.Equal(new[] { ModOptionCategory.TexturesMaterials, ModOptionCategory.Visibility, ModOptionCategory.Other, ModOptionCategory.Other },
            ModOptionCategoryClassifier.ClassifyGroup(imc));
        var attributes = Group("""
            {"Name":"Options","Type":"Imc","OnlyAttributes":true,"Options":[{"Name":"A","MaterialId":7,"AttributeMask":1}]}
            """);
        Assert.Equal(ModOptionCategory.Visibility, Assert.Single(ModOptionCategoryClassifier.ClassifyGroup(attributes)));
    }

    [Fact]
    public void MixedGroupsKeepIndividualCategoriesAndUncertainOptionsAccessible()
    {
        var mixed = Group("""
            {"Name":"Extras","Type":"Multi","Options":[
              {"Name":"Dance and sound","Files":{"chara/animation/a.pap":"dance.pap","sound/a.scd":"sound.scd"}},
              {"Name":"Music","Files":{"sound/a.scd":"audio.scd"}},
              {"Name":"Particles","Files":{"vfx/a.avfx":"particles.avfx"}},
              {"Name":"Pattern","Files":{"chara/texture/d.tex":"red.tex"}},
              {"Name":"Default"},
              {"Name":"Unknown","Description":"These comments mention a.tex but aren't an actual mapping."}
            ]}
            """);
        Assert.Equal(new[] { ModOptionCategory.Animation, ModOptionCategory.SoundVfx, ModOptionCategory.SoundVfx,
            ModOptionCategory.TexturesMaterials, ModOptionCategory.Other, ModOptionCategory.Other },
            ModOptionCategoryClassifier.ClassifyGroup(mixed));
    }

    [Fact]
    public void NamedBodyPageProvidesContextForGenericModelOptions()
    {
        var group = Group("""
            {"Name":"Top","Type":"Single","Options":[{"Name":"Type A","Files":{"chara/equipment/e0001/model/c0201e0001_top.mdl":"a.mdl"}}]}
            """);
        Assert.Equal(ModOptionCategory.Other, Assert.Single(ModOptionCategoryClassifier.ClassifyGroup(group)));
        Assert.Equal(ModOptionCategory.BodyVariants, Assert.Single(ModOptionCategoryClassifier.ClassifyGroup(group, "Body Variants")));
    }

    private static V4GroupInfo Group(string json)
    {
        var node = JsonNode.Parse(json)!.AsObject();
        return new V4GroupInfo(null, node["Name"]!.GetValue<string>(), node["Type"]!.GetValue<string>(), node,
            node["Options"]!.AsArray().OfType<JsonObject>()
                .Select(option => new V4OptionInfo(null, option["Name"]!.GetValue<string>(), option)).ToArray());
    }
}
