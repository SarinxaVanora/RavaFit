using System.Text.Json.Nodes;
using RavaFit.Core.Models;
using RavaFit.Core.Penumbra;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class ModOptionBulkRemovalTests
{
    private static ModOptionCleanupCandidate Row(string group, string option, ModOptionCategory category = ModOptionCategory.BodyVariants)
        => new(group, group, "Single", option, option, ModOptionKind.Gear, 1, category);

    [Fact]
    public void SelectionUsesOnlyTheActualFilteredRowsAndKeepsIndividualToggles()
    {
        var rows = new[] { Row("Chest", "Rue Medium"), Row("Legs", "Rue Small"),
            Row("Chest", "YAB Medium"), Row("Materials", "Rue Blue", ModOptionCategory.TexturesMaterials),
            Row("Chest", "RueXB Medium"), Row("Chest", "Neolithe Smaller") };
        var selection = new HashSet<string> { ModOptionBulkSelection.Key(rows[2]) };
        var visible = ModOptionBulkSelection.Filter(rows, r => r.Category == ModOptionCategory.BodyVariants, "", "rue");
        Assert.Equal(new[] {rows[0], rows[1]}, visible);
        ModOptionBulkSelection.SelectAllVisible(selection,visible);
        Assert.Equal(2,selection.Count);
        Assert.DoesNotContain(ModOptionBulkSelection.Key(rows[2]),selection);
        selection.Remove(ModOptionBulkSelection.Key(rows[1]));
        Assert.Single(selection);
        var narrowed = ModOptionBulkSelection.Filter(rows, _ => true, "Legs", "Rue");
        ModOptionBulkSelection.RestrictToVisible(selection,narrowed);
        Assert.Empty(selection);
        ModOptionBulkSelection.SelectAllVisible(selection,narrowed);
        Assert.Equal(ModOptionBulkSelection.Key(rows[1]),Assert.Single(selection));
        Assert.Equal(new[] {rows[1]},ModOptionBulkSelection.Filter(rows,_=>true,"","Small"));
        Assert.Equal(new[] {rows[0],rows[3]},ModOptionBulkSelection.Filter(rows,_=>true,"Rue","Rue").Where(r=>r.OptionName!="Rue Small"));
    }

    [Fact]
    public void FamilyMatchesGroupNameAndOptionNameWithWordBoundaries()
    {
        var rows = new[] { Row("Neolithe Chest","Medium"), Row("Neolithe Chest","Small"),
            Row("Legs","Neolithe - Medium"), Row("Legs","NeoNeolithe"), Row("Other","Smallish") };
        Assert.Equal(rows.Take(3),ModOptionBulkSelection.Filter(rows,_=>true,"","neolithe"));
        Assert.Equal(new[] {rows[0],rows[2]},ModOptionBulkSelection.Filter(rows,_=>true,"Neolithe","Medium"));
        Assert.Equal(new[] {rows[1]},ModOptionBulkSelection.Filter(rows,_=>true,"","Small"));
        Assert.Empty(ModOptionBulkSelection.Filter(rows,_=>true,"no matching option",""));
    }

    private static JsonObject Option(string name, Guid id) => new() { ["Name"]=name, ["Id"]=id.ToString(), ["Files"]=new JsonObject() };
    private static JsonObject Group(string name, string type, int settings, params JsonObject[] options)
        => new() { ["Name"]=name, ["Id"]=Guid.NewGuid().ToString(), ["Type"]=type, ["DefaultSettings"]=settings, ["Options"]=new JsonArray(options) };
    private static JsonObject Setting(Guid id) => new() { ["Type"]="Setting", ["Setting"]=id.ToString() };
    private static JsonObject Compound(string type, params JsonObject[] nodes) => new() { ["Type"]=type, ["Conditions"]=new JsonArray(nodes) };

    private static void WithDocument(Action<PenumbraV4Document> test, params JsonObject[] groups)
    {
        var dir = Directory.CreateTempSubdirectory("ravafit-bulk-removal-");
        try
        {
            var path = Path.Combine(dir.FullName,"meta.json");
            File.WriteAllText(path,new JsonObject { ["FileVersion"]=4, ["Groups"]=new JsonArray(groups) }.ToJsonString());
            test(PenumbraV4Document.Load(path));
        }
        finally { dir.Delete(true); }
    }

    [Fact]
    public void RemovingOneFamilyPreservesSharedDependenciesAndPreviewsEveryDependent()
    {
        var rue=Guid.NewGuid(); var yab=Guid.NewGuid(); var dependent=Guid.NewGuid();
        var chest=Group("Chest","Single",1,Option("Rue",rue),Option("YAB",yab));
        var shared=Group("Shared colour","Single",0,Option("Blue",Guid.NewGuid()));
        shared["Condition"]=Compound("Or",Setting(rue),Setting(yab));
        var direct=Group("Rue toggles","Multi",1,Option("Toggle",dependent));
        direct["Condition"]=Setting(rue);
        var transitive=Group("Dependent colour","Single",0,Option("Red",Guid.NewGuid()));
        transitive["Condition"]=Setting(dependent);
        WithDocument(doc =>
        {
            var selected = new ModOptionCleanupSelection(doc.Groups[0].StableKey,rue.ToString());
            var plan=ModOptionRemovalPlan.Apply(doc,[selected],"test-hash");
            Assert.Equal("test-hash",plan.MetadataHash);
            Assert.Equal(3,plan.Rows.Count);
            Assert.Equal(2,plan.Rows.Count(r=>r.Dependent));
            Assert.Equal(2,plan.RemovedGroups);
            Assert.Equal("Rue",Assert.Single(plan.Rows,r=>!r.Dependent).Option);
            var remaining=(JsonArray)doc.Root["Groups"]!;
            Assert.Equal(2,remaining.Count);
            Assert.Equal("YAB",remaining[0]!["Options"]![0]!["Name"]!.ToString());
            Assert.Equal("0",remaining[0]!["DefaultSettings"]!.ToString());
            Assert.Equal(yab.ToString(),remaining[1]!["Condition"]!["Conditions"]![0]!["Setting"]!.ToString());
            Assert.Single((JsonArray)remaining[1]!["Condition"]!["Conditions"]!);
        },chest,shared,direct,transitive);
    }

    [Fact]
    public void MultipleRemovalRemapsSingleAndMultiDefaultsAndOptionDependencies()
    {
        var a=Guid.NewGuid(); var b=Guid.NewGuid(); var c=Guid.NewGuid(); var d=Guid.NewGuid();
        var single=Group("Sizes","Single",2,Option("Small",a),Option("Medium",b),Option("Large",c),Option("XL",d));
        var e=Guid.NewGuid(); var f=Guid.NewGuid(); var g=Guid.NewGuid();
        var multi=Group("Extras","Multi",7,Option("A",e),Option("B",f),Option("C",g));
        var dependent=Option("Depends on small",Guid.NewGuid()); dependent["Condition"]=Setting(a);
        var survivor=Option("Keep",Guid.NewGuid());
        var mixed=Group("Mixed","Single",1,dependent,survivor);
        WithDocument(doc=>
        {
            var plan=ModOptionRemovalPlan.Apply(doc,[new(doc.Groups[0].StableKey,a.ToString()),
                new(doc.Groups[0].StableKey,b.ToString()),new(doc.Groups[1].StableKey,f.ToString())],"hash");
            Assert.Equal(4,plan.Rows.Count);
            Assert.Single(plan.Rows,r=>r.Dependent);
            var groups=(JsonArray)doc.Root["Groups"]!;
            Assert.Equal("0",groups[0]!["DefaultSettings"]!.ToString());
            Assert.Equal("Large",groups[0]!["Options"]![0]!["Name"]!.ToString());
            Assert.Equal("3",groups[1]!["DefaultSettings"]!.ToString());
            Assert.Equal("Keep",groups[2]!["Options"]![0]!["Name"]!.ToString());
        },single,multi,mixed);
    }

    [Fact]
    public void StaleOrAmbiguousSelectionAndUnsupportedDependencyAreRejected()
    {
        var a=Guid.NewGuid();
        var first=Group("Chest","Single",0,Option("Rue",a),Option("YAB",Guid.NewGuid()));
        var second=Group("Unknown condition","Single",0,Option("Keep",Guid.NewGuid()));
        second["Condition"]=new JsonObject { ["Type"]="Unknown", ["Setting"]=a.ToString() };
        WithDocument(doc=>
        {
            Assert.Throws<InvalidOperationException>(()=>ModOptionRemovalPlan.Apply(doc,[new(doc.Groups[0].StableKey,"missing")],"hash"));
            Assert.Throws<InvalidDataException>(()=>ModOptionRemovalPlan.Apply(doc,[new(doc.Groups[0].StableKey,a.ToString())],"hash"));
        },first,second);
    }
}
