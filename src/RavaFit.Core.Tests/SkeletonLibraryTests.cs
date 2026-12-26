using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;
using RavaFit.Core.Skeletons;
using RavaFit.Core.Models;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class SkeletonLibraryTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ravafit-rig-test-" + Guid.NewGuid().ToString("N"));
    private static byte[] Sklb(byte variant)
    {
        var bytes = new byte[48];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 0x736B6C62);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(6), 0x3133);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(12), 16);
        new byte[] { 0x1e, 0x0d, 0xb0, 0xca, 0xce, 0xfa, 0x11, 0xd0 }.CopyTo(bytes, 16);
        bytes[30] = variant;
        return bytes;
    }
    private string Archive(bool bad = false)
    {
        Directory.CreateDirectory(_root);
        var archive = Path.Combine(_root, "sample.pmp");
        using var zip = ZipFile.Open(archive, ZipArchiveMode.Create);
        void Add(string path, byte[] bytes)
        { using var stream = zip.CreateEntry(path).Open(); stream.Write(bytes); }
        void Json(string path, object value) => Add(path, JsonSerializer.SerializeToUtf8Bytes(value));
        Add("meta.json", new byte[] { 0xef, 0xbb, 0xbf }.Concat(JsonSerializer.SerializeToUtf8Bytes(new { Name = "Example", Version = "1" })).ToArray());
        Json("default_mod.json", new { Files = new Dictionary<string,string> { [SkeletonLibrary.GamePath("0101")] = "rig\\male.sklb" } });
        Json("group_001.json", new { Name = "Variants", Options = new[] {
            new { Name = "A", Files = new Dictionary<string,string> { [SkeletonLibrary.GamePath("0201")] = "rig/a.sklb" } },
            new { Name = "B", Files = new Dictionary<string,string> { [SkeletonLibrary.GamePath("0201")] = bad ? "rig/missing.sklb" : "rig/b.sklb" } },
        } });
        Add("rig/male.sklb", Sklb(1)); Add("rig/a.sklb", Sklb(2)); Add("rig/b.sklb", Sklb(3));
        return archive;
    }
    [Fact]
    public void ImportRetainsExactRaceAndDistinctOptionPayloads()
    {
        var library = new SkeletonLibrary(Path.Combine(_root, "library"));
        var archive = Archive();
        var variants = library.Import(archive);
        Assert.Equal(3, variants.Count);
        var a = variants.Single(v => v.Name.EndsWith("/ A"));
        var b = variants.Single(v => v.Name.EndsWith("/ B"));
        Assert.NotEqual(a.Id, b.Id);
        Assert.Equal(a.RaceHashes["0101"], b.RaceHashes["0101"]);
        Assert.NotEqual(a.RaceHashes["0201"], b.RaceHashes["0201"]);
        Assert.True(library.Supports(a.Id, ["0101","0201"]));
        Assert.False(library.Supports(a.Id, ["0201","1801"]));
        Assert.Throws<InvalidOperationException>(() => library.ResolveBasePath(a.Id,"1801",SkeletonLibrary.GamePath("1801")));
        var path = library.ResolveBasePath(a.Id,"0201",SkeletonLibrary.GamePath("0201"));
        Assert.Equal(Sklb(2), File.ReadAllBytes(path));
        Assert.Equal(3, new SkeletonLibrary(Path.Combine(_root,"library")).Variants.Count);
        library.Import(archive);
        Assert.Equal(3, library.Variants.Count);
        File.WriteAllBytes(path, Sklb(9));
        Assert.Throws<InvalidDataException>(() => library.ResolveBasePath(a.Id,"0201",SkeletonLibrary.GamePath("0201")));
    }
    [Fact]
    public void BrokenImportDoesNotRegisterPartialVariants()
    {
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        Assert.Throws<InvalidDataException>(() => library.Import(Archive(bad:true)));
        Assert.Empty(library.Variants);
    }
    [Fact]
    public void VanillaAndResolvedRemainSeparate()
    {
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        var path = SkeletonLibrary.GamePath("1401");
        Assert.Equal(path, library.ResolveBasePath(SkeletonLibrary.Resolved,"1401",path));
        Assert.Equal("vanilla:" + path, library.ResolveBasePath(SkeletonLibrary.Vanilla,"1401",path));
        Assert.Throws<InvalidOperationException>(() => library.ResolveBasePath("unknown","1401",path));
        Assert.Equal(32, SkeletonLibrary.ExtractHavok(Sklb(2)).Length);
        Assert.Throws<InvalidDataException>(() => SkeletonLibrary.ExtractHavok(new byte[32]));
    }
    [Fact]
    public void ConsolidatedV4MetaImportsExactBaseRedirects()
    {
        var folder = Path.Combine(_root,"v4");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder,"meta.json"),JsonSerializer.Serialize(new {
            FileVersion=4, Name="V4", Version="2", DefaultData=new { Files=new Dictionary<string,string>() },
            Groups=new[] { new { Name="Skeleton", Options=new[] { new { Name="Rig",
                Files=new Dictionary<string,string> { [SkeletonLibrary.GamePath("1401")]="rig.sklb" }
            } } } }
        }));
        File.WriteAllBytes(Path.Combine(folder,"rig.sklb"),Sklb(4));
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        var variant = Assert.Single(library.Import(folder));
        Assert.Equal(Sklb(4), File.ReadAllBytes(library.ResolveBasePath(variant.Id,"1401",SkeletonLibrary.GamePath("1401"))));
        Assert.False(library.Supports(variant.Id,["0201"]));
    }
    [Fact]
    public void ExistingModFolderImportsOnlyRedirectedSkeletons()
    {
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        var folder = Path.Combine(_root,"installed");
        ZipFile.ExtractToDirectory(Archive(), folder);
        File.WriteAllText(Path.Combine(folder,"unrelated.txt"),"not a skeleton");
        var variants = library.Import(folder);
        Assert.Equal(3, variants.Count);
        Assert.Equal(3, library.Import(folder).Count);
        Assert.Equal(3, library.Variants.Count);
        Assert.Equal(3, Directory.GetFiles(Path.Combine(_root,"library"), "*.sklb").Length);
        Assert.Empty(Directory.GetFiles(Path.Combine(_root,"library"), "*.pmp"));
    }
    [Fact]
    public void SavedBodyReferenceIsExactRacePersistentAndNeverGuessesBetweenConflicts()
    {
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        var variants = library.Import(Archive());
        var a = variants.Single(v => v.Name.EndsWith("/ A"));
        var b = variants.Single(v => v.Name.EndsWith("/ B"));
        var chest = new BodyVariantInfo("Catalogue","body","Body","Chest","m","M","test",null,["0201"]);
        var legs = chest with { Slot = "Legs" };
        Assert.Equal(SkeletonLibrary.Resolved, library.ResolveBodyRig([(chest,"0201")]));
        library.RememberBodyRig([(chest,"0201")],a.Id);
        Assert.Equal(a.Id, library.ResolveBodyRig([(chest,"0201")]));
        Assert.Equal(SkeletonLibrary.Resolved, library.ResolveBodyRig([(chest,"1401")]));
        Assert.Throws<InvalidOperationException>(() => library.ResolveBodyRig([(chest,"0201"),(legs,"0201")]));
        library.RememberBodyRig([(legs,"0201")],b.Id);
        Assert.Throws<InvalidOperationException>(() => library.ResolveBodyRig([(chest,"0201"),(legs,"0201")]));
        library.RememberBodyRig([(legs,"0201")],a.Id);
        var reopened = new SkeletonLibrary(Path.Combine(_root,"library"));
        Assert.Equal(a.Id, reopened.ResolveBodyRig([(chest,"0201"),(legs,"0201")]));
        Assert.Throws<InvalidOperationException>(() => library.RememberBodyRig([(legs,"1801")],a.Id));
    }
    [Fact]
    public void BuiltInCatalogueCoexistsWithImportedRigAndPreservesBindings()
    {
        var imported = Archive();
        var library = new SkeletonLibrary(Path.Combine(_root,"library"));
        var variants = library.Import(imported);
        var rig = variants.First(v => v.RaceHashes.ContainsKey("0201"));
        var body = new BodyVariantInfo("Catalogue","body","Body","Chest","m","M","test",null,["0201"]);
        library.RememberBodyRig([(body,"0201")],rig.Id);
        var catalogue = Path.Combine(_root,"catalogue.zip");
        using (var zip = ZipFile.Open(catalogue, ZipArchiveMode.Create))
        {
            using (var manifest = zip.CreateEntry("catalogue.json").Open())
                JsonSerializer.Serialize(manifest, new { Schema=1, Variants=variants });
            foreach (var hash in variants.SelectMany(v => v.RaceHashes.Values).Distinct())
                zip.CreateEntryFromFile(Path.Combine(_root,"library",hash+".sklb"),hash+".sklb");
        }
        var stage = Path.Combine(_root,"built-in");
        SkeletonCatalogue.Extract(catalogue,stage);
        library.SetBuiltInDirectory(stage);
        Assert.Equal(3, library.BuiltInCount);
        Assert.Equal(3, library.Variants.Count);
        Assert.True(library.IsBuiltIn(rig.Id));
        Assert.StartsWith(stage,library.ResolveBasePath(rig.Id,"0201",SkeletonLibrary.GamePath("0201")));
        Assert.Equal(rig.Id,library.ResolveBodyRig([(body,"0201")]));
        library.SetBuiltInDirectory(null);
        Assert.Equal(0,library.BuiltInCount);
        Assert.Equal(3,library.Variants.Count);
        Assert.Equal(rig.Id,library.ResolveBodyRig([(body,"0201")]));
    }
    [Fact]
    public void BuiltInCatalogueRefusesUnreferencedAndCorruptPayloads()
    {
        var library=new SkeletonLibrary(Path.Combine(_root,"library"));
        var variant=library.Import(Archive()).First(v=>v.RaceHashes.Count==1);
        var hash=variant.RaceHashes.Values.Single();
        var path=Path.Combine(_root,"bad.zip");
        using(var zip=ZipFile.Open(path,ZipArchiveMode.Create))
        {
            using(var manifest=zip.CreateEntry("catalogue.json").Open())
                JsonSerializer.Serialize(manifest,new { Schema=1, Variants=new[]{variant} });
            using(var payload=zip.CreateEntry(hash+".sklb").Open()) payload.Write(Sklb(9));
        }
        var stage=Path.Combine(_root,"stage");
        Assert.Throws<InvalidDataException>(()=>SkeletonCatalogue.Extract(path,stage));
        Assert.False(File.Exists(Path.Combine(stage,"catalogue.json")));
        Assert.Equal(0,library.BuiltInCount);
    }
    [Fact]
    public void PublishedCatalogueMatchesManifestAndLoadsWithoutUserImports()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "distribution", "skeletons.json")))
            dir = dir.Parent;
        Assert.NotNull(dir);
        using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir!.FullName,"distribution","skeletons.json")));
        var asset = document.RootElement.GetProperty("skeletons");
        var archive = Path.Combine(dir.FullName,"distribution","assets",Path.GetFileName(new Uri(asset.GetProperty("url").GetString()!).AbsolutePath));
        Assert.Equal(asset.GetProperty("size").GetInt64(),new FileInfo(archive).Length);
        using(var input=File.OpenRead(archive))
            Assert.Equal(asset.GetProperty("sha256").GetString(),Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(input)).ToLowerInvariant());
        var stage=Path.Combine(_root,"published");
        SkeletonCatalogue.Extract(archive,stage);
        var library=new SkeletonLibrary(Path.Combine(_root,"empty-user-library"));
        library.SetBuiltInDirectory(stage);
        Assert.Equal(11,library.BuiltInCount);
        Assert.Equal(138,library.Variants.Sum(v=>v.RaceHashes.Count));
        Assert.Equal(3,library.Variants.Select(v=>v.Package).Distinct().Count());
        foreach(var v in library.Variants)
            foreach(var race in v.RaceHashes.Keys)
                Assert.StartsWith(stage,library.ResolveBasePath(v.Id,race,SkeletonLibrary.GamePath(race)));
        Assert.Empty(Directory.EnumerateFiles(Path.Combine(_root,"empty-user-library"),"*.sklb"));
    }
    public void Dispose() { if (Directory.Exists(_root)) Directory.Delete(_root, recursive:true); }
}
