using System.Numerics;
using RavaFit.Core.Penumbra;
using RavaFit.Core.Preview;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class ModelPreviewTests
{
    [Fact]
    public void MaterialSamplerIdsAndColorTableUseAuthoredValues()
    {
        using var memory = new MemoryStream();
        using var w = new BinaryWriter(memory);
        var strings = System.Text.Encoding.ASCII.GetBytes("odd_name.tex\0another.tex\0character.shpk\0");
        w.Write(0x01030000u); w.Write((ushort)0); w.Write((ushort)2176);
        w.Write((ushort)strings.Length); w.Write((ushort)25);
        w.Write((byte)2); w.Write((byte)0); w.Write((byte)0); w.Write((byte)4);
        w.Write((ushort)0); w.Write((ushort)0); w.Write((ushort)13); w.Write((ushort)0);
        w.Write(strings);
        w.Write(0x053cu); // modern 32-row table
        for (var row = 0; row < 32; row++)
            for (var i = 0; i < 32; i++) w.Write(BitConverter.HalfToUInt16Bits((Half)(i == 0 ? row / 31f : 0f)));
        w.Write(new byte[128]); // dye data
        w.Write((ushort)0); w.Write((ushort)0); w.Write((ushort)0); w.Write((ushort)2); w.Write(28u);
        w.Write(0x0C5EC1F1u); w.Write(0u); w.Write((byte)0); w.Write(new byte[3]);
        w.Write(0x565F8FD8u); w.Write(0u); w.Write((byte)1); w.Write(new byte[3]);
        var m = PreviewMaterialFile.Parse(memory.ToArray());
        Assert.Equal("odd_name.tex", m.Samplers[PreviewSampler.Normal]);
        Assert.Equal("another.tex", m.Samplers[PreviewSampler.Index]);
        Assert.False(m.Samplers.ContainsKey(PreviewSampler.Diffuse));
        Assert.True(m.ModernColors);
        Assert.Equal(32, m.Colors.Count);
        Assert.Equal(1f, m.Colors[^1].Diffuse.X);
        var tex = new PreviewTexture(1, 1, [0, 0, 255, 255]); // pair 15, second row (green 0)
        var preview = new PreviewMaterial("test", m, new Dictionary<PreviewSampler, PreviewTexture> { [PreviewSampler.Index] = tex });
        Assert.Equal(1f, preview.ColorAt(Vector2.Zero, Vector4.One).Diffuse.X);
        tex.Bgra[1] = 255; // green 255 must select row A, not B
        Assert.Equal(m.Colors[30].Diffuse.X, preview.ColorAt(Vector2.Zero, Vector4.One).Diffuse.X);
        Assert.True(preview.IsResolved);
    }

    [Fact]
    public void SelectedModelResourcesIncludeRequiredAndOtherActiveGroupsButExcludeInactiveAlternatives()
    {
        var root = Path.Combine(Path.GetTempPath(), "rava-preview-test-" + Guid.NewGuid());
        Directory.CreateDirectory(root);
        try
        {
            var path = Path.Combine(root, "meta.json");
            File.WriteAllText(path, """
                {"FileVersion":4,"Name":"test","Groups":[
                  {"Name":"Required","Type":"Single","Options":[{"Name":"core","Files":{"chara/cloth.mtrl":"core.mtrl"}}]},
                  {"Name":"Body","Type":"Single","Options":[
                    {"Name":"first","Files":{"chara/body.tex":"first.tex"}},
                    {"Name":"selected","Files":{"chara/body.tex":"chosen.tex"}}]},
                  {"Name":"Colour","Type":"Single","Options":[
                    {"Name":"red","Files":{"chara/color.tex":"red.tex"}},
                    {"Name":"blue","Files":{"chara/color.tex":"blue.tex"},"FileSwaps":{"chara/swap.tex":"chara/color.tex"}}]}
                ]}
                """);
            var document = PenumbraV4Document.Load(path);
            var context = PreviewResourceContext.Create(document, "Body", "selected",
                new Dictionary<string, IReadOnlyCollection<string>> { ["Body"] = ["first"], ["Colour"] = ["blue"] });
            Assert.Equal(Path.Combine(root, "core.mtrl"), context.Resolve("chara/cloth.mtrl").Physical);
            Assert.Equal(Path.Combine(root, "chosen.tex"), context.Resolve("chara/body.tex").Physical);
            Assert.Equal(Path.Combine(root, "blue.tex"), context.Resolve("chara/color.tex").Physical);
            Assert.Equal(Path.Combine(root, "blue.tex"), context.Resolve("chara/swap.tex").Physical);
        }
        finally { Directory.Delete(root, true); }
    }

    [Fact]
    public void HairMaskDoesNotCoverCharacterWithOpaqueProxyGeometry()
    {
        var hairDefinition=new PreviewMaterialFile("hair.shpk",new Dictionary<PreviewSampler,string>(),[],0,false);
        var hair=new PreviewMaterial("hair",hairDefinition,new Dictionary<PreviewSampler,PreviewTexture>{
            [PreviewSampler.Normal]=new(1,1,[255,127,127,0])},Appearance:new(Vector3.One,Vector3.One,Vector3.One));
        Assert.True(hair.IsResolved);
        Assert.True(hair.HairCutout);
        var bodyDefinition=new PreviewMaterialFile("skin.shpk",new Dictionary<PreviewSampler,string>(),[],0,false,
            ShaderKeys:new Dictionary<uint,uint>{{0x380CAED0u,1u}});
        var body=new PreviewMaterial("skin",bodyDefinition,new Dictionary<PreviewSampler,PreviewTexture>{
            [PreviewSampler.Diffuse]=new(1,1,[0,0,255,255]),[PreviewSampler.Normal]=new(1,1,[0,127,127,255])});
        Assert.False(body.FaceSkin);
        PreviewMesh Mesh(int id,float depth)=>new(id,[new(-1,-1,depth),new(1,-1,depth),new(0,1,depth)],
            [Vector3.UnitZ,Vector3.UnitZ,Vector3.UnitZ],[Vector2.Zero,Vector2.UnitX,Vector2.UnitY],[0,1,2],true,true);
        var camera=new PreviewCamera(Vector3.Zero,1.5f,0,0,1,Vector2.Zero);
        var empty=new HashSet<int>();
        var material=new Dictionary<int,PreviewMaterial>{{1,hair},{2,body}};
        var bodyOnly=ModelPreviewRenderer.Render([Mesh(2,-.1f)],material,camera,PreviewMode.Materials,empty,-1,false,false,100,100);
        var behindHair=ModelPreviewRenderer.Render([Mesh(1,.1f),Mesh(2,-.1f)],material,camera,PreviewMode.Materials,empty,-1,false,false,100,100);
        Assert.Equal(bodyOnly.Bgra,behindHair.Bgra);
    }

    [Theory]
    [InlineData("characterocclusion.shpk")]
    [InlineData("shader/sm5/shpk/directionalshadow.shpk")]
    public void AuxiliaryOnlyPassNeverHidesRealCharacterSurface(string shader)
    {
        var body=new PreviewMaterial("skin",new PreviewMaterialFile("skin.shpk",new Dictionary<PreviewSampler,string>(),[],0,false),
            new Dictionary<PreviewSampler,PreviewTexture>{[PreviewSampler.Diffuse]=new(1,1,[0,0,255,255])});
        // A shader identity from the real loaded material is sufficient even if
        // its file could not be read. We don't guess from part/material name.
        var proxy=new PreviewMaterial("arbitrary",null,new Dictionary<PreviewSampler,PreviewTexture>(),NativeShader:shader);
        Assert.True(proxy.AuxiliaryRenderPass);
        Assert.False(body.AuxiliaryRenderPass);
        Assert.False((proxy with { NativeShader="skin.shpk" }).AuxiliaryRenderPass);
        Assert.False((proxy with { NativeShader="custom_skin_shadow.shpk" }).AuxiliaryRenderPass);
        PreviewMesh Mesh(int id,float depth)=>new(id,[new(-1,-1,depth),new(1,-1,depth),new(0,1,depth)],
            [Vector3.UnitZ,Vector3.UnitZ,Vector3.UnitZ],[Vector2.Zero,Vector2.UnitX,Vector2.UnitY],[0,1,2],true,true);
        var camera=new PreviewCamera(Vector3.Zero,1.5f,0,0,1,Vector2.Zero);
        var empty=new HashSet<int>();
        var mats=new Dictionary<int,PreviewMaterial>{{1,proxy},{2,body}};
        var only=ModelPreviewRenderer.Render([Mesh(2,-.1f)],mats,camera,PreviewMode.Materials,empty,-1,false,false,100,100);
        var overlapping=ModelPreviewRenderer.Render([Mesh(1,.1f),Mesh(2,-.1f)],mats,camera,PreviewMode.Materials,empty,-1,false,false,100,100);
        Assert.Equal(only.Bgra,overlapping.Bgra);
        var ordinary=new Dictionary<int,PreviewMaterial>{{1,proxy with { NativeShader="skin.shpk" }},{2,body}};
        var visible=ModelPreviewRenderer.Render([Mesh(1,.1f),Mesh(2,-.1f)],ordinary,camera,PreviewMode.Materials,empty,-1,false,false,100,100);
        Assert.False(only.Bgra.SequenceEqual(visible.Bgra));
    }

    [Fact]
    public void DepthBufferMakesOpaqueOrderIrrelevantAndUvWrappingWorks()
    {
        var texture = new PreviewTexture(2, 1, [0, 0, 255, 255, 255, 0, 0, 255]);
        Assert.Equal(texture.Sample(new(.25f, .5f), false), texture.Sample(new(1.25f, -.5f), false));
        Assert.Equal(texture.Sample(new(.75f, .5f), false), texture.Sample(new(1.25f, .5f), false, 1)); // mirror U
        Assert.Equal(texture.Sample(new(.75f, .5f), false), texture.Sample(new(5.25f, .5f), false, 2)); // clamp U
        var definition = new PreviewMaterialFile("test", new Dictionary<PreviewSampler, string>(), [], 0, false);
        PreviewMaterial Material(byte r, byte b) => new("test", definition,
            new Dictionary<PreviewSampler, PreviewTexture> { [PreviewSampler.Diffuse] = new(1, 1, [b, 0, r, 255]) });
        var materials = new Dictionary<int, PreviewMaterial> { [1] = Material(255, 0), [2] = Material(0, 255) };
        PreviewMesh Mesh(int part, float depth) => new(part, [new(-1,-1,depth), new(1,-1,depth), new(0,1,depth)],
            [Vector3.UnitZ,Vector3.UnitZ,Vector3.UnitZ], [Vector2.Zero,Vector2.UnitX,Vector2.UnitY], [0,1,2], true, true);
        var near = Mesh(1, .1f); var far = Mesh(2, -.1f);
        var camera = new PreviewCamera(Vector3.Zero, 1.5f, 0, 0, 1, Vector2.Zero);
        var empty = new HashSet<int>();
        var a = ModelPreviewRenderer.Render([near, far], materials, camera, PreviewMode.Materials, empty, -1, false, false, 100, 100);
        var b = ModelPreviewRenderer.Render([far, near], materials, camera, PreviewMode.Materials, empty, -1, false, false, 100, 100);
        Assert.Equal(a.Bgra, b.Bgra);
        var centre = (50 * 100 + 50) * 4;
        Assert.True(a.Bgra[centre + 2] > 180 && a.Bgra[centre] < 100);
    }
}
