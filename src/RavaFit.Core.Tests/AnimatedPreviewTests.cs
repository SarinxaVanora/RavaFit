using System.Numerics;
using System.Text;
using System.Text.Json;
using RavaFit.Core.Preview;
using Xunit;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Core.Tests;

public class AnimatedPreviewTests
{
    [Fact]
    public void SkinningRemapsActorProportionsAndKeepsBindAtRest()
    {
        var model = AnimatedPreviewModel.Read(BuildModel());
        var rest = model.RestMeshes.Single();
        Assert.Equal(new Vector3(2, 0, 0), rest.Positions[0]);
        Assert.Equal(Vector3.UnitZ, rest.Normals[0]);
        var source = new Pose(new Vector3(1,0,0), Quaternion.Identity, Vector3.One);
        var moved = source with { Translation = new Vector3(2,0,0) };
        var mesh = model.Skin(["joint"], [source], [moved]).Single();
        // Source limb length 1, actor limb length 2: local +1 becomes +2.
        Assert.InRange(mesh.Positions[0].X, 3.99999f, 4.00001f);
        Assert.Equal(3, mesh.Indices.Length);
        Assert.Equal("actual.mtrl", model.MaterialNames[0]);
        var rotated = model.Skin(["joint"], [source with { Translation = new(2,0,0) }],
            [new Pose(new(2,0,0), Quaternion.CreateFromAxisAngle(Vector3.UnitY, MathF.PI/2), Vector3.One)]).Single();
        Assert.InRange(rotated.Normals[0].X, .99999f, 1.00001f);
        Assert.InRange(rotated.Positions[1].Z, -.00001f, .00001f);
    }

    [Fact]
    public void LiveResourceOverlayUsesActualLoadedRedirect()
    {
        var context = PreviewResourceContext.FromActorResources(new Dictionary<string,HashSet<string>>
        {
            ["chara/test/material/v0005/foo.mtrl"] = ["chara/test/material/v0003/foo.mtrl"]
        });
        Assert.Equal("chara/test/material/v0005/foo.mtrl", context.Resolve("chara/test/material/v0003/foo.mtrl").GamePath);
        Assert.Single(context.FindMapped("foo.mtrl"));
    }

    [Fact]
    public void LiveAttributeMaskFiltersHiddenBodyAndAppliesSparseNativeShape()
    {
        var glb=BuildVisibilityModel();
        var attrs=new Dictionary<string,int>{{"visible",0},{"alternate",3}};
        var shapes=new Dictionary<string,int>{{"shp_hide",2}};
        var visibility=new PreviewNativeVisibility(attrs,1u,shapes,4u);
        var original=AnimatedPreviewModel.Read(glb);
        Assert.Equal(2,original.PartCount);
        var filtered=AnimatedPreviewModel.Read(glb,20,visibility);
        Assert.Equal(1,filtered.PartCount);
        Assert.Equal(20,filtered.RestMeshes.Single().PartIndex);
        // Sparse shape replaces the second vertex using the exporter-authored delta.
        Assert.Equal(new Vector3(0,2,0),filtered.RestMeshes.Single().Positions[1]);
        Assert.Equal(new Vector3(1,0,0),filtered.RestMeshes.Single().Positions[2]);
        var unshaped=AnimatedPreviewModel.Read(glb,0,visibility with {ShapeMask=0});
        Assert.Equal(new Vector3(0,1,0),unshaped.RestMeshes.Single().Positions[1]);
        Assert.False(visibility.IsVisible(["visible","alternate"]));
        Assert.True(visibility.IsVisible(["unrecognized"])) ;
        Assert.Equal("e:/mods/real/file.mdl",PreviewNativeVisibility.Identity("|24_3_ABCD|E:\\mods\\real\\file.mdl"));
    }

    [Fact]
    public void ActorOverlayBonesShareRenderedPoseAndRelativeScale()
    {
        var model=AnimatedPreviewModel.Read(BuildModel());
        var source=new Pose(new(1,0,0),Quaternion.Identity,Vector3.One);
        var sampled=source with {Translation=new(2,0,0),Scale=new(1,2,1)};
        var bones=new List<StudioBone>();
        var mesh=model.Skin(["joint"],[source],[sampled],bones).Single();
        var b=Assert.Single(bones);
        Assert.Equal("joint",b.Name);
        Assert.Equal(new Vector3(4,0,0),b.Origin);
        Assert.Equal(new Vector3(2,0,0),Vector3.TransformNormal(Vector3.UnitX,b.TranslationBasis));
        Assert.Equal(new Vector3(4,2,0),mesh.Positions[1]);
    }

    private static byte[] BuildVisibilityModel()
    {
        using var bin=new MemoryStream();using var w=new BinaryWriter(bin);
        foreach(var v in new float[]{0,0,0,0,1,0,1,0,0})w.Write(v);
        w.Write((byte)1);w.Write(new byte[3]); // sparse index, 4-byte padding
        foreach(var v in new float[]{0,1,0})w.Write(v);
        var json=JsonSerializer.SerializeToUtf8Bytes(new
        {
            nodes=new object[]{new{mesh=0,extras=new Dictionary<string,bool>{{"visible",true}}},new{mesh=0,extras=new Dictionary<string,bool>{{"alternate",true}}}},
            meshes=new[]{new{extras=new{targetNames=new[]{"shp_hide"}},primitives=new[]{new{attributes=new{POSITION=0},targets=new[]{new{POSITION=1}}}}}},
            bufferViews=new[]{new{buffer=0,byteOffset=0,byteLength=36},new{buffer=0,byteOffset=36,byteLength=1},new{buffer=0,byteOffset=40,byteLength=12}},
            accessors=new object[]{new{bufferView=0,componentType=5126,count=3,type="VEC3"},new{componentType=5126,count=3,type="VEC3",sparse=new{count=1,indices=new{bufferView=1,componentType=5121},values=new{bufferView=2}}}}
        });
        using var glb=new MemoryStream();using var output=new BinaryWriter(glb);
        int length=(json.Length+3)/4*4;
        output.Write(0x46546C67u);output.Write(2);output.Write(28+length+(int)bin.Length);output.Write(length);output.Write(0x4e4f534au);output.Write(json);
        for(int i=json.Length;i<length;i++)output.Write((byte)' ');
        output.Write((int)bin.Length);output.Write(0x004e4942u);output.Write(bin.ToArray());return glb.ToArray();
    }

    private static byte[] BuildModel()
    {
        using var binary = new MemoryStream(); using var writer = new BinaryWriter(binary);
        var views = new List<object>(); var accessors = new List<object>();
        int Add(float[] values, string type, int count)
        {
            int offset = (int)binary.Position;
            foreach (var v in values) writer.Write(v);
            var i = views.Count;
            views.Add(new { buffer = 0, byteOffset = offset, byteLength = values.Length*4 });
            accessors.Add(new { bufferView = i, componentType = 5126, type, count });
            return i;
        }
        var position = Add([2,0,0,2,1,0,3,0,0], "VEC3",3);
        var normal = Add([0,0,1,0,0,1,0,0,1], "VEC3",3);
        var joints = Add([0,0,0,0,0,0,0,0,0,0,0,0], "VEC4",3);
        var weights = Add([1,0,0,0,1,0,0,0,1,0,0,0], "VEC4",3);
        var inverseBind = Add([1,0,0,0,0,1,0,0,0,0,1,0,-2,0,0,1], "MAT4",1);
        var data = JsonSerializer.SerializeToUtf8Bytes(new
        {
            nodes = new object[] { new { name = "joint", translation = new[] {2,0,0} }, new { mesh = 0, skin = 0 } },
            meshes = new[] { new { primitives = new[] { new { attributes = new Dictionary<string,int> { ["POSITION"] = position, ["NORMAL"] = normal, ["JOINTS_0"] = joints, ["WEIGHTS_0"] = weights }, material = 0 } } } },
            materials = new[] { new { name = "actual.mtrl" } },
            skins = new[] { new { joints = new[] {0}, inverseBindMatrices = inverseBind } },
            accessors, bufferViews = views
        });
        using var glb = new MemoryStream(); using var output = new BinaryWriter(glb);
        int length = (data.Length+3)/4*4;
        output.Write(0x46546C67u); output.Write(2); output.Write(28+length+(int)binary.Length);
        output.Write(length); output.Write(0x4e4f534au); output.Write(data);
        for(int i=data.Length;i<length;i++) output.Write((byte)' ');
        output.Write((int)binary.Length); output.Write(0x004e4942u); output.Write(binary.ToArray());
        return glb.ToArray();
    }
}
