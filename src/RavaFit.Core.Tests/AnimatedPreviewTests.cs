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
