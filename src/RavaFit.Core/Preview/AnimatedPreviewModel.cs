using System.Buffers.Binary;
using System.Numerics;
using System.Text.Json;
using RavaFit.Core.Animation;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Core.Preview;

/// <summary>Read the native bridge's GLB once; reuse bind data and influences for each sampled pose.</summary>
public sealed class AnimatedPreviewModel
{
    private sealed record Node(string Name, int Parent, Pose Rest);
    private sealed record Part(PreviewMesh Mesh, int Node, int[] Joints, Matrix4x4[] InverseBind,
        int[][] JointIndices, float[][] Weights);
    private readonly Node[] _nodes;
    private readonly Part[] _parts;
    public IReadOnlyDictionary<int, string> MaterialNames { get; }
    public int PartCount => _parts.Length;
    public IEnumerable<PreviewMesh> RestMeshes => Skin([], [], []);
    private AnimatedPreviewModel(Node[] nodes, Part[] parts, Dictionary<int, string> materialNames)
        => (_nodes, _parts, MaterialNames) = (nodes, parts, materialNames);

    public IReadOnlyList<PreviewMesh> Skin(IReadOnlyList<string> names, IReadOnlyList<Pose> sourceRest,
        IReadOnlyList<Pose> sampled)
    {
        if (names.Count != sourceRest.Count || names.Count != sampled.Count)
            throw new ArgumentException("Animation pose and skeleton differ.");
        var lookup = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < names.Count; i++) if (!string.IsNullOrEmpty(names[i])) lookup.TryAdd(names[i], i);
        var worlds = new Matrix4x4[_nodes.Length];
        var complete = new bool[_nodes.Length];
        Matrix4x4 World(int i)
        {
            if (complete[i]) return worlds[i];
            var node = _nodes[i];
            var pose = node.Rest;
            if (lookup.TryGetValue(node.Name, out var track))
            {
                var rest = sourceRest[track];
                // Apply source-space local deltas, preserving the actor's own anatomy.
                pose = AnimationRetargetMath.Retarget(sampled[track], rest, node.Rest);
                if (Vector3.DistanceSquared(rest.Translation, node.Rest.Translation) < 1e-9f &&
                    MathF.Abs(Quaternion.Dot(rest.Rotation, node.Rest.Rotation)) > .99999f &&
                    Vector3.DistanceSquared(rest.Scale, node.Rest.Scale) < 1e-9f)
                    pose = sampled[track]; // same bind: preserve authored scale edits
            }
            var local = Matrix4x4.CreateScale(pose.Scale) * Matrix4x4.CreateFromQuaternion(pose.Rotation) *
                        Matrix4x4.CreateTranslation(pose.Translation);
            worlds[i] = node.Parent < 0 ? local : local * World(node.Parent);
            complete[i] = true;
            return worlds[i];
        }
        for (int i = 0; i < _nodes.Length; i++) World(i);
        var result = new List<PreviewMesh>(_parts.Length);
        foreach (var part in _parts)
        {
            var positions = new Vector3[part.Mesh.Positions.Length];
            var normals = new Vector3[positions.Length];
            var joints = part.Joints.Select((j, i) => part.InverseBind[i] * worlds[j]).ToArray();
            var normalMatrices = joints.Select(NormalMatrix).ToArray();
            var unskinned = worlds[part.Node];
            var unskinnedNormals = NormalMatrix(unskinned);
            for (int v = 0; v < positions.Length; v++)
            {
                var p = part.Mesh.Positions[v];
                var n = part.Mesh.Normals[v];
                float total = 0;
                for (int k = 0; k < part.Weights[v].Length; k++)
                {
                    var w = part.Weights[v][k];
                    if (w <= 0) continue;
                    var j = part.JointIndices[v][k];
                    positions[v] += Vector3.Transform(p, joints[j]) * w;
                    normals[v] += Vector3.TransformNormal(n, normalMatrices[j]) * w;
                    total += w;
                }
                positions[v] = total > 0 ? positions[v] / total : Vector3.Transform(p, unskinned);
                if (total <= 0) normals[v] = Vector3.TransformNormal(n, unskinnedNormals);
                if (normals[v].LengthSquared() > 1e-12f) normals[v] = Vector3.Normalize(normals[v]);
            }
            result.Add(part.Mesh with { Positions = positions, Normals = normals });
        }
        return result;
    }

    private static Matrix4x4 NormalMatrix(Matrix4x4 m)
        => Matrix4x4.Invert(m, out var inv) ? Matrix4x4.Transpose(inv) : m;

    public static AnimatedPreviewModel Read(byte[] glb, int firstPartIndex = 0)
    {
        if (glb.Length < 20 || BinaryPrimitives.ReadUInt32LittleEndian(glb) != 0x46546C67)
            throw new InvalidDataException("Not a native GLB model.");
        int jsonLength = BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12));
        using var doc = JsonDocument.Parse(glb.AsMemory(20, jsonLength));
        var root = doc.RootElement;
        if (!root.TryGetProperty("meshes", out var meshes) || meshes.GetArrayLength() == 0 ||
            20L + jsonLength + 8 >= glb.Length)
            throw new InvalidDataException("Model has no visible geometry.");
        var binStart = 28 + jsonLength;
        var nodes = root.GetProperty("nodes");
        var parents = Enumerable.Repeat(-1, nodes.GetArrayLength()).ToArray();
        for (int i = 0; i < parents.Length; i++)
            if (nodes[i].TryGetProperty("children", out var children))
                foreach (var child in children.EnumerateArray()) parents[child.GetInt32()] = i;
        var rig = new Node[parents.Length];
        for (int i = 0; i < rig.Length; i++)
        {
            var node = nodes[i];
            Pose pose;
            if (node.TryGetProperty("matrix", out var matrix))
            {
                if (!Matrix4x4.Decompose(Matrix(matrix.EnumerateArray().Select(x => x.GetSingle()).ToArray()), out var s, out var r, out var t))
                    throw new InvalidDataException("Unsupported node transform.");
                pose = new(t, r, s);
            }
            else
            {
                var t = Vec(node, "translation", Vector3.Zero);
                var s = Vec(node, "scale", Vector3.One);
                var r = node.TryGetProperty("rotation", out var q)
                    ? new Quaternion(q[0].GetSingle(), q[1].GetSingle(), q[2].GetSingle(), q[3].GetSingle()) : Quaternion.Identity;
                pose = new(t, Quaternion.Normalize(r), s);
            }
            rig[i] = new(node.TryGetProperty("name", out var name) ? name.GetString() ?? "" : "", parents[i], pose);
        }

        float[][] Read(int accessor)
        {
            var a = root.GetProperty("accessors")[accessor];
            if (a.TryGetProperty("sparse", out _) || !a.TryGetProperty("bufferView", out var vi))
                throw new InvalidDataException("Unsupported sparse data in native model.");
            var view = root.GetProperty("bufferViews")[vi.GetInt32()];
            int component = a.GetProperty("componentType").GetInt32();
            int components = a.GetProperty("type").GetString() switch { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, "MAT4" => 16, _ => throw new InvalidDataException("Unsupported GLB accessor.") };
            int bytes = component switch { 5120 or 5121 => 1, 5122 or 5123 => 2, 5125 or 5126 => 4, _ => throw new InvalidDataException("Unsupported GLB component.") };
            int stride = view.TryGetProperty("byteStride", out var st) ? st.GetInt32() : bytes * components;
            int offset = checked(binStart + Int(view, "byteOffset") + Int(a, "byteOffset"));
            int count = a.GetProperty("count").GetInt32();
            if (count < 0 || count > 10_000_000 || stride < bytes * components || offset < binStart ||
                (long)offset + (long)Math.Max(0, count - 1) * stride + bytes * components > glb.Length)
                throw new InvalidDataException("Invalid model accessor range.");
            bool normalize = a.TryGetProperty("normalized", out var normalized) && normalized.GetBoolean();
            var result = new float[count][];
            for (int i = 0; i < count; i++)
            {
                result[i] = new float[components];
                for (int c = 0; c < components; c++)
                {
                    var span = glb.AsSpan(offset + i * stride + c * bytes, bytes);
                    float x = component switch
                    {
                        5120 => unchecked((sbyte)span[0]), 5121 => span[0],
                        5122 => BinaryPrimitives.ReadInt16LittleEndian(span), 5123 => BinaryPrimitives.ReadUInt16LittleEndian(span),
                        5125 => BinaryPrimitives.ReadUInt32LittleEndian(span), 5126 => BinaryPrimitives.ReadSingleLittleEndian(span),
                        _ => 0
                    };
                    if (normalize) x = component switch { 5120 => Math.Max(-1f, x / 127), 5121 => x / 255, 5122 => Math.Max(-1f, x / 32767), 5123 => x / 65535, _ => x };
                    result[i][c] = x;
                }
            }
            return result;
        }

        var parts = new List<Part>();
        var materials = new Dictionary<int, string>();
        for (int i = 0; i < rig.Length; i++)
        {
            var node = nodes[i];
            if (!node.TryGetProperty("mesh", out var mi)) continue;
            int[] joints = []; Matrix4x4[] ibm = [];
            if (node.TryGetProperty("skin", out var si))
            {
                var skin = root.GetProperty("skins")[si.GetInt32()];
                joints = skin.GetProperty("joints").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                ibm = skin.TryGetProperty("inverseBindMatrices", out var ib)
                    ? Read(ib.GetInt32()).Select(Matrix).ToArray() : Enumerable.Repeat(Matrix4x4.Identity, joints.Length).ToArray();
                if (ibm.Length != joints.Length || joints.Any(j => j < 0 || j >= rig.Length)) throw new InvalidDataException("Invalid skin joints.");
            }
            foreach (var primitive in meshes[mi.GetInt32()].GetProperty("primitives").EnumerateArray())
            {
                if (primitive.TryGetProperty("mode", out var mode) && mode.GetInt32() != 4) continue;
                var attrs = primitive.GetProperty("attributes");
                var pos = Read(attrs.GetProperty("POSITION").GetInt32()).Select(V3).ToArray();
                if (pos.Length == 0) continue;
                var hasNormal = attrs.TryGetProperty("NORMAL", out var ni);
                var normals = hasNormal ? Read(ni.GetInt32()).Select(V3).ToArray() : new Vector3[pos.Length];
                var hasUv = attrs.TryGetProperty("TEXCOORD_0", out var ui);
                var uv = hasUv ? Read(ui.GetInt32()).Select(x => new Vector2(x[0], x[1])).ToArray() : new Vector2[pos.Length];
                var indices = primitive.TryGetProperty("indices", out var idx)
                    ? Read(idx.GetInt32()).Select(x => checked((int)x[0])).ToArray() : Enumerable.Range(0,pos.Length).ToArray();
                if (normals.Length != pos.Length || uv.Length != pos.Length || indices.Length % 3 != 0 || indices.Any(j => j < 0 || j >= pos.Length))
                    throw new InvalidDataException("Invalid native model topology.");
                var ji = Enumerable.Range(0, pos.Length).Select(_ => new List<int>()).ToArray();
                var weights = Enumerable.Range(0, pos.Length).Select(_ => new List<float>()).ToArray();
                if (joints.Length > 0)
                    for (int set = 0; attrs.TryGetProperty($"JOINTS_{set}", out var jiAccessor) && attrs.TryGetProperty($"WEIGHTS_{set}", out var wAccessor); set++)
                    {
                        var ja = Read(jiAccessor.GetInt32()); var wa = Read(wAccessor.GetInt32());
                        if (ja.Length != pos.Length || wa.Length != pos.Length) throw new InvalidDataException("Invalid skin weights.");
                        for (int v = 0; v < pos.Length; v++)
                            for (int k = 0; k < ja[v].Length; k++)
                            {
                                var weight = wa[v][k]; if (weight <= 0) continue;
                                var joint = (int)ja[v][k];
                                if (joint < 0 || joint >= joints.Length || !float.IsFinite(weight)) throw new InvalidDataException("Invalid skin influence.");
                                ji[v].Add(joint); weights[v].Add(weight);
                            }
                    }
                var partId = firstPartIndex + parts.Count;
                if (primitive.TryGetProperty("material", out var material))
                {
                    var mat = root.GetProperty("materials")[material.GetInt32()];
                    if (mat.TryGetProperty("name", out var name)) materials[partId] = name.GetString() ?? "";
                }
                parts.Add(new(new(partId, pos, normals, uv, indices, hasNormal, hasUv), i, joints, ibm,
                    ji.Select(x => x.ToArray()).ToArray(), weights.Select(x => x.ToArray()).ToArray()));
            }
        }
        return new(rig, parts.ToArray(), materials);
    }
    private static int Int(JsonElement el, string key) => el.TryGetProperty(key, out var v) ? v.GetInt32() : 0;
    private static Vector3 Vec(JsonElement el, string key, Vector3 fallback) => el.TryGetProperty(key, out var v) ? new(v[0].GetSingle(),v[1].GetSingle(),v[2].GetSingle()) : fallback;
    private static Vector3 V3(float[] x) => new(x[0],x[1],x[2]);
    private static Matrix4x4 Matrix(float[] x) => new(x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11],x[12],x[13],x[14],x[15]);
}
