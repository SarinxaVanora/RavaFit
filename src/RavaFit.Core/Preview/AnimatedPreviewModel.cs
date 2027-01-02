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
        IReadOnlyList<Pose> sampled, ICollection<StudioBone>? studioBones = null)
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
                // The editor owns these authored sampled scale keys. Display their
                // delta relative to the actor bind without resizing the actor at rest.
                static float ScaleDelta(float animated, float source, float target)
                    => MathF.Abs(source) > 1e-6f ? target * (animated / source) : target;
                pose = pose with { Scale = new(ScaleDelta(sampled[track].Scale.X, rest.Scale.X, node.Rest.Scale.X),
                    ScaleDelta(sampled[track].Scale.Y, rest.Scale.Y, node.Rest.Scale.Y),
                    ScaleDelta(sampled[track].Scale.Z, rest.Scale.Z, node.Rest.Scale.Z)) };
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
        if (studioBones is not null)
        {
            for (int i = 0; i < _nodes.Length; i++)
            {
                var node = _nodes[i];
                if (!lookup.TryGetValue(node.Name, out var track)) continue;
                var source = sourceRest[track];
                var sourceLength = source.Translation.Length(); var actorLength = node.Rest.Translation.Length();
                var ratio = sourceLength > 1e-5f && actorLength > 1e-5f ? Math.Clamp(actorLength/sourceLength,.2f,5f) : 1f;
                var delta = Quaternion.Normalize(node.Rest.Rotation * Quaternion.Inverse(source.Rotation));
                if (Vector3.DistanceSquared(source.Translation,node.Rest.Translation)<1e-9f &&
                    MathF.Abs(Quaternion.Dot(source.Rotation,node.Rest.Rotation))>.99999f &&
                    Vector3.DistanceSquared(source.Scale,node.Rest.Scale)<1e-9f)
                    { ratio=1f;delta=Quaternion.Identity; }
                var parentWorld = node.Parent >= 0 ? worlds[node.Parent] : Matrix4x4.Identity;
                var basis = Matrix4x4.CreateScale(ratio) * Matrix4x4.CreateFromQuaternion(delta) * parentWorld;
                basis.Translation = Vector3.Zero;
                studioBones.Add(new StudioBone(node.Name, node.Parent >= 0 ? _nodes[node.Parent].Name : null,
                    worlds[i].Translation, worlds[i], basis));
            }
        }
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

    public static AnimatedPreviewModel Read(byte[] glb, int firstPartIndex = 0, PreviewNativeVisibility? visibility = null)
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
            int component = a.GetProperty("componentType").GetInt32();
            int components = a.GetProperty("type").GetString() switch { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, "MAT4" => 16, _ => throw new InvalidDataException("Unsupported GLB accessor.") };
            int Bytes(int c) => c switch { 5120 or 5121 => 1, 5122 or 5123 => 2, 5125 or 5126 => 4, _ => throw new InvalidDataException("Unsupported GLB component.") };
            int bytes = Bytes(component);
            int count = a.GetProperty("count").GetInt32();
            if (count < 0 || count > 10_000_000) throw new InvalidDataException("Invalid model accessor count.");
            bool normalize = a.TryGetProperty("normalized", out var normalized) && normalized.GetBoolean();
            var result = Enumerable.Range(0,count).Select(_ => new float[components]).ToArray();
            (int Offset,int Stride) Layout(int index, int localOffset, int width, int rows, bool strideAllowed)
            {
                var view = root.GetProperty("bufferViews")[index];
                var stride = strideAllowed && view.TryGetProperty("byteStride", out var st) ? st.GetInt32() : width;
                var offset = checked(binStart + Int(view, "byteOffset") + localOffset);
                var needed = (long)Math.Max(0,rows-1) * stride + width;
                if (stride < width || localOffset < 0 || offset < binStart ||
                    (rows > 0 && (needed + localOffset > view.GetProperty("byteLength").GetInt32() || offset + needed > glb.Length)))
                    throw new InvalidDataException("Invalid model accessor range.");
                return (offset,stride);
            }
            float Value(int offset)
            {
                var span = glb.AsSpan(offset,bytes);
                float x = component switch
                {
                    5120 => unchecked((sbyte)span[0]), 5121 => span[0],
                    5122 => BinaryPrimitives.ReadInt16LittleEndian(span), 5123 => BinaryPrimitives.ReadUInt16LittleEndian(span),
                    5125 => BinaryPrimitives.ReadUInt32LittleEndian(span), 5126 => BinaryPrimitives.ReadSingleLittleEndian(span), _ => 0
                };
                if (normalize) x = component switch { 5120 => Math.Max(-1f, x / 127), 5121 => x / 255, 5122 => Math.Max(-1f, x / 32767), 5123 => x / 65535, _ => x };
                return x;
            }
            void CopyRow(int row, int offset)
            {
                for (int c = 0; c < components; c++) result[row][c] = Value(offset+c*bytes);
            }
            if (a.TryGetProperty("bufferView", out var vi))
            {
                var (offset,stride) = Layout(vi.GetInt32(),Int(a,"byteOffset"),bytes*components,count,true);
                for (int row=0;row<count;row++) CopyRow(row,offset+row*stride);
            }
            else if (!a.TryGetProperty("sparse",out _)) throw new InvalidDataException("Missing model accessor buffer.");
            if (a.TryGetProperty("sparse",out var sparse))
            {
                var n=sparse.GetProperty("count").GetInt32();
                if (n<0 || n>count) throw new InvalidDataException("Invalid sparse model accessor count.");
                var ids=sparse.GetProperty("indices");var vals=sparse.GetProperty("values");
                var ct=ids.GetProperty("componentType").GetInt32();
                if (ct is not (5121 or 5123 or 5125)) throw new InvalidDataException("Invalid sparse model index format.");
                var (io,isr)=Layout(ids.GetProperty("bufferView").GetInt32(),Int(ids,"byteOffset"),Bytes(ct),n,false);
                var (vo,vsr)=Layout(vals.GetProperty("bufferView").GetInt32(),Int(vals,"byteOffset"),bytes*components,n,false);
                int last=-1;
                for(int i=0;i<n;i++)
                {
                    int o=io+i*isr;
                    var id=ct switch {5121 => glb[o],5123 => BinaryPrimitives.ReadUInt16LittleEndian(glb.AsSpan(o)),_ => checked((int)BinaryPrimitives.ReadUInt32LittleEndian(glb.AsSpan(o)))};
                    if (id<=last || id>=count) throw new InvalidDataException("Invalid sparse model accessor index.");
                    CopyRow(id,vo+i*vsr);last=id;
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
            var mesh = meshes[mi.GetInt32()];
            if (visibility is not null && node.TryGetProperty("extras", out var nodeExtras) && nodeExtras.ValueKind == JsonValueKind.Object)
            {
                // Penumbra writes the exact MDL mesh-part attribute names as node extras.
                // A disabled required bit is hidden by the native renderer as well.
                var required = nodeExtras.EnumerateObject().Where(x=>x.Value.ValueKind == JsonValueKind.True).Select(x=>x.Name);
                if (!visibility.IsVisible(required)) continue;
            }
            int[] joints = []; Matrix4x4[] ibm = [];
            if (node.TryGetProperty("skin", out var si))
            {
                var skin = root.GetProperty("skins")[si.GetInt32()];
                joints = skin.GetProperty("joints").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                ibm = skin.TryGetProperty("inverseBindMatrices", out var ib)
                    ? Read(ib.GetInt32()).Select(Matrix).ToArray() : Enumerable.Repeat(Matrix4x4.Identity, joints.Length).ToArray();
                if (ibm.Length != joints.Length || joints.Any(j => j < 0 || j >= rig.Length)) throw new InvalidDataException("Invalid skin joints.");
            }
            foreach (var primitive in mesh.GetProperty("primitives").EnumerateArray())
            {
                if (primitive.TryGetProperty("mode", out var mode) && mode.GetInt32() != 4) continue;
                var attrs = primitive.GetProperty("attributes");
                var pos = Read(attrs.GetProperty("POSITION").GetInt32()).Select(V3).ToArray();
                if (pos.Length == 0) continue;
                var hasNormal = attrs.TryGetProperty("NORMAL", out var ni);
                var normals = hasNormal ? Read(ni.GetInt32()).Select(V3).ToArray() : new Vector3[pos.Length];
                var hasUv = attrs.TryGetProperty("TEXCOORD_0", out var ui);
                var uv = hasUv ? Read(ui.GetInt32()).Select(x => new Vector2(x[0], x[1])).ToArray() : new Vector2[pos.Length];
                // Native enabled shape keys substitute vertices. Penumbra exports their
                // exact sparse deltas; use an authored replacement, never an additive
                // blend of two alternative native vertex substitutions.
                if (visibility is not null && mesh.TryGetProperty("extras",out var extras) &&
                    extras.TryGetProperty("targetNames",out var shapeNames) && shapeNames.ValueKind==JsonValueKind.Array &&
                    primitive.TryGetProperty("targets",out var targets) && targets.GetArrayLength()==shapeNames.GetArrayLength())
                {
                    var basePos=(Vector3[])pos.Clone();var baseNormals=(Vector3[])normals.Clone();var baseUv=(Vector2[])uv.Clone();
                    var active=Enumerable.Range(0,targets.GetArrayLength()).Select(i=>(i,visibility.ShapeIndex(shapeNames[i].GetString()??"")))
                        .Where(x=>x.Item2>=0).OrderBy(x=>x.Item2);
                    foreach(var (shape,_) in active)
                    {
                        var t=targets[shape];
                        float[][]? Delta(string kind,int width)
                        {
                            if (!t.TryGetProperty(kind,out var acc)) return null;
                            var deltaRows=Read(acc.GetInt32());
                            if (deltaRows.Length!=pos.Length || deltaRows.Any(d=>d.Length!=width)) throw new InvalidDataException("Invalid native preview shape.");
                            return deltaRows;
                        }
                        var pd=Delta("POSITION",3);var nd=hasNormal?Delta("NORMAL",3):null;var td=hasUv?Delta("TEXCOORD_0",2):null;
                        for(int k=0;k<pos.Length;k++)
                        {
                            if(pd?[k].Any(v=>v!=0)!=true && nd?[k].Any(v=>v!=0)!=true && td?[k].Any(v=>v!=0)!=true)continue;
                            pos[k]=basePos[k]+(pd is null?Vector3.Zero:V3(pd[k]));
                            if(hasNormal)normals[k]=baseNormals[k]+(nd is null?Vector3.Zero:V3(nd[k]));
                            if(hasUv)uv[k]=baseUv[k]+(td is null?Vector2.Zero:new Vector2(td[k][0],td[k][1]));
                        }
                    }
                }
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
