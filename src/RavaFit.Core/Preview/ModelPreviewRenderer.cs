using System.Numerics;

namespace RavaFit.Core.Preview;

public sealed record PreviewMesh(int PartIndex, Vector3[] Positions, Vector3[] Normals, Vector2[] Uv,
    int[] Indices, bool HasNormals, bool HasUv);
public enum PreviewMode { Materials, Shaded, Solid, Wireframe }
public sealed record PreviewCamera(Vector3 Centre, float Radius, float Yaw, float Pitch, float Zoom, Vector2 Pan);
public sealed record PreviewFrame(int Width, int Height, byte[] Bgra);

/// <summary>
/// Standalone, orthographic rest-pose renderer. Uses exact LOD0 topology and authored
/// UVs/normals, interpolated per pixel, with depth testing. This is a material-aware
/// preview, not an implementation of every FFXIV shader or live dye/lighting state.
/// </summary>
public static class ModelPreviewRenderer
{
    private static readonly Vector3 KeyLight = Vector3.Normalize(new(-0.38f, 0.58f, 0.85f));
    private static readonly Vector3 FillLight = Vector3.Normalize(new(0.8f, 0.05f, -0.35f));
    private static readonly Vector3 HalfLight = Vector3.Normalize(KeyLight + Vector3.UnitZ);

    private readonly record struct Vertex(Vector3 Camera, Vector3 Normal, Vector2 Uv);
    private readonly record struct Triangle(Vertex A, Vertex B, Vertex C, int PartIndex, PreviewMaterial? Material,
        bool HasUv, bool HasNormals, bool Dim, bool Selected, bool Hovered)
    {
        public float SortDepth => (A.Camera.Z + B.Camera.Z + C.Camera.Z) / 3f;
    }

    public static PreviewFrame Render(IReadOnlyList<PreviewMesh> meshes,
        IReadOnlyDictionary<int, PreviewMaterial> materials, PreviewCamera camera, PreviewMode mode,
        IReadOnlySet<int> selected, int hovered, bool dimOthers, bool onlySelected, int width, int height,
        CancellationToken cancellationToken = default)
    {
        if (width <= 0 || height <= 0 || width > 2048 || height > 2048) throw new ArgumentOutOfRangeException(nameof(width));
        var pixels = new byte[checked(width * height * 4)];
        var depths = new float[width * height];
        Array.Fill(depths, float.NegativeInfinity);
        var highlights = new byte[depths.Length];
        for (var y = 0; y < height; y++)
        {
            // Unobtrusive neutral studio background.
            var shade = (byte)(19 + 8 * (1f - Math.Abs(2f * y / height - 1f)));
            for (var x = 0; x < width; x++)
            {
                var offset = 4 * (y * width + x);
                pixels[offset] = (byte)(shade + 5); pixels[offset + 1] = shade; pixels[offset + 2] = shade; pixels[offset + 3] = 255;
            }
        }

        var rotation = Matrix4x4.CreateRotationY(camera.Yaw) * Matrix4x4.CreateRotationX(camera.Pitch);
        var screenCentre = new Vector2(width * .5f, height * .5f) + camera.Pan;
        var scale = MathF.Min(width, height) * .43f * camera.Zoom / Math.Max(camera.Radius, .0001f);
        var alpha = new List<Triangle>();
        foreach (var mesh in meshes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var isSelected = selected.Contains(mesh.PartIndex);
            var isHovered = hovered == mesh.PartIndex;
            if (onlySelected && !isSelected && !isHovered) continue;
            var dim = dimOthers && !isSelected && !isHovered;
            materials.TryGetValue(mesh.PartIndex, out var material);
            // Do not render auxiliary-only shadow / occlusion geometry as an
            // opaque mannequin in the material preview. Solid/Wireframe remain
            // useful for inspecting all authored model geometry.
            if (mode == PreviewMode.Materials && material?.AuxiliaryRenderPass == true) continue;
            // Translucent geometry is resolved against the opaque depth buffer;
            // transparent triangles are blended back-to-front in the second pass.
            var translucent = dim || (mode == PreviewMode.Materials && mesh.HasUv &&
                material?.Blended == true);
            var vertices = new Vertex[mesh.Positions.Length];
            for (var i = 0; i < vertices.Length; i++)
            {
                var p = Vector3.Transform(mesh.Positions[i] - camera.Centre, rotation);
                var n = mesh.HasNormals && i < mesh.Normals.Length ? Vector3.TransformNormal(mesh.Normals[i], rotation) : Vector3.Zero;
                vertices[i] = new(p, n, mesh.HasUv && i < mesh.Uv.Length ? mesh.Uv[i] : Vector2.Zero);
            }
            for (var i = 0; i + 2 < mesh.Indices.Length; i += 3)
            {
                if ((i & 1023) == 0) cancellationToken.ThrowIfCancellationRequested();
                var a = mesh.Indices[i]; var b = mesh.Indices[i + 1]; var c = mesh.Indices[i + 2];
                if ((uint)a >= vertices.Length || (uint)b >= vertices.Length || (uint)c >= vertices.Length || a == b || a == c || b == c) continue;
                var triangle = new Triangle(vertices[a], vertices[b], vertices[c], mesh.PartIndex, material,
                    mesh.HasUv, mesh.HasNormals, dim, isSelected, isHovered);
                if (translucent) alpha.Add(triangle);
                else DrawTriangle(triangle, true);
            }
        }
        foreach (var triangle in alpha.OrderBy(t => t.SortDepth))
        {
            cancellationToken.ThrowIfCancellationRequested();
            DrawTriangle(triangle, false);
        }

        // Silhouette highlighting follows the winning visible pixels rather than
        // outlining every triangle (which used to hide the material itself).
        for (var y = 1; y < height - 1; y++)
        for (var x = 1; x < width - 1; x++)
        {
            var p = y * width + x;
            var flag = highlights[p];
            if (flag == 0 || (highlights[p - 1] == flag && highlights[p + 1] == flag &&
                             highlights[p - width] == flag && highlights[p + width] == flag)) continue;
            var k = p * 4;
            pixels[k] = flag == 2 ? (byte)95 : (byte)255;
            pixels[k + 1] = flag == 2 ? (byte)212 : (byte)190;
            pixels[k + 2] = flag == 2 ? (byte)255 : (byte)115;
        }
        return new(width, height, pixels);

        void DrawTriangle(Triangle tri, bool writeDepth)
        {
            Vector2 Screen(Vertex v) => screenCentre + new Vector2(v.Camera.X * scale, -v.Camera.Y * scale);
            var a = Screen(tri.A); var b = Screen(tri.B); var c = Screen(tri.C);
            var area = Cross(b - a, c - a);
            if (!float.IsFinite(area) || MathF.Abs(area) < 1e-7f) return;
            var x0 = (int)Math.Clamp(MathF.Floor(MathF.Min(a.X, MathF.Min(b.X, c.X))), 0, width - 1);
            var x1 = (int)Math.Clamp(MathF.Ceiling(MathF.Max(a.X, MathF.Max(b.X, c.X))), 0, width - 1);
            var y0 = (int)Math.Clamp(MathF.Floor(MathF.Min(a.Y, MathF.Min(b.Y, c.Y))), 0, height - 1);
            var y1 = (int)Math.Clamp(MathF.Ceiling(MathF.Max(a.Y, MathF.Max(b.Y, c.Y))), 0, height - 1);
            if (x0 > x1 || y0 > y1) return;
            var edge1 = tri.B.Camera - tri.A.Camera; var edge2 = tri.C.Camera - tri.A.Camera;
            var fallback = Unit(Vector3.Cross(edge1, edge2));
            var uv1 = tri.B.Uv - tri.A.Uv; var uv2 = tri.C.Uv - tri.A.Uv;
            var uvArea = Cross(uv1, uv2);
            var tangent = Vector3.Zero; var bitangent = Vector3.Zero;
            var hasTangent = tri.HasUv && MathF.Abs(uvArea) > 1e-9f;
            if (hasTangent)
            {
                tangent = Unit((edge1 * uv2.Y - edge2 * uv1.Y) / uvArea);
                bitangent = Unit((edge2 * uv1.X - edge1 * uv2.X) / uvArea);
            }
            var invArea = 1f / area;
            var edgeA = Math.Max(1f, (c - b).Length()) * MathF.Abs(invArea);
            var edgeB = Math.Max(1f, (a - c).Length()) * MathF.Abs(invArea);
            var edgeC = Math.Max(1f, (b - a).Length()) * MathF.Abs(invArea);
            var m = mode == PreviewMode.Materials && tri.HasUv ? tri.Material : null;
            var diffuseMap = m?.Get(PreviewSampler.Diffuse);
            var normalMap = m?.Get(PreviewSampler.Normal);
            var maskMap = m?.Get(PreviewSampler.Mask);
            var specularMap = m?.Get(PreviewSampler.Specular);
            for (var y = y0; y <= y1; y++)
            for (var x = x0; x <= x1; x++)
            {
                var q = new Vector2(x + .5f, y + .5f);
                var wa = Cross(b - q, c - q) * invArea;
                var wb = Cross(c - q, a - q) * invArea;
                var wc = 1f - wa - wb;
                if (wa < -1e-5f || wb < -1e-5f || wc < -1e-5f) continue;
                var depth = wa * tri.A.Camera.Z + wb * tri.B.Camera.Z + wc * tri.C.Camera.Z;
                var p = y * width + x;
                if (!float.IsFinite(depth) || depth < depths[p]) continue;
                var n = tri.HasNormals ? Unit(wa * tri.A.Normal + wb * tri.B.Normal + wc * tri.C.Normal, fallback) : fallback;
                if (n.Z < 0) n = -n; // two-sided preview, light the visible side
                var uv = wa * tri.A.Uv + wb * tri.B.Uv + wc * tri.C.Uv;
                var normalTex = normalMap?.Sample(uv, true, m!.FlagsFor(PreviewSampler.Normal)) ?? new Vector4(.5f, .5f, 1f, 1f);
                if (normalMap is not null && hasTangent)
                {
                    var t = Unit(tangent - n * Vector3.Dot(tangent, n), tangent);
                    var bn = Unit(bitangent - n * Vector3.Dot(bitangent, n) - t * Vector3.Dot(bitangent, t), bitangent);
                    var nx = normalTex.X * 2 - 1; var ny = normalTex.Y * 2 - 1;
                    n = Unit(t * nx + bn * ny + n * MathF.Sqrt(Math.Max(0, 1 - nx * nx - ny * ny)), n);
                }
                var color = new Vector3(.50f, .52f, .57f);
                var opacity = tri.Dim ? .25f : 1f;
                if (mode == PreviewMode.Materials && m?.Definition is { } materialDefinition && m.IsResolved)
                {
                    var baseColor = diffuseMap?.Sample(uv, true, m.FlagsFor(PreviewSampler.Diffuse)) ?? Vector4.One;
                    var row = m.ColorAt(uv, normalTex);
                    // Color table is linear, diffuse is stored in sRGB.
                    var mapColor = new Vector3(baseColor.X * baseColor.X, baseColor.Y * baseColor.Y, baseColor.Z * baseColor.Z);
                    color = row.Diffuse * mapColor;
                    var mask = maskMap?.Sample(uv, true, m.FlagsFor(PreviewSampler.Mask)) ?? Vector4.One;
                    if (m.Appearance is { } appearance)
                    {
                        // Native skin normal B encodes colour influence, not opacity.
                        // Hair normal B is blend between primary/highlight; mask A is colouring intensity.
                        if (m.Skin) color *= Vector3.Lerp(Vector3.One, appearance.Skin, normalMap is not null ? normalTex.Z : 1f);
                        else if (m.Hair) color = Vector3.Lerp(appearance.Hair, appearance.HairHighlight, normalTex.Z) * (mask.W*mask.W);
                    }
                    var spec = specularMap?.Sample(uv, true, m.FlagsFor(PreviewSampler.Specular)) ?? Vector4.One;
                    var specular = MathF.Pow(Math.Max(0f, Vector3.Dot(n, HalfLight)), 5f + 30f * (1f - mask.Y)) * .22f * mask.X;
                    color = color * Lighting(n) * (.55f + .45f * mask.Z) + row.Specular * new Vector3(spec.X, spec.Y, spec.Z) * specular + row.Emissive;
                    color = new Vector3(MathF.Sqrt(Math.Max(color.X, 0)), MathF.Sqrt(Math.Max(color.Y, 0)), MathF.Sqrt(Math.Max(color.Z, 0)));
                    // Character shaders use normal B as cutout opacity (not
                    // material flag bit 0, which controls backface culling).
                    // Glass/tattoo shaders are blended; skin's normal B instead
                    // carries skin-color influence and must never be used as alpha.
                    var alphaValue = m.Opacity(normalTex,baseColor);
                    if ((m.NormalBlueCutout || m.HairCutout || m.FaceSkin) && alphaValue < .5f) continue;
                    if (m.Blended) opacity *= alphaValue;
                    if (opacity < .025f) continue;
                }
                else if (mode is PreviewMode.Materials or PreviewMode.Shaded)
                    color *= Lighting(n);
                else if (mode == PreviewMode.Wireframe)
                {
                    // Hidden-line rendering: triangle interiors still write depth.
                    var edge = Math.Min(wa / edgeA, Math.Min(wb / edgeB, wc / edgeC));
                    color = edge < .8f ? new(.72f, .75f, .82f) : new(.08f, .08f, .10f);
                }
                var k = p * 4;
                pixels[k] = Channel(color.Z, pixels[k], opacity); pixels[k + 1] = Channel(color.Y, pixels[k + 1], opacity);
                pixels[k + 2] = Channel(color.X, pixels[k + 2], opacity);
                if (writeDepth) depths[p] = depth;
                if (!tri.Dim) highlights[p] = tri.Selected ? (byte)1 : tri.Hovered ? (byte)2 : (byte)0;
            }
        }
    }

    private static float Lighting(Vector3 normal) => .32f + .64f * Math.Max(0, Vector3.Dot(normal, KeyLight)) +
        .12f * Math.Max(0, Vector3.Dot(normal, FillLight));
    private static byte Channel(float value, byte background, float alpha) =>
        (byte)Math.Clamp((int)(Math.Clamp(value, 0, 1) * 255f * alpha + background * (1 - alpha) + .5f), 0, 255);
    private static Vector3 Unit(Vector3 value, Vector3 fallback = default) =>
        value.LengthSquared() > 1e-12f && float.IsFinite(value.LengthSquared()) ? Vector3.Normalize(value) :
        fallback.LengthSquared() > 1e-12f ? fallback : Vector3.UnitZ;
    private static float Cross(Vector2 a, Vector2 b) => a.X * b.Y - a.Y * b.X;
}
