using System.Buffers.Binary;
using System.Numerics;
using System.Text;

namespace RavaFit.Core.Preview;

public enum PreviewSampler { Diffuse, Normal, Mask, Specular, Index }

public readonly record struct PreviewColorRow(Vector3 Diffuse, Vector3 Specular, Vector3 Emissive);
public sealed record PreviewMaterialFile(string Shader, IReadOnlyDictionary<PreviewSampler, string> Samplers,
    IReadOnlyList<PreviewColorRow> Colors, uint Flags, bool ModernColors,
    IReadOnlyDictionary<PreviewSampler, uint>? SamplerFlags = null, IReadOnlyDictionary<uint,uint>? ShaderKeys = null)
{
    /// <summary>Reads the real MTRL string table, texture offsets, sampler IDs and supported color rows.</summary>
    public static PreviewMaterialFile Parse(byte[] data)
    {
        // 16-byte MTRL header. The dataset may contain a color table and dye table;
        // only the color table is needed for an undyed standalone rest-pose preview.
        ushort U16(int offset) => BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(offset, 2));
        uint U32(int offset) => BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(offset, 4));
        if (data.Length < 16) throw new InvalidDataException("Truncated MTRL header.");
        var dataSize = U16(6);
        var stringSize = U16(8);
        var shaderOffset = U16(10);
        var textureCount = data[12];
        var stringStart = checked(16 + 4 * (textureCount + data[13] + data[14]));
        var extraStart = checked(stringStart + stringSize);
        var datasetStart = checked(extraStart + data[15]);
        var shaderStart = checked(datasetStart + dataSize);
        if (shaderStart > data.Length - 12) throw new InvalidDataException("Truncated MTRL data.");
        string ReadString(int offset)
        {
            if (offset >= stringSize) throw new InvalidDataException("Invalid MTRL string offset.");
            var bytes = data.AsSpan(stringStart + offset, stringSize - offset);
            var end = bytes.IndexOf((byte)0);
            if (end < 0) throw new InvalidDataException("Unterminated MTRL string.");
            return Encoding.UTF8.GetString(bytes[..end]);
        }
        var textures = new string[textureCount];
        for (var i = 0; i < textureCount; i++) textures[i] = ReadString(U16(16 + 4 * i));
        var shaderKeyCount=U16(shaderStart+2);
        var samplerStart = checked(shaderStart + 12 + 8 * (shaderKeyCount + U16(shaderStart + 4)));
        var samplerCount = U16(shaderStart + 6);
        if (samplerStart > data.Length - 12 * samplerCount) throw new InvalidDataException("Truncated MTRL samplers.");
        var samplers = new Dictionary<PreviewSampler, string>();
        var flags = new Dictionary<PreviewSampler, uint>();
        for (var i = 0; i < samplerCount; i++)
        {
            var offset = samplerStart + i * 12;
            PreviewSampler? role = U32(offset) switch
            {
                0x115306BE => PreviewSampler.Diffuse,
                0x0C5EC1F1 => PreviewSampler.Normal,
                0x8A4E82B6 => PreviewSampler.Mask,
                0x2B99E025 => PreviewSampler.Specular,
                0x565F8FD8 => PreviewSampler.Index,
                _ => null,
            };
            var index = data[offset + 8];
            if (role.HasValue && index < textures.Length && samplers.TryAdd(role.Value, textures[index]))
                flags[role.Value] = U32(offset + 4);
        }
        // Recognized sampler IDs are authoritative; filename suffixes only fill a
        // missing role for older/custom shaders, never promote normal/mask to diffuse.
        foreach (var texture in textures)
        {
            var name = Path.GetFileNameWithoutExtension(texture).ToLowerInvariant();
            PreviewSampler? role = name switch
            {
                _ when name.EndsWith("_base") || name.EndsWith("_d") || name.EndsWith("_diffuse") || name.EndsWith("_c") => PreviewSampler.Diffuse,
                _ when name.EndsWith("_norm") || name.EndsWith("_n") || name.EndsWith("_normal") => PreviewSampler.Normal,
                _ when name.EndsWith("_mask") || name.EndsWith("_m") || name.EndsWith("_mult") => PreviewSampler.Mask,
                _ when name.EndsWith("_s") || name.EndsWith("_spec") => PreviewSampler.Specular,
                _ when name.EndsWith("_id") => PreviewSampler.Index,
                _ => null,
            };
            if (role.HasValue) samplers.TryAdd(role.Value, texture);
        }
        // Legacy table is 16 rows × 16 half-floats; Dawntrail is 32 × 32.
        // Read only known layouts (table flags and dataset bounds), not arbitrary
        // shader values posing as color rows. Unknown layouts are left unresolved.
        var tableFlags = data[15] >= 2 ? U16(extraStart) : (ushort)0;
        // In Dawntrail files the upper byte stores log2(width)/log2(height).
        // 0x053c is a real DT flag word (dimensions 8×32 half4 texels).
        var modern = (tableFlags & 0x0FF0) == 0x0530 && dataSize >= 2048;
        var legacy = !modern && dataSize >= 512 && dataSize < 2048 && ((tableFlags >> 4) & 0xFF) is 0 or 0x42;
        var rows = new List<PreviewColorRow>();
        if (modern || legacy)
        {
            var stride = modern ? 64 : 32;
            var count = modern ? 32 : 16;
            float Component(int offset)
            {
                var number = (float)BitConverter.UInt16BitsToHalf(U16(offset));
                return float.IsFinite(number) ? Math.Clamp(number, 0f, 8f) : 0;
            }
            Vector3 Color(int offset) => new(Component(offset), Component(offset + 2), Component(offset + 4));
            for (var row = 0; row < count; row++)
            {
                var offset = datasetStart + row * stride;
                rows.Add(new(Color(offset), Color(offset + 8), Color(offset + 16)));
            }
        }
        var shaderKeys=new Dictionary<uint,uint>();
        for(int i=0;i<shaderKeyCount;i++)shaderKeys.TryAdd(U32(shaderStart+12+i*8),U32(shaderStart+16+i*8));
        return new(ReadString(shaderOffset), samplers, rows, U32(shaderStart + 8), modern, flags, shaderKeys);
    }
}

public sealed record PreviewTexture(int Width, int Height, byte[] Bgra)
{
    private static int Address(int index, int size, uint mode)
    {
        if (mode >= 2) return Math.Clamp(index, 0, size - 1); // clamp/border approximation
        var period = mode == 1 ? size * 2 : size;
        var value = (index % period + period) % period;
        return mode == 1 && value >= size ? period - 1 - value : value;
    }
    private int Offset(int x, int y, uint u, uint v) => (Address(y, Height, v) * Width + Address(x, Width, u)) * 4;
    private Vector4 Pixel(int offset) => new(Bgra[offset + 2] / 255f, Bgra[offset + 1] / 255f, Bgra[offset] / 255f, Bgra[offset + 3] / 255f);

    public Vector4 Sample(Vector2 uv, bool linear = true, uint samplerFlags = 0)
    {
        if (!float.IsFinite(uv.X) || !float.IsFinite(uv.Y)) return Vector4.One;
        // Native sampler mode bits are independently authored for U and V.
        uint u = samplerFlags & 3, v = (samplerFlags >> 2) & 3;
        float Coordinate(float value, uint mode) => mode >= 2 ? Math.Clamp(value, 0, 1) :
            mode == 1 ? value - 2f * MathF.Floor(value * .5f) : value - MathF.Floor(value);
        var x = Coordinate(uv.X, u) * Width - 0.5f;
        var y = Coordinate(uv.Y, v) * Height - 0.5f;
        if (!linear) return Pixel(Offset((int)MathF.Floor(x + 0.5f), (int)MathF.Floor(y + 0.5f), u, v));
        var ix = (int)MathF.Floor(x);
        var iy = (int)MathF.Floor(y);
        return Vector4.Lerp(Vector4.Lerp(Pixel(Offset(ix, iy, u, v)), Pixel(Offset(ix + 1, iy, u, v)), x - ix),
            Vector4.Lerp(Pixel(Offset(ix, iy + 1, u, v)), Pixel(Offset(ix + 1, iy + 1, u, v)), x - ix), y - iy);
    }
}

/// <summary>Live actor shader colours in linear RGB (copied, never writable game state).</summary>
public sealed record PreviewAppearance(Vector3 Skin, Vector3 Hair, Vector3 HairHighlight);

/// <summary>Exact paths copied from a loaded renderer material; no inactive option lookup.</summary>
public sealed record PreviewNativeMaterial(string Path, string? Shader, IReadOnlyDictionary<string,string> Textures);

public sealed record PreviewMaterial(string Name, PreviewMaterialFile? Definition,
    IReadOnlyDictionary<PreviewSampler, PreviewTexture> Textures, string? Warning = null, PreviewAppearance? Appearance = null, string? NativeShader = null)
{
    public PreviewTexture? Get(PreviewSampler kind) => Textures.TryGetValue(kind, out var value) ? value : null;

    public uint FlagsFor(PreviewSampler kind) => Definition?.SamplerFlags is { } flags && flags.TryGetValue(kind, out var value) ? value : 0;
    // These are non-colour render passes, not skin or garment geometry. A proxy
    // material must never be presented as an opaque grey surface in the actor studio.
    public bool AuxiliaryRenderPass => IsAuxiliaryShader(NativeShader ?? Definition?.Shader);
    public static bool IsAuxiliaryShader(string? shader) => shader is not null &&
        Path.GetFileName(shader.Replace('\\','/')).ToLowerInvariant() is "characterocclusion.shpk" or "directionalshadow.shpk";
    public bool NormalBlueCutout => Definition?.Shader.ToLowerInvariant() is "character.shpk" or "characterlegacy.shpk";
    public bool Hair => Definition?.Shader.Equals("hair.shpk",StringComparison.OrdinalIgnoreCase)==true;
    public bool Skin => Definition?.Shader.Equals("skin.shpk",StringComparison.OrdinalIgnoreCase)==true;
    public bool FaceSkin => Skin && (Definition!.ShaderKeys?.TryGetValue(0x380CAED0u,out var type)!=true || type==0xF5673524u);
    public bool FaceHair => Hair && Definition!.ShaderKeys?.TryGetValue(0x24826489u,out var type)==true && type==0x6E5B8F10u;
    public bool Blended => Definition?.Shader.ToLowerInvariant() is "characterglass.shpk" or "charactertattoo.shpk" || FaceHair;
    public bool HairCutout => Hair && !FaceHair;
    public float Opacity(Vector4 normal, Vector4 diffuse) => Hair || Definition?.Shader.Equals("charactertattoo.shpk",StringComparison.OrdinalIgnoreCase)==true
        ? (Get(PreviewSampler.Normal) is not null ? normal.W:diffuse.W) : FaceSkin ? diffuse.W :
          Get(PreviewSampler.Normal) is not null ? normal.Z:diffuse.W;
    public bool IsResolved => Definition is not null &&
        (Get(PreviewSampler.Diffuse) is not null || (Hair && Get(PreviewSampler.Normal) is not null) || (Definition.Colors.Count > 0 &&
         Get(Definition.ModernColors ? PreviewSampler.Index : PreviewSampler.Normal) is not null));

    public PreviewColorRow ColorAt(Vector2 uv, Vector4 normal)
    {
        if (Definition is null || Definition.Colors.Count == 0)
            return new(Vector3.One, new(.12f), Vector3.Zero);
        var rows = Definition.Colors;
        if (Definition.ModernColors && Get(PreviewSampler.Index) is { } index)
        {
            // DT index textures store one of 16 row pairs in R; G=white selects
            // the first row (A), G=black the second (B).
            var value = index.Sample(uv, false, FlagsFor(PreviewSampler.Index));
            var pair = Math.Clamp((int)MathF.Round(value.X * 15f), 0, 15) * 2;
            var a = rows[Math.Min(pair, rows.Count - 1)];
            var b = rows[Math.Min(pair + 1, rows.Count - 1)];
            return new(Vector3.Lerp(b.Diffuse, a.Diffuse, value.Y), Vector3.Lerp(b.Specular, a.Specular, value.Y),
                Vector3.Lerp(b.Emissive, a.Emissive, value.Y));
        }
        if (!Definition.ModernColors && Get(PreviewSampler.Normal) is not null)
        {
            // Older character shaders store the colorset row in normal alpha.
            var row = Math.Clamp(normal.W * 15f, 0f, rows.Count - 1f);
            var low = (int)row;
            var a = rows[low]; var b = rows[Math.Min(low + 1, rows.Count - 1)];
            return new(Vector3.Lerp(a.Diffuse, b.Diffuse, row - low), Vector3.Lerp(a.Specular, b.Specular, row - low),
                Vector3.Lerp(a.Emissive, b.Emissive, row - low));
        }
        // No valid row selector: do not misrepresent arbitrary table row zero.
        return new(Vector3.One, new(.12f), Vector3.Zero);
    }
}
