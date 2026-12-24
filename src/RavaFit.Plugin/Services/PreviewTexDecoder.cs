using Lumina.Data;
using Lumina.Data.Files;
using Lumina.Data.Parsing.Tex.Buffers;
using RavaFit.Core.Preview;

namespace RavaFit.Services;

/// <summary>Decode an FFXIV .tex with Lumina, not the generic image-file loader.</summary>
internal static class PreviewTexDecoder
{
    public static PreviewTexture Decode(byte[] bytes)
    {
        using var reader = new LuminaBinaryReader(bytes);
        var header = reader.ReadStructure<TexFile.TexHeader>();
        var width = (int)header.Width;
        var height = (int)header.Height;
        if (width <= 0 || height <= 0) throw new InvalidDataException("Invalid texture dimensions.");
        if ((header.Type & TexFile.Attribute.TextureTypeMask) != TexFile.Attribute.TextureType2D)
            throw new NotSupportedException("Material preview currently supports 2D textures.");
        var mip = 0;
        while ((width > 2048 || height > 2048) && mip + 1 < header.MipCount)
        {
            width = Math.Max(1, width / 2);
            height = Math.Max(1, height / 2);
            mip++;
        }
        if (width > 4096 || height > 4096) throw new InvalidDataException("Texture lacks a suitable preview mip.");
        var buffer = TextureBuffer.FromStream(header, reader);
        var bgra = buffer.Filter(mip: mip, z: 0, format: TexFile.TextureFormat.B8G8R8A8).RawData;
        if (bgra.Length < checked(width * height * 4)) throw new InvalidDataException("Decoded texture was truncated.");
        return new PreviewTexture(width, height, bgra);
    }
}
