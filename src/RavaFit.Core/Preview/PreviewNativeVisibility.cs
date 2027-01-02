namespace RavaFit.Core.Preview;

/// <summary>Attribute and shape masks copied from one live native model instance.
/// Unknown attributes do not prove that a native mesh is invisible.</summary>
public sealed record PreviewNativeVisibility(IReadOnlyDictionary<string, int> Attributes, uint Mask,
    IReadOnlyDictionary<string, int> Shapes, uint ShapeMask)
{
    public bool IsVisible(IEnumerable<string> required)
    {
        foreach(var name in required)
            if(Attributes.TryGetValue(name,out var index) && index is >=0 and <32 && (Mask & (1u<<index))==0)
                return false;
        return true;
    }
    public int ShapeIndex(string name) => Shapes.TryGetValue(name,out var index) && index is >=0 and <32 &&
        (ShapeMask & (1u<<index))!=0 ? index : -1;

    // Penumbra prefixes collection-specific handles with |metadata|path.
    // Strip only that structure: never match unrelated paths by basename.
    public static string HandlePath(string path)
    {
        if(path.StartsWith('|'))
        {
            var split=path.IndexOf('|',1);
            if(split>=0)path=path[(split+1)..];
        }
        return path.TrimEnd('\0');
    }
    public static string Identity(string path) => HandlePath(path).Replace('\\','/').ToLowerInvariant();
}
