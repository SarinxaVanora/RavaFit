using RavaFit.Core.Models;

namespace RavaFit.Core.Conversion;

public static class AccessorySourceSelection
{
    /// <summary>
    /// Bodyless geometry cannot establish an exact body variant independently.
    /// Prefer the selected outfit region unless the user chose a separate
    /// reference or the source contains independently authored body geometry.
    /// </summary>
    public static BodyVariantInfo? Resolve(BodyVariantInfo? inferredOrSelected, bool manuallySelected,
        bool? containsBody, BodyVariantInfo? outfitBody, Func<BodyVariantInfo, bool> compatible)
        => !manuallySelected && containsBody == false && outfitBody is not null && compatible(outfitBody)
            ? outfitBody : inferredOrSelected;
}
