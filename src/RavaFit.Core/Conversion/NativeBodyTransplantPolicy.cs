using System.Text.Json;

namespace RavaFit.Core.Conversion;

/// <summary>Only native body geometry that the solver actually transplanted
/// warrants a native graft and associated target-body option groups.</summary>
public static class NativeBodyTransplantPolicy
{
    public static bool ShouldTransplant(bool requested, JsonElement solverReply)
    {
        if (!requested) return false;
        if (solverReply.ValueKind != JsonValueKind.Object) return false;
        if (solverReply.TryGetProperty("transplant_target_body", out var actual) && actual.ValueKind == JsonValueKind.False)
            return false;
        if (solverReply.TryGetProperty("transplant", out var transplant) && transplant.ValueKind == JsonValueKind.Object)
        {
            if (transplant.TryGetProperty("enabled", out var enabled) && enabled.ValueKind == JsonValueKind.False)
                return false;
            if (transplant.TryGetProperty("inserted", out var inserted) && inserted.ValueKind == JsonValueKind.Array
                && inserted.GetArrayLength() == 0)
                return false;
        }
        // Older runtime replies omit the top-level flag; preserve their
        // existing behavior when no explicit negative authority exists.
        return true;
    }
}
