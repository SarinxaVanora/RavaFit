using RavaFit.Core.Models;

namespace RavaFit.Core;

/// <summary>Whole-body availability, separate from the installed RBODY files.
/// The persisted identity deliberately excludes paths, slots and variant IDs so a
/// preference survives catalogue/runtime updates and applies to all body parts.
/// </summary>
public sealed class BodyAvailability
{
    private readonly object _gate = new();
    private HashSet<string> _disabled;

    public BodyAvailability(IEnumerable<string>? disabled = null)
        => _disabled = new HashSet<string>((disabled ?? []).Where(key => !string.IsNullOrWhiteSpace(key)), StringComparer.OrdinalIgnoreCase);

    public static string Identity(BodyVariantInfo variant, bool userOwned)
        => $"{(userOwned ? "user" : "installed")}:{Uri.EscapeDataString(variant.Collection.Trim())}:{Uri.EscapeDataString(variant.BodyId.Trim())}";

    public bool IsEnabled(string identity) => !Volatile.Read(ref _disabled).Contains(identity);

    public bool SetEnabled(string identity, bool enabled)
    {
        lock (_gate)
        {
            var next = new HashSet<string>(_disabled, StringComparer.OrdinalIgnoreCase);
            var changed = enabled ? next.Remove(identity) : next.Add(identity);
            if (changed) Volatile.Write(ref _disabled, next);
            return changed;
        }
    }

    public string[] DisabledKeys => Volatile.Read(ref _disabled).OrderBy(key => key, StringComparer.OrdinalIgnoreCase).ToArray();
    public string Stamp => string.Join("|", DisabledKeys);
}
