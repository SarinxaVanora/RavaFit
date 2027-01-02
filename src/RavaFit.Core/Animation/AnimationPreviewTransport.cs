namespace RavaFit.Core.Animation;

/// <summary>Preview-only clock. It never changes authored animation data.</summary>
public static class AnimationPreviewTransport
{
    public static float Start(float current, float start, float end, bool restart)
        => restart || current < start || current >= end ? start : current;

    public static (float Time, bool Playing) Advance(float current, double elapsed, float speed,
        float start, float end, bool repeat)
    {
        if(end<=start)return (start,false);
        // Limit loading-stall jumps without tying clock to renderer completion.
        float time=Math.Clamp(current,start,end)+(float)Math.Clamp(elapsed,0,.25)*speed;
        if(time<end)return (time,true);
        return repeat ? (start+(time-start)%(end-start),true) : (end,false);
    }
}
