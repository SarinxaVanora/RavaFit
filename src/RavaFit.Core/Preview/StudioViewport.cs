using System.Numerics;
using RavaFit.Core.Animation;

namespace RavaFit.Core.Preview;

/// <summary>The actor-space bone position and local bases used by the displayed preview.</summary>
public sealed record StudioBone(string Name, string? ParentName, Vector3 Origin,
    Matrix4x4 World, Matrix4x4 TranslationBasis);

/// <summary>The exact camera and raster dimensions of the displayed texture, not a pending render.</summary>
public sealed record StudioViewport(Vector2 Min, Vector2 Max, PreviewCamera Camera,
    int RenderWidth, int RenderHeight, IReadOnlyList<StudioBone> Bones, bool Hovered, int Revision = 0)
{
    private Matrix4x4 View => Matrix4x4.CreateRotationY(Camera.Yaw) * Matrix4x4.CreateRotationX(Camera.Pitch);
    private float Scale => MathF.Min(RenderWidth, RenderHeight) * .43f * Camera.Zoom / Math.Max(Camera.Radius, .0001f);
    private Vector2 TextureToScreen => (Max-Min) / new Vector2(RenderWidth, RenderHeight);

    public Vector2 Project(Vector3 position)
    {
        var p = Vector3.Transform(position-Camera.Centre, View);
        var uv = new Vector2(RenderWidth*.5f, RenderHeight*.5f) + Camera.Pan + new Vector2(p.X,-p.Y)*Scale;
        return Min + uv*TextureToScreen;
    }
    public Vector2 ProjectDirection(Vector3 direction)
    {
        var v = Vector3.TransformNormal(direction, View);
        return new Vector2(v.X,-v.Y)*Scale*TextureToScreen;
    }
    public float Depth(Vector3 position) => Vector3.Transform(position-Camera.Centre, View).Z;
}

/// <summary>Host-independent pose editing maths for the viewport handles. The drag
/// is measured from mouse-down, so event rate and preview lag cannot accumulate error.</summary>
public static class StudioGizmoMath
{
    public static Vector3 Axis(int axis) => axis switch
    {
        0 => Vector3.UnitX, 1 => Vector3.UnitY, 2 => Vector3.UnitZ,
        _ => throw new ArgumentOutOfRangeException(nameof(axis))
    };

    public static AnimationPose Move(AnimationPose original, int axis, Vector2 drag, Vector2 pixelsPerUnit)
    {
        float length2=pixelsPerUnit.LengthSquared();
        if (!float.IsFinite(length2) || length2 < 1e-8f) return original;
        float amount=Vector2.Dot(drag,pixelsPerUnit)/length2;
        return float.IsFinite(amount) ? original with { Translation=original.Translation+Axis(axis)*amount } : original;
    }

    public static AnimationPose Rotate(AnimationPose original, int axis, float radians)
    {
        if (!float.IsFinite(radians)) return original;
        if (radians == 0) return original;
        // A bone-local delta is composed on the right; the parent and all other
        // tracks remain unchanged, including the original local scaling.
        var q=Quaternion.Normalize(original.Rotation*Quaternion.CreateFromAxisAngle(Axis(axis),radians));
        return original with { Rotation=q };
    }

    public static AnimationPose Scale(AnimationPose original, int axis, float dragPixels)
    {
        if (!float.IsFinite(dragPixels) || dragPixels==0) return original;
        float factor=MathF.Pow(2,Math.Clamp(dragPixels/90f,-8,8));
        var select=Axis(axis);
        var next=original.Scale*(Vector3.One+select*(factor-1));
        return original with { Scale=next };
    }

    public static float SegmentDistance(Vector2 point, Vector2 start, Vector2 end, out float fraction)
    {
        var d=end-start;
        var len=d.LengthSquared();
        fraction=len>1e-8f ? Math.Clamp(Vector2.Dot(point-start,d)/len,0,1) : 0;
        return Vector2.Distance(point,start+fraction*d);
    }
}
