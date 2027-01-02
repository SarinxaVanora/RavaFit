using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using RavaFit.Core.Animation;
using RavaFit.Core.Preview;

namespace RavaFit.Windows;

internal sealed partial class MainWindow
{
    private enum StudioGizmoMode { Move, Rotate, Scale }
    private StudioGizmoMode _studioGizmoMode=StudioGizmoMode.Move;
    private bool _studioShowBones=true;
    private sealed record StudioDrag(EditableAnimationTimeline Timeline, EditableAnimationTimeline Backup,
        int Frame, int Track, StudioGizmoMode Mode, int Axis, AnimationPose Original, Vector2 Mouse,
        Vector2 PixelsPerUnit, Vector2 Tangent, float PixelsPerRadian, bool ReturnedToStart=true);
    private StudioDrag? _studioDrag;
    private readonly record struct StudioHandle(int Axis, Vector2 A, Vector2 B, Vector2 PixelsPerUnit, float PixelsPerRadian);
    private static readonly uint[] StudioAxisColors=[0xFF6262F4,0xFF76CF60,0xFFFFA062];

    /// <summary>The overlay receives the bones and camera of the texture the user is
    /// actually seeing. It never picks a source rig or a render still in flight.</summary>
    private bool DrawStudioGizmoOverlay(EditableAnimationTimeline timeline,StudioViewport view,int expectedRevision)
    {
        if(_studioSession is null||!ReferenceEquals(timeline,_studioSession.Timeline)) return false;
        var mouse=ImGui.GetIO().MousePos;
        if(_studioDrag is { } active)
        {
            if(ImGui.IsKeyPressed(ImGuiKey.Escape)) {FinishStudioDrag(true);return true;}
            bool released=!ImGui.IsMouseDown(ImGuiMouseButton.Left);
            if(!ReferenceEquals(active.Timeline,timeline)) {FinishStudioDrag(false);return true;}
            Vector2 delta=mouse-active.Mouse;
            float axisPixels=Vector2.Dot(delta,active.Tangent);
            var next=active.Mode switch
            {
                StudioGizmoMode.Move=>StudioGizmoMath.Move(active.Original,active.Axis,delta,active.PixelsPerUnit),
                StudioGizmoMode.Rotate=>StudioGizmoMath.Rotate(active.Original,active.Axis,axisPixels/active.PixelsPerRadian),
                _=>StudioGizmoMath.Scale(active.Original,active.Axis,axisPixels/ImGuiHelpers.GlobalScale)
            };
            _studioDrag=active with { ReturnedToStart=next==active.Original };
            if(next!=timeline.GetPose(active.Frame,active.Track))
            {
                try
                {
                    timeline.SetPose(active.Frame,active.Track,next);
                    _studioEditRevision++;_studioDraftFrame=-1;_studioPhysicsPreview=null;
                }
                catch(ArgumentOutOfRangeException) { /* Invalid/nonfinite pointer deltas never enter the clip. */ }
            }
            if(released){FinishStudioDrag(false);return true;}
        }
        // While a drag is running the mouse-down basis remains fixed even if
        // the worker is a frame behind. Don't begin a new drag on a stale image.
        bool fresh=view.Revision==expectedRevision;
        if(!fresh&&_studioDrag is null) return false;
        if(view.Hovered&&_studioDrag is null&&!ImGui.GetIO().WantTextInput&&!ImGui.IsAnyItemActive())
        {
            if(ImGui.IsKeyPressed(ImGuiKey.G))_studioGizmoMode=StudioGizmoMode.Move;
            if(ImGui.IsKeyPressed(ImGuiKey.R))_studioGizmoMode=StudioGizmoMode.Rotate;
            if(ImGui.IsKeyPressed(ImGuiKey.S))_studioGizmoMode=StudioGizmoMode.Scale;
        }
        if(view.RenderWidth<1||view.RenderHeight<1||timeline.TrackCount==0) return _studioDrag is not null;
        _studioTrack=Math.Clamp(_studioTrack,0,timeline.TrackCount-1);
        var names=new Dictionary<string,StudioBone>(StringComparer.Ordinal);
        foreach(var bone in view.Bones)
            if(!string.IsNullOrEmpty(bone.Name)&&Finite(bone.Origin)) names.TryAdd(bone.Name,bone);
        var selectable=new List<(int Track,StudioBone Bone,Vector2 Point,float Depth)>();
        for(int i=0;i<timeline.TrackCount;i++)
        {
            if(!timeline.IsTrackEditable(i)) continue;
            var name=timeline.BoneNames[timeline.TrackBoneIndices[i]];
            if(!names.TryGetValue(name,out var bone)) continue;
            var p=view.Project(bone.Origin);
            if(!Finite(p))continue;
            selectable.Add((i,bone,p,view.Depth(bone.Origin)));
        }
        var draw=ImGui.GetWindowDrawList();
        float ui=ImGuiHelpers.GlobalScale;
        var selected=selectable.FirstOrDefault(x=>x.Track==_studioTrack);
        int? pickedTrack=null;
        float nearest=9f*ui,depth=float.NegativeInfinity;
        if(_studioShowBones)
        {
            foreach(var (track,bone,p,z) in selectable)
            {
                if(bone.ParentName is { } parent&&names.TryGetValue(parent,out var pa))
                {
                    var point=view.Project(pa.Origin);
                    if(Finite(point))draw.AddLine(point,p,track==_studioTrack?0xB0B5DBFF:0x458FADB8,track==_studioTrack?1.5f*ui:ui);
                }
                draw.AddCircleFilled(p,track==_studioTrack?4.1f*ui:2.6f*ui,track==_studioTrack?0xFFFFFFFF:0xA0E4E0D5);
                float d=Vector2.Distance(mouse,p);
                if(d<nearest-0.2f*ui||Math.Abs(d-nearest)<=0.2f*ui&&z>depth)
                {nearest=d;depth=z;pickedTrack=track;}
            }
        }
        var handles=new List<StudioHandle>();
        if(selected.Bone is { } chosen)
        {
            var origin=selected.Point;
            float cameraScale=Enumerable.Range(0,3).Max(i=>view.ProjectDirection(StudioGizmoMath.Axis(i)).Length());
            if(float.IsFinite(cameraScale)&&cameraScale>1e-6f)
            {
                float extent=54f*ui;
                for(int axis=0;axis<3;axis++)
                {
                    uint color=StudioAxisColors[axis];
                    if(_studioDrag is { } dragging&&dragging.Axis!=axis) color=(color&0x00FFFFFF)|0x65000000;
                    if(_studioGizmoMode==StudioGizmoMode.Rotate)
                    {
                        // Bone-local rotation ring, projected in the corresponding
                        // actor-space plane. Parent scale won't turn a local axis
                        // into a world axis; the quaternion delta remains local.
                        var n=Unit(Vector3.TransformNormal(StudioGizmoMath.Axis(axis),chosen.World));
                        var lateral=Unit(Vector3.TransformNormal(StudioGizmoMath.Axis((axis+1)%3),chosen.World));
                        var u=Unit(lateral-n*Vector3.Dot(lateral,n));
                        var v=Unit(Vector3.Cross(n,u));
                        if(n==Vector3.Zero||u==Vector3.Zero||v==Vector3.Zero)continue;
                        const int segments=48;
                        const float step=2*MathF.PI/segments;
                        float radius=extent/cameraScale;
                        Vector2 Ring(float t)=>origin+view.ProjectDirection((u*MathF.Cos(t)+v*MathF.Sin(t))*radius);
                        Vector2 previous=Ring(0);
                        for(int i=1;i<=segments;i++)
                        {
                            Vector2 next=Ring(i*step);
                            if(Finite(next)&&Finite(previous))
                            {
                                draw.AddLine(previous,next,color,1.8f*ui);
                                float len=Vector2.Distance(previous,next);
                                if(len>.75f*ui)handles.Add(new(axis,previous,next,default,Math.Max(12f*ui,len/step)));
                            }
                            previous=next;
                        }
                        draw.AddText(Ring(.20f+axis*.4f)+new Vector2(3*ui),color,"XYZ"[axis].ToString());
                    }
                    else
                    {
                        var basis=_studioGizmoMode==StudioGizmoMode.Move?chosen.TranslationBasis:chosen.World;
                        var direction=Vector3.TransformNormal(StudioGizmoMath.Axis(axis),basis);
                        var projected=view.ProjectDirection(direction);
                        var visible=view.ProjectDirection(Unit(direction))*(extent/cameraScale);
                        if(!Finite(visible)||visible.Length()<9f*ui||projected.Length()<1e-6f)continue;
                        var tangent=Vector2.Normalize(visible);
                        var perpendicular=new Vector2(-tangent.Y,tangent.X);
                        var start=origin+tangent*6f*ui;
                        var end=origin+visible;
                        draw.AddLine(start,end,color,2.25f*ui);
                        if(_studioGizmoMode==StudioGizmoMode.Move)
                            draw.AddTriangleFilled(end+tangent*5f*ui,end-tangent*5f*ui+perpendicular*4f*ui,end-tangent*5f*ui-perpendicular*4f*ui,color);
                        else draw.AddRectFilled(end-new Vector2(4f*ui),end+new Vector2(4f*ui),color,1f*ui);
                        draw.AddText(end+tangent*9f*ui,color,"XYZ"[axis].ToString());
                        handles.Add(new(axis,start,end,projected,0));
                    }
                }
            }
        }
        StudioHandle? hit=null;
        float best=7f*ui;
        foreach(var handle in handles)
        {
            var distance=StudioGizmoMath.SegmentDistance(mouse,handle.A,handle.B,out _);
            if(distance<best){best=distance;hit=handle;}
        }
        if(view.Hovered&&fresh&&_studioDrag is null)
        {
            if(hit is { } chosenHandle)
            {
                var a=chosenHandle.A;var b=chosenHandle.B;
                draw.AddLine(a,b,0xFFFFFFFF,3.0f*ui);
                if(ImGui.IsMouseClicked(ImGuiMouseButton.Left))
                {
                    // Snapshot only once per gesture. Screen direction and
                    // frame/track are pinned at mouse-down; redraw cadence is irrelevant.
                    int frame=_studioFrame,track=_studioTrack;
                    var pose=timeline.GetPose(frame,track);
                    _studioDrag=new(timeline,timeline.Clone(),frame,track,_studioGizmoMode,chosenHandle.Axis,pose,mouse,
                        chosenHandle.PixelsPerUnit,Vector2.Normalize(b-a),chosenHandle.PixelsPerRadian);
                    _studioPhysicsPreview=null;
                    return true;
                }
                ImGui.SetTooltip($"{_studioGizmoMode} · local {"XYZ"[chosenHandle.Axis]} · drag; Esc cancels");
                return false; // merely hovering never blocks orbit or wheel zoom
            }
            if(pickedTrack is int pick)
            {
                var item=selectable.First(x=>x.Track==pick);
                draw.AddCircle(item.Point,5f*ui,0xFFFFFFFF,12,1.5f*ui);
                ImGui.SetTooltip(item.Bone.Name);
                if(ImGui.IsMouseClicked(ImGuiMouseButton.Left))
                {
                    _studioTrack=pick;_studioDraftTrack=-1;return true;
                }
            }
        }
        return _studioDrag is not null;
    }

    private void FinishStudioDrag(bool cancel)
    {
        if(_studioDrag is not { } active)return;
        _studioDrag=null;
        if(_studioSession is not { } session||!ReferenceEquals(session.Timeline,active.Timeline))return;
        if(cancel||active.ReturnedToStart||active.Timeline.GetPose(active.Frame,active.Track)==active.Original)
        {
            // Even if the pointer returned to its start, remove transient
            // edited-sample markers and restore untouched data exactly.
            session.Timeline=active.Backup;_studioEditRevision++;_studioDraftFrame=-1;
            return;
        }
        AddStudioHistory(_studioUndo,active.Backup);_studioRedo.Clear();
        _studioDirty=true;_studioDraftFrame=-1;
    }

    private static Vector3 Unit(Vector3 v)=>Finite(v)&&v.LengthSquared()>1e-15f?Vector3.Normalize(v):Vector3.Zero;
    private static bool Finite(Vector2 v)=>float.IsFinite(v.X)&&float.IsFinite(v.Y);
    private static bool Finite(Vector3 v)=>float.IsFinite(v.X)&&float.IsFinite(v.Y)&&float.IsFinite(v.Z);
}
