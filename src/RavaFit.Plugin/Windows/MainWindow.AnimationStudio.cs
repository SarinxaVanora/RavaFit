using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.Utility.Raii;
using RavaFit.Core.Animation;
using RavaFit.Core.Models;
using RavaFit.Core.Preview;
using RavaFit.Services;
using RavaFit.Services.Animation;

namespace RavaFit.Windows;

internal sealed partial class MainWindow
{
    private EditableAnimationSession? _studioSession;
    private string? _studioChoice;
    private bool _studioBusy, _studioPlaying, _studioRepeatPreview = true, _studioPlayRange;
    private bool _studioSkirt, _studioTail, _studioSeamless, _studioDirty;
    private float _studioTime, _studioPlaybackRate = 1f, _studioSpeed = 1f;
    private double _studioLastTick;
    private int _studioFrame, _studioRangeStart, _studioRangeEnd, _studioTrack, _studioDraftFrame = -1, _studioDraftTrack = -1;
    private string _studioBoneSearch = "";
    private Vector3 _studioTranslation, _studioRotation, _studioScale;
    private enum StudioPanel { Pose, Timing, Physics }
    private StudioPanel _studioPanel = StudioPanel.Pose;
    private EditableAnimationTimeline? _studioPhysicsPreview;
    private AnimationCharacterPreview? _studioPreview;
    private CancellationTokenSource? _studioPreviewCancellation;
    private int _studioEditRevision;
    private string _studioChoiceCacheKey = "";
    private IReadOnlyList<StudioChoice> _studioChoices = [];
    private readonly List<EditableAnimationTimeline> _studioUndo = [];
    private readonly List<EditableAnimationTimeline> _studioRedo = [];

    private void DrawAnimationStudioTab()
    {
        if (_studioSession is null)
        {
            RavaFitUiChrome.DrawSectionTitle("Animation editor");
            using var card = RavaFitUiChrome.BeginCard("##StudioSelection");
            using (ImRaii.Disabled(_studioBusy || _plugin.AnimationPort.Busy))
            {
                DrawModPicker();
                var choices = GetStudioChoices();
                if (!choices.Any(choice => choice.Id == _studioChoice))
                    _studioChoice = choices.Count == 1 ? choices[0].Id : null;
                var selected = choices.FirstOrDefault(choice => choice.Id == _studioChoice);
                if (_selectedMod is not null)
                {
                    ImGui.SetNextItemWidth(-1);
                    using (var combo = ImRaii.Combo("##StudioAnimation", selected?.Label ?? "Choose an animation"))
                    {
                        if (combo.Success)
                            foreach (var choice in choices)
                                if (SelectComboOption(choice.Label + "##" + choice.Id, choice.Id == _studioChoice))
                                    _studioChoice = choice.Id;
                    }
                    using (ImRaii.Disabled(selected is null || _plugin.Conversion.Busy || _plugin.Customise.Busy))
                        if (ImGui.Button("Open animation", new Vector2(-1f, 34f * ImGuiHelpers.GlobalScale)) && selected is not null)
                            StartStudioLoad(selected);
                }
            }
            if (_studioBusy) RavaFitUiChrome.DrawMutedText("Loading animation...");
            DrawMessage();
            return;
        }

        var session = _studioSession;
        var timeline = session.Timeline;
        int last = Math.Max(0, timeline.FrameCount - 1);
        _studioRangeStart = Math.Clamp(_studioRangeStart, 0, last);
        _studioRangeEnd = Math.Clamp(_studioRangeEnd, _studioRangeStart, last);
        TickStudio(timeline);
        // Save/history stay above the viewport. At normal widths the tools
        // scroll in their own sidebar, leaving playback and the canvas visible.
        DrawStudioToolbar(session);
        if (_studioSession is null) return;
        timeline=session.Timeline;
        float ui=ImGuiHelpers.GlobalScale;
        var available=ImGui.GetContentRegionAvail();
        bool split=available.X>=820f*ui && available.Y>=340f*ui;
        if(split)
        {
            float side=Math.Clamp(available.X*.34f,270f*ui,390f*ui);
            float spacing=ImGui.GetStyle().ItemSpacing.X;
            float workspaceHeight=Math.Max(280f*ui,available.Y-16f*ui);
            if(ImGui.BeginChild("##StudioCanvasPane",new Vector2(Math.Max(1,available.X-side-spacing),workspaceHeight),false))
            {
                var canvasHeight=Math.Max(100f*ui,ImGui.GetContentRegionAvail().Y-175f*ui);
                DrawStudioViewport(timeline,canvasHeight);
                DrawStudioPlayback(timeline);
            }
            ImGui.EndChild();
            ImGui.SameLine();
            if(ImGui.BeginChild("##StudioToolPane",new Vector2(side,workspaceHeight),true)) DrawStudioTools(timeline,session);
            ImGui.EndChild();
        }
        else
        {
            // Small and high-DPI windows remain usable: the single column
            // scrolls normally outside the focused canvas.
            float height=Math.Clamp(ImGui.GetWindowHeight()*.38f,145f*ui,380f*ui);
            DrawStudioViewport(timeline,height);
            DrawStudioPlayback(timeline);
            DrawStudioTools(timeline,session);
        }
        if(_studioDrag is not null && !ImGui.IsMouseDown(ImGuiMouseButton.Left)) FinishStudioDrag(false);
        if (_studioBusy) RavaFitUiChrome.DrawMutedText("Preparing your edited animation...");
        DrawMessage();
    }

    private void DrawStudioToolbar(EditableAnimationSession session)
    {
        using var busy=ImRaii.Disabled(_studioBusy||_studioDrag is not null);
        var scale=ImGuiHelpers.GlobalScale;
        var widths=new[]{62f,62f,70f,105f,72f}.Select(x=>x*scale).ToArray();
        var wide=ImGui.GetContentRegionAvail().X>=widths.Sum()+ImGui.GetStyle().ItemSpacing.X*4;
        using(ImRaii.Disabled(_studioUndo.Count==0||_studioPlaying))
            if(ImGui.Button("Undo",new Vector2(widths[0],0))) UndoStudio(false);
        ImGui.SameLine();
        using(ImRaii.Disabled(_studioRedo.Count==0||_studioPlaying))
            if(ImGui.Button("Redo",new Vector2(widths[1],0))) UndoStudio(true);
        ImGui.SameLine();
        using(ImRaii.Disabled(_studioPlaying||!session.Timeline.HasChanges))
            if(ImGui.Button("Reset",new Vector2(widths[2],0))) EditStudio(t=>t.Reset(),true);
        if(wide) ImGui.SameLine();
        using(ImRaii.Disabled(!session.CanSave||_plugin.AnimationPort.Busy||!(_studioDirty||_studioSkirt||_studioTail||_studioSeamless)))
            if(ImGui.Button("Save copy",new Vector2(widths[3],0))) StartStudioSave(session);
        if(ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled)) ImGui.SetTooltip("Creates a new mod. Your original animation remains untouched.");
        ImGui.SameLine();
        if(ImGui.Button("Close",new Vector2(widths[4],0)))
        {
            if(_studioDirty||_studioSkirt||_studioTail||_studioSeamless) ImGui.OpenPopup("Discard unsaved edits?");
            else CloseStudio();
        }
        if(ImGui.BeginPopupModal("Discard unsaved edits?",ImGuiWindowFlags.AlwaysAutoResize))
        {
            ImGui.TextWrapped("Your original mod is safe. Close without saving these changes?");
            if(ImGui.Button("Discard and close")){CloseStudio();ImGui.CloseCurrentPopup();}
            ImGui.SameLine();
            if(ImGui.Button("Keep editing")) ImGui.CloseCurrentPopup();
            ImGui.EndPopup();
        }
    }

    private void DrawStudioTools(EditableAnimationTimeline timeline,EditableAnimationSession session)
    {
        using var busy=ImRaii.Disabled(_studioBusy||_studioDrag is not null);
        void Select(StudioPanel panel)
        {
            _studioPanel=panel;
            if(panel==StudioPanel.Pose&&_studioPhysicsPreview is not null){_studioPhysicsPreview=null;_studioEditRevision++;}
        }
        DrawResponsiveSegmentTabs([
            ("Pose",_studioPanel==StudioPanel.Pose,(Action)(()=>Select(StudioPanel.Pose))),
            ("Timing",_studioPanel==StudioPanel.Timing,(Action)(()=>Select(StudioPanel.Timing))),
            ("Physics",_studioPanel==StudioPanel.Physics,(Action)(()=>Select(StudioPanel.Physics)))
        ],66f);
        using var paused=ImRaii.Disabled(_studioPlaying);
        switch(_studioPanel)
        {
            case StudioPanel.Pose: DrawStudioPose(timeline); break;
            case StudioPanel.Timing: DrawStudioRange(timeline); break;
            case StudioPanel.Physics: DrawStudioPhysics(session); break;
        }
    }

    private void DrawStudioViewport(EditableAnimationTimeline timeline,float height)
    {
        var visual=_studioPhysicsPreview??timeline;
        bool edit=_studioPanel==StudioPanel.Pose&&!_studioPlaying&&!_studioBusy&&_studioPhysicsPreview is null;
        if(_studioPanel==StudioPanel.Pose)
        {
            using var active=ImRaii.Disabled(!edit||_studioDrag is not null);
            DrawResponsiveSegmentTabs([
                ("Move",_studioGizmoMode==StudioGizmoMode.Move,(Action)(()=>_studioGizmoMode=StudioGizmoMode.Move)),
                ("Rotate",_studioGizmoMode==StudioGizmoMode.Rotate,(Action)(()=>_studioGizmoMode=StudioGizmoMode.Rotate)),
                ("Scale",_studioGizmoMode==StudioGizmoMode.Scale,(Action)(()=>_studioGizmoMode=StudioGizmoMode.Scale))
            ],70f);
        }
        var sampled=_studioPlaying?visual.Sample(_studioTime):visual.SampleFrame(_studioFrame);
        DrawStudioCharacterPreview(visual,sampled,height,edit);
    }

    private void DrawStudioPlayback(EditableAnimationTimeline timeline)
    {
        // Finish a released gesture before evaluating the transport lock.
        if(_studioDrag is not null && !ImGui.IsMouseDown(ImGuiMouseButton.Left))
            FinishStudioDrag(false);
        using var active=ImRaii.Disabled(_studioBusy||_studioDrag is not null);
        float spacing=ImGui.GetStyle().ItemSpacing.X;
        float available=Math.Max(1,ImGui.GetContentRegionAvail().X);
        int columns=available>=350f*ImGuiHelpers.GlobalScale?4:2;
        float width=Math.Max(1,(available-spacing*(columns-1))/columns);
        // Action buttons rather than gray inactive-looking tabs.
        if(ImGui.Button((_studioPlaying?"Pause":"Play")+"###StudioPlayPause",new Vector2(width,0)))
        {
            if(_studioPlaying) SeekStudio(timeline,_studioFrame);
            else StartStudioPlayback(timeline,false);
        }
        ImGui.SameLine();
        if(ImGui.Button("Restart",new Vector2(width,0))) StartStudioPlayback(timeline,true);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Play from the beginning.");
        if(columns==4) ImGui.SameLine();
        using(ImRaii.Disabled(_studioPlaying||_studioFrame==0))
            if(ImGui.Button("Previous",new Vector2(width,0)))SeekStudio(timeline,_studioFrame-1);
        ImGui.SameLine();
        using(ImRaii.Disabled(_studioPlaying||_studioFrame>=timeline.FrameCount-1))
            if(ImGui.Button("Next",new Vector2(width,0)))SeekStudio(timeline,_studioFrame+1);
        int frame=_studioFrame;
        ImGui.SetNextItemWidth(-1);
        if(ImGui.SliderInt("##StudioSeek",ref frame,0,timeline.FrameCount-1,$"Frame {frame+1} / {timeline.FrameCount}")) SeekStudio(timeline,frame);
        DrawStudioSampleStrip(timeline);
        RavaFitUiChrome.DrawMutedText($"{_studioTime:0.00}s / {timeline.DurationSeconds:0.00}s");
        ImGui.SameLine();
        ImGui.Checkbox("Repeat",ref _studioRepeatPreview);
    }

    private (float Start,float End) StudioPlaybackRange(EditableAnimationTimeline timeline)
        => _studioPlayRange && _studioRangeEnd>_studioRangeStart
            ? (timeline.TimeOfFrame(_studioRangeStart),timeline.TimeOfFrame(_studioRangeEnd))
            : (0f,timeline.DurationSeconds);

    private void StartStudioPlayback(EditableAnimationTimeline timeline,bool restart)
    {
        var (start,end)=StudioPlaybackRange(timeline);
        _studioTime=AnimationPreviewTransport.Start(_studioTime,start,end,restart);
        _studioFrame=timeline.FrameAt(_studioTime);
        _studioLastTick=ImGui.GetTime();
        _studioPlaying=true;
    }

    private void DrawStudioSampleStrip(EditableAnimationTimeline timeline)
    {
        float ui=ImGuiHelpers.GlobalScale;
        ImGui.InvisibleButton("##StudioSampleStrip",new Vector2(Math.Max(1,ImGui.GetContentRegionAvail().X),19f*ui));
        var min=ImGui.GetItemRectMin();var max=ImGui.GetItemRectMax();
        float pad=Math.Min(7f*ui,(max.X-min.X)*.20f), left=min.X+pad, right=max.X-pad;
        float width=Math.Max(1,right-left), y=(min.Y+max.Y)/2;
        int last=Math.Max(1,timeline.FrameCount-1);
        float X(int f)=>left+width*f/last;
        var draw=ImGui.GetWindowDrawList();
        draw.AddRectFilled(min,max,0xFF25252B,3f*ui);
        draw.AddRectFilled(new Vector2(X(_studioRangeStart),min.Y+2*ui),new Vector2(X(_studioRangeEnd),max.Y-2*ui),0x555A97CF,2f*ui);
        for(int i=0;i<=10;i++){float x=left+width*i/10;draw.AddLine(new Vector2(x,y+4*ui),new Vector2(x,max.Y-2*ui),0x808E8F96);}
        int priorPixel=int.MinValue;
        foreach(int edited in timeline.EditedFrames(_studioPanel==StudioPanel.Pose?_studioTrack:-1))
        {
            float x=X(edited);int pixel=(int)x;if(pixel==priorPixel)continue;priorPixel=pixel;
            float r=3.8f*ui;
            draw.AddQuadFilled(new Vector2(x,y-r),new Vector2(x+r,y),new Vector2(x,y+r),new Vector2(x-r,y),0xFF57C8FE);
        }
        draw.AddLine(new Vector2(X(_studioFrame),min.Y),new Vector2(X(_studioFrame),max.Y),0xFFFFFFFF,1.5f*ui);
        if(ImGui.IsItemActive()&&ImGui.IsMouseDown(ImGuiMouseButton.Left))
            SeekStudio(timeline,Math.Clamp((int)MathF.Round((ImGui.GetIO().MousePos.X-left)/width*last),0,last));
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Click or drag to seek. The shaded band is the selected range; diamonds mark samples you edited.");
    }

    private sealed record StudioChoice(string Id, string Label, EditableAnimationChoice Choice);

    private IReadOnlyList<StudioChoice> GetStudioChoices()
    {
        if (_selectedMod is not { } mod) return [];
        var families = GetCachedEditFamilies();
        StartLoadVanillaAnimationCatalogue();
        var key = $"{mod.ModRoot}|{File.GetLastWriteTimeUtc(Path.Combine(mod.ModRoot, "meta.json")).Ticks}|{_vanillaAnimationAssets.Count}";
        if (_studioChoiceCacheKey == key) return _studioChoices;
        _studioChoiceCacheKey=key;
        _studioChoices=families.SelectMany(family => family.GamePaths.SelectMany(path =>
        {
            var race = CharacterRaceCatalog.FromCode(AnimationPathPlan.RaceCode(path))?.DisplayName ?? "Character";
            var phase = AnimationEditPlan.IsStartup(path) ? " · Introduction" : AnimationEditPlan.IsLoop(path) ? " · Main movement" : "";
            return _plugin.AnimationPort.GetEditableAnimationChoices(mod,path).Select(choice=>new StudioChoice(
                $"{choice.ContainerIndex}|{choice.GamePath}|{choice.SourceReference}",
                $"{DescribeEditAnimation(family)} · {race}{phase} · {choice.DisplayName.Split(" • ",2)[0]}", choice));
        })).ToArray();
        return _studioChoices;
    }

    private void StartStudioLoad(StudioChoice choice)
    {
        if (_selectedMod is not { } mod || _studioBusy) return;
        _studioBusy = true;
        _ = RunUiTask(async () =>
        {
            try
            {
                var session = await _plugin.AnimationPort.LoadEditableAnimationAsync(mod, choice.Choice).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    _studioSession = session;
                    _studioPhysicsPreview=null;
                    _studioUndo.Clear(); _studioRedo.Clear();
                    _studioFrame = _studioRangeStart = _studioTrack = 0;
                    _studioRangeEnd = Math.Max(0,session.Timeline.FrameCount - 1);
                    _studioTime = 0; _studioPlaying = _studioDirty = false;
                    _studioSkirt = _studioTail = _studioSeamless = false;
                    _studioDraftFrame = _studioDraftTrack = -1;
                    _studioPanel=StudioPanel.Pose; _studioDrag=null; _studioGizmoMode=StudioGizmoMode.Move;
                    ResetStudioCharacterPreview();
                    RequestScrollTop();
                });
            }
            finally { _uiActions.Enqueue(() => _studioBusy = false); }
        });
    }

    private void SeekStudio(EditableAnimationTimeline timeline, int frame)
    {
        _studioPlaying = false;
        _studioFrame = Math.Clamp(frame,0,Math.Max(0,timeline.FrameCount-1));
        _studioTime = timeline.TimeOfFrame(_studioFrame);
        _studioDraftFrame = -1;
    }

    private void TickStudio(EditableAnimationTimeline timeline)
    {
        double now = ImGui.GetTime();
        if (!_studioPlaying) { _studioLastTick = now; return; }
        var (start,end)=StudioPlaybackRange(timeline);
        var next=AnimationPreviewTransport.Advance(_studioTime,now-_studioLastTick,_studioPlaybackRate,start,end,_studioRepeatPreview);
        _studioLastTick=now;
        _studioTime=next.Time;
        _studioPlaying=next.Playing;
        _studioFrame = timeline.FrameAt(_studioTime);
    }

    private void DrawStudioRange(EditableAnimationTimeline timeline)
    {
        RavaFitUiChrome.DrawSectionTitle("Timing");
        using var card = RavaFitUiChrome.BeginCard("##StudioTiming");
        int last = Math.Max(0,timeline.FrameCount-1);
        ImGui.Checkbox("Play selected range only",ref _studioPlayRange);
        ImGui.SetNextItemWidth(-1);
        ImGui.SliderFloat("##StudioPlaybackRate",ref _studioPlaybackRate,.25f,2f,"Preview speed %.2fx");
        ImGui.Separator();
        ImGui.SetNextItemWidth(-1);
        ImGui.SliderInt("##StudioStart", ref _studioRangeStart,0,last,$"Start: frame {_studioRangeStart+1}");
        _studioRangeStart = Math.Min(_studioRangeStart,_studioRangeEnd);
        ImGui.SetNextItemWidth(-1);
        ImGui.SliderInt("##StudioEnd",ref _studioRangeEnd,0,last,$"End: frame {_studioRangeEnd+1}");
        _studioRangeEnd = Math.Max(_studioRangeStart,_studioRangeEnd);
        DrawResponsiveSegmentTabs([
            ("Set start here", false, (Action)(() => _studioRangeStart = Math.Min(_studioFrame,_studioRangeEnd))),
            ("Set end here", false, (Action)(() => _studioRangeEnd = Math.Max(_studioFrame,_studioRangeStart)))
        ], 130f);
        using (ImRaii.Disabled(!timeline.CanChangeTiming || _studioRangeEnd <= _studioRangeStart))
        {
            DrawResponsiveSegmentTabs([
                ("Keep selected range", false, (Action)(() => EditStudio(t => t.Trim(t.TimeOfFrame(_studioRangeStart), t.TimeOfFrame(_studioRangeEnd)), true))),
                ("Remove selected range", false, (Action)(() => EditStudio(t => t.RemoveRange(t.TimeOfFrame(_studioRangeStart), t.TimeOfFrame(_studioRangeEnd)), true)))
            ], 160f);
        }
        ImGuiHelpers.ScaledDummy(4f);
        using (ImRaii.Disabled(!timeline.CanFindLoop))
            if (ImGui.Button("Find best repeat range",new Vector2(-1,0))) StartStudioLoopAnalysis(timeline);
        if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
            ImGui.SetTooltip("Compares movement, poses and speed through neighbouring frames to suggest the best repeating section.");
        var fullRange = _studioRangeStart == 0 && _studioRangeEnd == last;
        using (ImRaii.Disabled(!timeline.CanMakeLoop || (!fullRange && !timeline.CanChangeTiming) || _studioRangeEnd <= _studioRangeStart))
            if (ImGui.Button("Make selected range seamless",new Vector2(-1,0))) StartStudioMakeLoop(false);
        if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
            ImGui.SetTooltip("Uses your start and end frames, then joins them with a smooth movement transition.");
        using (ImRaii.Disabled(!timeline.CanMakeLoop))
            if (ImGui.Button("Automatically create seamless loop",new Vector2(-1,0))) StartStudioMakeLoop(true);
        if (_studioSession is { IsLoop:false })
            RavaFitUiChrome.DrawMutedWrappedText("Preview the repeating movement here. To repeat in-game, save and port it to a repeating emote.");
        if (!timeline.CanChangeTiming) RavaFitUiChrome.DrawMutedWrappedText("This animation has extra timing information that cannot be changed safely yet.");
        using (ImRaii.Disabled(!timeline.CanChangeTiming))
        {
            ImGui.SetNextItemWidth(-1);
            ImGui.SliderFloat("##StudioSpeed",ref _studioSpeed,.25f,3f,"Animation speed %.2fx");
            if (ImGui.Button("Apply speed",new Vector2(-1,0)))
            {
                EditStudio(t=>t.ChangeSpeed(_studioSpeed),true);
                _studioSpeed=1f;
            }
        }
        if(!(_studioSession?.IsLoop==true))_studioSeamless=false;
        using(ImRaii.Disabled(!(_studioSession?.IsLoop==true)))
            ImGui.Checkbox("Make loop seamless",ref _studioSeamless);
        if(ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled)) ImGui.SetTooltip((_studioSession?.IsLoop==true)
            ?"Analyses pose and velocity over multiple frames, then blends the best repeating section."
            :"To make a one-shot animation repeat, port it to a repeating emote first.");

    }

    private void StartStudioLoopAnalysis(EditableAnimationTimeline timeline)
    {
        if (_studioBusy) return;
        _studioBusy = true;
        var snapshot = timeline.Clone();
        _ = RunUiTask(async () =>
        {
            try
            {
                var range = await Task.Run(snapshot.SuggestLoopRange).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    _studioRangeStart = timeline.FrameAt(range.StartSeconds);
                    _studioRangeEnd = timeline.FrameAt(range.EndSeconds);
                    SeekStudio(timeline,_studioRangeStart);
                    SetMessage($"Suggested repeat range: frames {_studioRangeStart+1}–{_studioRangeEnd+1}. Preview it or choose your own range.",false);
                });
            }
            finally { _uiActions.Enqueue(()=>_studioBusy=false); }
        });
    }

    private void StartStudioMakeLoop(bool automatic)
    {
        if (_studioSession is not { } session || _studioBusy) return;
        var previous = session.Timeline;
        var draft = previous.Clone();
        int first = _studioRangeStart, last = _studioRangeEnd;
        _studioBusy = true; _studioPlaying = false;
        _ = RunUiTask(async () =>
        {
            try
            {
                await Task.Run(() =>
                {
                    if (!automatic && (first != 0 || last != draft.FrameCount-1))
                        draft.Trim(draft.TimeOfFrame(first),draft.TimeOfFrame(last));
                    draft.MakeLoop(automatic);
                }).ConfigureAwait(false);
                _uiActions.Enqueue(() =>
                {
                    if (!ReferenceEquals(session,_studioSession)) return;
                    AddStudioHistory(_studioUndo,previous.Clone()); _studioRedo.Clear();
                    session.Timeline=draft; _studioDirty=true; _studioEditRevision++; _studioPhysicsPreview=null;
                    _studioSeamless=false; _studioRangeStart=0; _studioRangeEnd=draft.FrameCount-1;
                    SeekStudio(draft,0);
                    SetMessage("Loop created. Play the preview to inspect the transition.",false);
                });
            }
            finally { _uiActions.Enqueue(()=>_studioBusy=false); }
        });
    }

    private void DrawStudioPose(EditableAnimationTimeline timeline)
    {
        RavaFitUiChrome.DrawSectionTitle("Pose");
        using var card = RavaFitUiChrome.BeginCard("##StudioPose");
        if (timeline.TrackCount==0) return;
        _studioTrack=Math.Clamp(_studioTrack,0,timeline.TrackCount-1);
        if(!timeline.IsTrackEditable(_studioTrack))
        {
            _studioTrack=Enumerable.Range(0,timeline.TrackCount).First(timeline.IsTrackEditable);
            _studioDraftTrack=-1;
        }
        if(timeline.HasOpaqueControls)
            RavaFitUiChrome.DrawMutedWrappedText("An unused animation control is kept unchanged and hidden from editing.");
        string TrackName(int track)
        {
            var index=timeline.TrackBoneIndices[track];
            return index>=0&&index<timeline.BoneNames.Count ? timeline.BoneNames[index] ?? $"Bone {index+1}" : "Unassigned";
        }
        ImGui.SetNextItemWidth(-1);
        using(var combo=ImRaii.Combo("##StudioBone",TrackName(_studioTrack)))
        {
            if(combo.Success)
            {
                ImGui.SetNextItemWidth(-1);
                ImGui.InputTextWithHint("##StudioBoneFind","Find a bone...",ref _studioBoneSearch,128);
                var visible=Enumerable.Range(0,timeline.TrackCount).Where(i=>timeline.IsTrackEditable(i)&&TrackName(i).Contains(_studioBoneSearch,StringComparison.OrdinalIgnoreCase)).ToArray();
                DrawPinnedSearchResults("##StudioBoneResults",visible.Length,()=>
                {
                    foreach(var i in visible)
                        if(SelectComboOption($"{TrackName(i)}##bone{i}",i==_studioTrack)) { _studioTrack=i; _studioDraftTrack=-1; }
                });
            }
        }
        if(!timeline.IsTrackEditable(_studioTrack)) return;
        if(_studioDraftFrame!=_studioFrame||_studioDraftTrack!=_studioTrack)
        {
            var pose=timeline.GetPose(_studioFrame,_studioTrack);
            _studioTranslation=pose.Translation;
            _studioRotation=EulerDegrees(pose.Rotation);
            _studioScale=pose.Scale;
            _studioDraftFrame=_studioFrame;_studioDraftTrack=_studioTrack;
        }
        ImGui.Checkbox("Show bones",ref _studioShowBones);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Select a bone with the left mouse button. G/R/S choose move, rotate and scale.");
        if(!ImGui.CollapsingHeader("Exact values",ImGuiTreeNodeFlags.DefaultOpen)) return;
        ImGui.SetNextItemWidth(-1);
        ImGui.DragFloat3("##StudioBoneLocation",ref _studioTranslation,.002f);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Position relative to the parent bone in game units.");
        RavaFitUiChrome.DrawMutedText("Position (X / Y / Z)");
        ImGui.SetNextItemWidth(-1);
        ImGui.DragFloat3("##StudioBoneRotation",ref _studioRotation,.5f);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Local rotation in degrees. Apply changes to this frame only.");
        RavaFitUiChrome.DrawMutedText("Rotation (pitch / yaw / roll)");
        ImGui.SetNextItemWidth(-1);
        ImGui.DragFloat3("##StudioBoneScale",ref _studioScale,.01f);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Bone-local scale, relative to its parent.");
        RavaFitUiChrome.DrawMutedText("Scale (X / Y / Z)");
        if(ImGui.Button("Apply to this frame",new Vector2(-1,0)))
        {
            var prior=timeline.GetPose(_studioFrame,_studioTrack);
            var r=_studioRotation*MathF.PI/180f;
            var rotation=_studioRotation==EulerDegrees(prior.Rotation)?prior.Rotation:Quaternion.CreateFromYawPitchRoll(r.Y,r.X,r.Z);
            var pose=prior with { Translation=_studioTranslation, Rotation=rotation, Scale=_studioScale };
            if(pose!=prior)EditStudio(t=>t.SetPose(_studioFrame,_studioTrack,pose),false);
        }
    }

    private static Vector3 EulerDegrees(Quaternion q)
    {
        q=Quaternion.Normalize(q);
        float pitch=MathF.Asin(Math.Clamp(2f*(q.W*q.X-q.Y*q.Z),-1f,1f));
        float yaw=MathF.Atan2(2f*(q.W*q.Y+q.X*q.Z),1f-2f*(q.X*q.X+q.Y*q.Y));
        float roll=MathF.Atan2(2f*(q.W*q.Z+q.X*q.Y),1f-2f*(q.X*q.X+q.Z*q.Z));
        return new Vector3(pitch,yaw,roll)*180f/MathF.PI;
    }

    private void EditStudio(Action<EditableAnimationTimeline> action,bool timing)
    {
        if(_studioSession is not { } session)return;
        var backup=session.Timeline.Clone();
        try
        {
            action(session.Timeline);
            _studioEditRevision++; _studioPhysicsPreview=null;
            AddStudioHistory(_studioUndo,backup);_studioRedo.Clear();_studioDirty=true;
            _studioDraftFrame=-1;
            if(timing){_studioRangeStart=0;_studioRangeEnd=Math.Max(0,session.Timeline.FrameCount-1);SeekStudio(session.Timeline,0);}
            SetMessage("",false);
        }
        catch(Exception ex){session.Timeline=backup;SetMessage(ex.Message,true);}
    }

    private static void AddStudioHistory(List<EditableAnimationTimeline> list,EditableAnimationTimeline timeline)
    {
        list.Add(timeline);
        while(list.Count>12||list.Count>1&&list.Sum(t=>(long)t.FrameCount*t.TrackCount*40)>48*1024*1024)
            list.RemoveAt(0);
    }

    private void UndoStudio(bool redo)
    {
        if(_studioSession is not { } session)return;
        if(_studioDrag is not null) FinishStudioDrag(false);
        var from=redo?_studioRedo:_studioUndo;
        var to=redo?_studioUndo:_studioRedo;
        if(from.Count==0)return;
        AddStudioHistory(to,session.Timeline.Clone());
        session.Timeline=from[^1];from.RemoveAt(from.Count-1);_studioEditRevision++;_studioPhysicsPreview=null;
        _studioRangeStart=Math.Clamp(_studioRangeStart,0,session.Timeline.FrameCount-1);
        _studioRangeEnd=Math.Clamp(_studioRangeEnd,_studioRangeStart,session.Timeline.FrameCount-1);
        SeekStudio(session.Timeline,_studioFrame);
        _studioDirty=true;
    }

    private void DrawStudioPhysics(EditableAnimationSession session)
    {
        RavaFitUiChrome.DrawSectionTitle("Physics");
        using var card=RavaFitUiChrome.BeginCard("##StudioPhysics");
        var previousPhysics = (_studioSkirt,_studioTail);
        EditAnimationCheck("Skirt physics",ref _studioSkirt,"Adds natural skirt movement using the animation's actual legs and hips.");
        EditAnimationCheck("Tail physics",ref _studioTail,"Adds smooth tail movement when the character has compatible tail bones.");
        if (previousPhysics != (_studioSkirt,_studioTail)) { _studioPhysicsPreview=null; _studioEditRevision++; }
        if (_studioSkirt || _studioTail)
        {
            if (ImGui.Button("Preview physics",new Vector2(-1,0))) StartStudioPhysicsPreview(session);
        }

    }

    private void StartStudioPhysicsPreview(EditableAnimationSession session)
    {
        _studioPlaying=false; _studioBusy=true;
        var source=session.Timeline.Clone();
        var options=(_studioSkirt?SecondaryMotionOptions.Skirt:SecondaryMotionOptions.None)|(_studioTail?SecondaryMotionOptions.Tail:SecondaryMotionOptions.None);
        _=RunUiTask(async()=>
        {
            try
            {
                var preview=await Task.Run(()=>source.PreviewPhysics(options,session.IsLoop)).ConfigureAwait(false);
                _uiActions.Enqueue(()=>
                {
                    if (ReferenceEquals(session,_studioSession))
                    {
                        _studioPhysicsPreview=preview;_studioEditRevision++;
                        SetMessage("Physics preview ready. The original animation is unchanged.",false);
                    }
                });
            }
            finally{_uiActions.Enqueue(()=>_studioBusy=false);}
        });
    }

    private void StartStudioSave(EditableAnimationSession session)
    {
        _studioPlaying=false;_studioBusy=true;
        var physics=(_studioSkirt?SecondaryMotionOptions.Skirt:SecondaryMotionOptions.None)|(_studioTail?SecondaryMotionOptions.Tail:SecondaryMotionOptions.None);
        bool seamless=_studioSeamless;
        _=RunUiTask(async()=>
        {
            try
            {
                var result=await _plugin.AnimationPort.SaveEditableAnimationAsync(session,physics,seamless).ConfigureAwait(false);
                _uiActions.Enqueue(()=>{_studioDirty=false;SetMessage($"Created '{result.ModName}'. Enable the edited copy in Penumbra.",false);});
            }
            finally{_uiActions.Enqueue(()=>_studioBusy=false);}
        });
    }

    private void ResetStudioCharacterPreview()
    {
        _studioPreviewCancellation?.Cancel();
        _studioPreviewCancellation?.Dispose();
        _studioPreviewCancellation = null;
        _studioPreview?.Dispose();
        _studioPreview = null;
        if (_studioSession is null) return;
        var preview = _studioPreview = new AnimationCharacterPreview(_plugin);
        var cancellation = _studioPreviewCancellation = new CancellationTokenSource();
        _ = PrepareAsync();
        async Task PrepareAsync()
        {
            try { await preview.PrepareAsync(cancellation.Token).ConfigureAwait(false); }
            catch(OperationCanceledException) { }
            catch(Exception ex)
            {
                Plugin.Log.Warning(ex,"Animation character preview unavailable");
                _uiActions.Enqueue(()=>
                {
                    if (ReferenceEquals(preview,_studioPreview))
                        SetMessage("The character preview could not be loaded. You can still edit the animation or refresh the preview.",true);
                });
            }
        }
    }

    private void DrawStudioCharacterPreview(EditableAnimationTimeline timeline,IReadOnlyList<AnimationPose> pose,float height,bool editPose)
    {
        if (_studioPreview is null)
        {
            RavaFitUiChrome.DrawMutedWrappedText("Character preview is not loaded.");
            return;
        }
        static AnimationRetargetMath.Pose Convert(AnimationPose p)=>new(p.Translation,p.Rotation,p.Scale);
        var revision=HashCode.Combine(_studioEditRevision,BitConverter.SingleToInt32Bits(_studioTime));
        _studioPreview.Draw(height,timeline.BoneNames.Select(n=>n??"").ToArray(),
            timeline.ParentIndices.Select(p=>(int)p).ToArray(),timeline.ReferencePose.Select(Convert).ToArray(),
            pose.Select(Convert).ToArray(),revision,_studioPlaying,
            editPose ? view=>DrawStudioGizmoOverlay(timeline,view,revision) : null);
    }

    private void CloseStudio()
    {
        FinishStudioDrag(false);
        _studioPlaying=false;_studioSession=null;_studioPhysicsPreview=null;_studioUndo.Clear();_studioRedo.Clear();_studioDirty=false;_studioPlayRange=false;
        ResetStudioCharacterPreview();
        RequestScrollTop();
    }
}
