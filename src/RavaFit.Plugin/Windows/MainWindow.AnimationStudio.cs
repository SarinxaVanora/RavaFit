using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.Utility.Raii;
using RavaFit.Core.Animation;
using RavaFit.Core.Models;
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
    private Vector3 _studioTranslation, _studioRotation;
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
        RavaFitUiChrome.DrawSectionTitle("Animation editor", "Play, inspect and change an animation before saving a new copy.");
        if (_studioSession is null)
        {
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
        using (ImRaii.Disabled(_studioBusy))
        {
            if (ImGui.Button("Close editor"))
            {
                if (_studioDirty) ImGui.OpenPopup("Discard unsaved edits?");
                else CloseStudio();
            }
            if (ImGui.BeginPopupModal("Discard unsaved edits?", ImGuiWindowFlags.AlwaysAutoResize))
            {
                ImGui.TextWrapped("Your original mod is safe. Close without saving these changes?");
                if (ImGui.Button("Discard and close"))
                {
                    CloseStudio();
                    ImGui.CloseCurrentPopup();
                }
                ImGui.SameLine();
                if (ImGui.Button("Keep editing")) ImGui.CloseCurrentPopup();
                ImGui.EndPopup();
            }
        }
        if (_studioSession is null) return;

        RavaFitUiChrome.DrawMutedWrappedText($"{timeline.DurationSeconds:0.00}s · {timeline.FrameCount} frames · {timeline.TrackCount} animated bones");
        var height = Math.Clamp(ImGui.GetWindowHeight() * .46f, 150f * ImGuiHelpers.GlobalScale, 430f * ImGuiHelpers.GlobalScale);
        var visualTimeline = _studioPhysicsPreview ?? timeline;
        DrawStudioCharacterPreview(visualTimeline, visualTimeline.Sample(_studioTime), height);

        using (RavaFitUiChrome.BeginCard("##StudioPlayback"))
        {
            DrawResponsiveSegmentTabs([
                (_studioPlaying ? "Pause" : "Play", _studioPlaying, (Action)(() => { _studioPlaying = !_studioPlaying; _studioLastTick = ImGui.GetTime(); })),
                ("Previous frame", false, (Action)(() => SeekStudio(timeline, _studioFrame - 1))),
                ("Next frame", false, (Action)(() => SeekStudio(timeline, _studioFrame + 1))),
                ("Go to start", false, (Action)(() => SeekStudio(timeline, 0)))
            ], 110f);
            ImGui.SetNextItemWidth(-1);
            int frame = _studioFrame;
            if (ImGui.SliderInt("##StudioSeek", ref frame, 0, last, $"Frame {frame + 1} / {timeline.FrameCount}"))
                SeekStudio(timeline, frame);
            RavaFitUiChrome.DrawMutedText($"Time: {_studioTime:0.00}s / {timeline.DurationSeconds:0.00}s");
            ImGui.Checkbox("Repeat preview", ref _studioRepeatPreview);
            if (ImGui.IsItemHovered()) ImGui.SetTooltip("Repeats the preview only. It does not change how the saved animation plays in-game.");
            ImGui.Checkbox("Play selected range only",ref _studioPlayRange);
            ImGui.SetNextItemWidth(-1);
            ImGui.SliderFloat("##StudioPlaybackRate", ref _studioPlaybackRate, .25f, 2f, "Preview speed %.2fx");
        }

        using (ImRaii.Disabled(_studioBusy || _studioPlaying))
        {
            DrawStudioRange(timeline);
            DrawStudioPose(timeline);
            DrawStudioSave(session);
        }
        if (_studioBusy) RavaFitUiChrome.DrawMutedText("Preparing your edited animation...");
        DrawMessage();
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
        _studioTime += (float)Math.Clamp(now-_studioLastTick,0,.25) * _studioPlaybackRate;
        _studioLastTick = now;
        var start=_studioPlayRange ? timeline.TimeOfFrame(_studioRangeStart) : 0f;
        var end=_studioPlayRange ? timeline.TimeOfFrame(_studioRangeEnd) : timeline.DurationSeconds;
        if (_studioTime < start) _studioTime=start;
        if (_studioTime >= end)
        {
            if (_studioRepeatPreview && end > start) _studioTime=start+(_studioTime-start)%(end-start);
            else { _studioTime=end; _studioPlaying=false; }
        }
        _studioFrame = timeline.FrameAt(_studioTime);
    }

    private void DrawStudioRange(EditableAnimationTimeline timeline)
    {
        RavaFitUiChrome.DrawSectionTitle("Edit timing", "Choose a range by frame, then trim it or remove it.");
        using var card = RavaFitUiChrome.BeginCard("##StudioTiming");
        int last = Math.Max(0,timeline.FrameCount-1);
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
        RavaFitUiChrome.DrawSectionTitle("Edit pose", "Choose a bone and change its pose at the selected frame.");
        using var card = RavaFitUiChrome.BeginCard("##StudioPose");
        if (timeline.TrackCount==0) return;
        _studioTrack=Math.Clamp(_studioTrack,0,timeline.TrackCount-1);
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
                var visible=Enumerable.Range(0,timeline.TrackCount).Where(i=>timeline.TrackBoneIndices[i]>=0&&TrackName(i).Contains(_studioBoneSearch,StringComparison.OrdinalIgnoreCase)).ToArray();
                DrawPinnedSearchResults("##StudioBoneResults",visible.Length,()=>
                {
                    foreach(var i in visible)
                        if(SelectComboOption($"{TrackName(i)}##bone{i}",i==_studioTrack)) { _studioTrack=i; _studioDraftTrack=-1; }
                });
            }
        }
        if(timeline.TrackBoneIndices[_studioTrack]<0) return;
        if(_studioDraftFrame!=_studioFrame||_studioDraftTrack!=_studioTrack)
        {
            var pose=timeline.GetPose(_studioFrame,_studioTrack);
            _studioTranslation=pose.Translation;
            _studioRotation=EulerDegrees(pose.Rotation);
            _studioDraftFrame=_studioFrame;_studioDraftTrack=_studioTrack;
        }
        RavaFitUiChrome.DrawMutedText($"Frame {_studioFrame+1}");
        ImGui.SetNextItemWidth(-1);
        ImGui.DragFloat3("##StudioBoneLocation",ref _studioTranslation,.002f);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Position relative to the parent bone in game units.");
        RavaFitUiChrome.DrawMutedText("Position (X / Y / Z)");
        ImGui.SetNextItemWidth(-1);
        ImGui.DragFloat3("##StudioBoneRotation",ref _studioRotation,.5f);
        if(ImGui.IsItemHovered()) ImGui.SetTooltip("Local rotation in degrees. Apply changes to this frame only.");
        RavaFitUiChrome.DrawMutedText("Rotation (pitch / yaw / roll)");
        if(ImGui.Button("Apply pose to this frame",new Vector2(-1,0)))
        {
            var prior=timeline.GetPose(_studioFrame,_studioTrack);
            var r=_studioRotation*MathF.PI/180f;
            var pose=prior with { Translation=_studioTranslation, Rotation=Quaternion.CreateFromYawPitchRoll(r.Y,r.X,r.Z) };
            EditStudio(t=>t.SetPose(_studioFrame,_studioTrack,pose),false);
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
        var from=redo?_studioRedo:_studioUndo;
        var to=redo?_studioUndo:_studioRedo;
        if(from.Count==0)return;
        AddStudioHistory(to,session.Timeline.Clone());
        session.Timeline=from[^1];from.RemoveAt(from.Count-1);_studioEditRevision++;_studioPhysicsPreview=null;
        _studioRangeStart=0;_studioRangeEnd=Math.Max(0,session.Timeline.FrameCount-1);SeekStudio(session.Timeline,0);
        _studioDirty=true;
    }

    private void DrawStudioSave(EditableAnimationSession session)
    {
        RavaFitUiChrome.DrawSectionTitle("Finish animation");
        using var card=RavaFitUiChrome.BeginCard("##StudioSave");
        DrawResponsiveSegmentTabs([
            ("Undo",false,(Action)(()=>UndoStudio(false))),
            ("Redo",false,(Action)(()=>UndoStudio(true))),
            ("Reset edits",false,(Action)(()=>EditStudio(t=>t.Reset(),true)))
        ],100f);
        var previousPhysics = (_studioSkirt,_studioTail);
        EditAnimationCheck("Add skirt physics to animation",ref _studioSkirt,"Adds natural skirt movement using the animation's actual legs and hips.");
        EditAnimationCheck("Add tail physics to animation",ref _studioTail,"Adds smooth tail movement when the character has compatible tail bones.");
        if (previousPhysics != (_studioSkirt,_studioTail)) { _studioPhysicsPreview=null; _studioEditRevision++; }
        if (_studioSkirt || _studioTail)
        {
            if (ImGui.Button("Preview physics",new Vector2(-1,0))) StartStudioPhysicsPreview(session);
            if (_studioPhysicsPreview is not null)
                RavaFitUiChrome.DrawMutedText("Previewing generated skirt/tail movement.");
        }
        if(!session.IsLoop)_studioSeamless=false;
        using(ImRaii.Disabled(!session.IsLoop))
            ImGui.Checkbox("Make loop seamless",ref _studioSeamless);
        if(ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled)) ImGui.SetTooltip(session.IsLoop
            ?"Analyses pose and velocity over multiple frames, then blends the best repeating section."
            :"To make a one-shot animation repeat, port it to a repeating emote first.");
        RavaFitUiChrome.DrawMutedWrappedText("Saving creates a new mod. Your original animation remains untouched.");
        using(ImRaii.Disabled(!session.CanSave||_plugin.AnimationPort.Busy||!(_studioDirty||_studioSkirt||_studioTail||_studioSeamless)))
            if(ImGui.Button("Save edited animation",new Vector2(-1,34f*ImGuiHelpers.GlobalScale)))StartStudioSave(session);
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

    private void DrawStudioCharacterPreview(EditableAnimationTimeline timeline,IReadOnlyList<AnimationPose> pose,float height)
    {
        if (_studioPreview is null)
        {
            RavaFitUiChrome.DrawMutedWrappedText("Character preview is not loaded.");
            return;
        }
        static AnimationRetargetMath.Pose Convert(AnimationPose p)=>new(p.Translation,p.Rotation,p.Scale);
        _studioPreview.Draw(height,timeline.BoneNames.Select(n=>n??"").ToArray(),
            timeline.ParentIndices.Select(p=>(int)p).ToArray(),timeline.ReferencePose.Select(Convert).ToArray(),
            pose.Select(Convert).ToArray(),HashCode.Combine(_studioEditRevision,BitConverter.SingleToInt32Bits(_studioTime)),_studioPlaying);
    }

    private void CloseStudio()
    {
        _studioPlaying=false;_studioSession=null;_studioPhysicsPreview=null;_studioUndo.Clear();_studioRedo.Clear();_studioDirty=false;_studioPlayRange=false;
        ResetStudioCharacterPreview();
        RequestScrollTop();
    }
}
