using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using RavaFit.Core.Animation;
using RavaFit.Core.Models;

namespace RavaFit.Services.Animation;

internal sealed record EditableAnimationChoice(int ContainerIndex,string GamePath,string SourceReference,string DisplayName);

internal sealed class EditableAnimationSession
{
    internal EditableAnimationSession(PenumbraModInfo mod,EditableAnimationChoice choice,string sourceHash,
        IReadOnlyList<AnimationTargetSkeletonSnapshot> sourceRig,IReadOnlyList<AnimationTargetSkeletonSnapshot> targetRig,EditableAnimationTimeline timeline)
    {
        Mod=mod; Choice=choice; SourceHash=sourceHash; SourceRig=sourceRig; TargetRig=targetRig; Timeline=timeline;
    }
    internal PenumbraModInfo Mod {get;}
    public EditableAnimationChoice Choice {get;}
    internal string SourceHash {get;}
    internal IReadOnlyList<AnimationTargetSkeletonSnapshot> SourceRig {get;}
    internal IReadOnlyList<AnimationTargetSkeletonSnapshot> TargetRig {get;}
    public string SourceGamePath=>Choice.GamePath;
    public bool IsLoop=>AnimationEditPlan.IsLoop(SourceGamePath);
    public bool CanSave=>true;
    public EditableAnimationTimeline Timeline {get;set;}
}

internal sealed partial class AnimationPortService
{
    public IReadOnlyList<EditableAnimationChoice> GetEditableAnimationChoices(PenumbraModInfo mod,string gamePath)
        => AnimationEditPlan.EditableVariants(ReadMeta(mod),gamePath).Select(entry =>
        {
            var option=ReadString(entry.Container,"Name");
            var display=string.IsNullOrWhiteSpace(option)?"Default or option "+(entry.ContainerIndex+1):option!;
            return new EditableAnimationChoice(entry.ContainerIndex,entry.TargetPath,entry.Source.SourceReference,
                display+" • "+Path.GetFileName(entry.Source.SourceReference));
        }).ToArray();

    public Task<EditableAnimationSession> LoadEditableAnimationAsync(PenumbraModInfo mod,string gamePath,CancellationToken token=default)
    {
        var choices=GetEditableAnimationChoices(mod,gamePath);
        if(choices.Count!=1) throw new InvalidOperationException("Choose the exact animation option to edit.");
        return LoadEditableAnimationAsync(mod,choices[0],token);
    }

    public async Task<EditableAnimationSession> LoadEditableAnimationAsync(PenumbraModInfo mod,EditableAnimationChoice choice,CancellationToken token=default)
    {
        await _gate.WaitAsync(token).ConfigureAwait(false);
        Busy=true;
        try
        {
            var root=ReadMeta(mod);
            if(ReadInt(root,"FileVersion")!=4) throw new InvalidOperationException("Choose an installed animation mod.");
            var entry=ResolveEditorChoice(root,choice);
            var source=SafeResolve(mod.ModRoot,entry.Source.SourceReference);
            byte[] sourceBytes=await File.ReadAllBytesAsync(source,token).ConfigureAwait(false);
            var identity=ReadEditorSource(choice.GamePath,sourceBytes,mod);
            var header=identity.AuthoredHeader;
            var sourceRace=CharacterRaceCatalog.FromCode(identity.MappedRaceCode)!;
            var targetRace=CharacterRaceCatalog.FromCode(header.RaceCode)!;
            var cache=new Dictionary<string,IReadOnlyList<AnimationSkeletonCandidate>>(StringComparer.OrdinalIgnoreCase);
            var pair=await GetAutomaticSkeletonPairAsync(source,sourceRace,targetRace,cache,token).ConfigureAwait(false);
            var timeline=await _retargeter.LoadEditorTimelineAsync(source,pair.Source,pair.Target,header,token).ConfigureAwait(false);
            return new(mod,choice,Convert.ToHexString(SHA256.HashData(sourceBytes)),pair.Source,pair.Target,timeline);
        }
        finally {Busy=false;_gate.Release();}
    }

    public async Task<AnimationEditResult> SaveEditableAnimationAsync(EditableAnimationSession session,
        SecondaryMotionOptions physics=SecondaryMotionOptions.None,bool seamlessLoop=false,CancellationToken token=default)
    {
        if(seamlessLoop && !session.IsLoop) throw new InvalidOperationException("Port this animation to a repeating emote before making its loop seamless.");
        var timeline=session.Timeline.Clone(); // UI changes cannot race the native save.
        // Studio's loop builder excludes provably constant opaque markers and
        // reinserts their raw records. Use it instead of the older native-loop
        // path for these clips, before optional physics, as in normal export.
        await _gate.WaitAsync(token).ConfigureAwait(false);
        Busy=true;
        string? destination=null;
        bool created=false,registered=false;
        try
        {
            var mod=session.Mod;
            var choice=session.Choice;
            var root=ReadMeta(mod);
            var entry=ResolveEditorChoice(root,choice);
            var source=SafeResolve(mod.ModRoot,entry.Source.SourceReference);
            var sourceBytes=await File.ReadAllBytesAsync(source,token).ConfigureAwait(false);
            if(Convert.ToHexString(SHA256.HashData(sourceBytes))!=session.SourceHash)
                throw new InvalidDataException("This animation changed while the editor was open. Load it again before saving.");
            if(seamlessLoop && timeline.HasOpaqueControls)
            {
                await Task.Run(()=>timeline.MakeLoop(true),token).ConfigureAwait(false);
                seamlessLoop=false;
            }
            var header=ReadEditorSource(choice.GamePath,sourceBytes,mod).AuthoredHeader;
            var parent=Directory.GetParent(mod.ModRoot)?.FullName ?? throw new InvalidOperationException("The selected mod has no parent folder.");
            var baseName=SanitizeDirectoryName(Path.GetFileName(mod.ModRoot)+" - Edited animation");
            string name=mod.Name+" - Edited animation";
            destination=Path.Combine(parent,baseName);
            if(Directory.Exists(destination))
            {
                int counter=2;
                while(Directory.Exists(destination+" ("+counter+")"))counter++;
                destination+=" ("+counter+")"; name+=" ("+counter+")";
            }
            Progress=new(AnimationPortStage.Copying,.1f,"Copying original animation...");
            Directory.CreateDirectory(destination); created=true;
            CopyDirectory(mod.ModRoot,destination,token);
            var relative="ravafit/animationedit/"+Guid.NewGuid().ToString("N")+".pap";
            var output=SafeResolve(destination,relative);
            // Read from the copied original, recheck bytes, and write a new path
            // so another option using the same original file remains untouched.
            var copiedSource=SafeResolve(destination,entry.Source.SourceReference);
            if(Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(copiedSource,token).ConfigureAwait(false)))!=session.SourceHash)
                throw new InvalidDataException("The animation changed while copying. Reload it and try again.");
            Progress=new(AnimationPortStage.Converting,.5f,"Saving animation poses...");
            await _retargeter.SaveEditorTimelineAsync(copiedSource,output,session.SourceRig,session.TargetRig,header,timeline,token).ConfigureAwait(false);
            int skirt=0,tail=0;
            if(physics!=SecondaryMotionOptions.None || seamlessLoop)
            {
                var processed=output+".processed.pap";
                var result=await _retargeter.RewriteFileAsync(output,processed,session.TargetRig,session.TargetRig,header,header.RaceCode,
                    token,physics,isUpperBodyOverlay:IsUpperBodyPap(choice.GamePath),isLoop:session.IsLoop,seamlessLoop:seamlessLoop).ConfigureAwait(false);
                if(result.Status!=AnimationPapRewriteStatus.Converted
                    || (physics.HasFlag(SecondaryMotionOptions.Skirt) && result.SkirtTracks==0)
                    || (physics.HasFlag(SecondaryMotionOptions.Tail) && result.TailTracks==0))
                    throw new InvalidDataException("The requested animation movement could not be added safely.");
                skirt=result.SkirtTracks;tail=result.TailTracks;
                File.Move(processed,output,true);
            }
            AnimationEditPlan.SetGenerated(entry,relative);
            SetProperty(root,"Name",JsonValue.Create(name));
            SetProperty(root,"Identifier",JsonValue.Create(Guid.NewGuid().ToString("D")));
            SetProperty(root,"LastWrite",JsonValue.Create(DateTimeOffset.UtcNow.ToString("O")));
            SetProperty(root,"Description",JsonValue.Create((ReadString(root,"Description")??"")+"\n\nRavaFit edited copy of '"+mod.Name+"'. Original creator credit retained. Check permissions before sharing."));
            Progress=new(AnimationPortStage.Writing,.95f,"Adding edited animation...");
            var meta=Path.Combine(destination,"meta.json");
            await File.WriteAllTextAsync(meta,root.ToJsonString(new JsonSerializerOptions{WriteIndented=true}),token).ConfigureAwait(false);
            _=JsonNode.Parse(await File.ReadAllTextAsync(meta,token).ConfigureAwait(false));
            var add=await _penumbra.AddModAsync(Path.GetFileName(destination),token).ConfigureAwait(false);
            if(!add.Success)throw new InvalidOperationException("Penumbra could not add the edited animation.");
            registered=true;
            await _penumbra.RefreshAsync(token).ConfigureAwait(false);
            Progress=new(AnimationPortStage.Complete,1,"Done");
            return new(name,destination,0,skirt,tail,skirt+tail>0?1:0,0,seamlessLoop?1:0);
        }
        catch(Exception ex)
        {
            _log.Error(ex,"Could not save edited animation.");
            Progress=new(AnimationPortStage.Failed,1,"Failed");
            LastError=ex.Message;
            if(created&&!registered&&destination!=null)try{Directory.Delete(destination,true);}catch{}
            throw;
        }
        finally{Busy=false;_gate.Release();}
    }

    private static AnimationEditPlan.Edit ResolveEditorChoice(JsonObject root,EditableAnimationChoice choice)
        => AnimationEditPlan.EditableVariants(root,choice.GamePath).SingleOrDefault(entry=>entry.ContainerIndex==choice.ContainerIndex
            && entry.Source.SourceReference==choice.SourceReference)
            ?? throw new InvalidDataException("This animation option changed. Select it again.");

    private AnimationEditorSource.Identity ReadEditorSource(string path,byte[] sourceBytes,PenumbraModInfo mod)
    {
        var identity=AnimationEditorSource.Read(path,sourceBytes);
        var mapped=CharacterRaceCatalog.FromCode(identity.MappedRaceCode)!;
        var authored=CharacterRaceCatalog.FromCode(identity.AuthoredHeader.RaceCode)!;
        // A mod-local editing operation does not create a new race redirect.
        // Still enforce the same content guard for both authored and mapped
        // actors and any game-proven shared route.
        var table=_papLoadTable.Value;
        bool sharedLalafell=false;
        if(table is not null)
        {
            try { sharedLalafell=LoadsForLalafell(table.Resolve(identity.GamePath),table,identity.GamePath); }
            catch(InvalidDataException ex) { _log.Debug(ex,"The existing animation's optional shared route could not be resolved."); }
        }
        if((LalafellContentGuard.IsLalafell(mapped)||LalafellContentGuard.IsLalafell(authored)||sharedLalafell)
            && LalafellContentGuard.InspectAnimation(mod).Blocked)
            throw new InvalidOperationException("This animation cannot be edited for the selected character.");
        return identity;
    }
}
