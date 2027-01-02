using System.Buffers.Binary;

namespace RavaFit.Core.Animation;

/// <summary>Change the duration of a single uncomplicated local playback
/// timeline. Unknown commands, delayed actors, events and conditions are
/// intentionally not interpreted or silently lost.</summary>
public static class PapEditableTiming
{
    public static bool CanResize(ReadOnlySpan<byte> footer,string lookup)
    {
        try { _ = Resize(footer,lookup,1f); return true; }
        catch (InvalidDataException) { return false; }
        catch (ArgumentOutOfRangeException) { return false; }
    }

    public static byte[] Resize(ReadOnlySpan<byte> footer,string lookup,float seconds)
    {
        if (!float.IsFinite(seconds) || seconds <= 0 || seconds * 30 > short.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(seconds));
        int frames = Math.Max(1,(int)MathF.Round(seconds*30));
        var result=footer.ToArray();
        if (result.Length<12 || U32(0)!=0x424c4d54 || I32(8)!=5) throw Unsupported();
        int size=I32(4), cursor=12, header=-1,actor=-1,track=-1,command=-1;
        if(size<12 || size>result.Length) throw Unsupported();
        var seen=new HashSet<uint>();
        for(int i=0;i<5;i++)
        {
            if(cursor>size-8) throw Unsupported();
            var magic=U32(cursor); int length=I32(cursor+4);
            if(length<8 || length>size-cursor || !seen.Add(magic)) throw Unsupported();
            switch(magic)
            {
                case 0x48444d54 when length==16: header=cursor; break;
                case 0x4c414d54 when length==16: break;
                case 0x43414d54 when length==28: actor=cursor; break;
                case 0x52544d54 when length==24: track=cursor; break;
                case 0x39303043 when length==24: command=cursor; break;
                default: throw Unsupported();
            }
            cursor+=length;
        }
        if(header<0 || actor<0 || track<0 || command<0
            || I16(header+10)!=0 || I32(actor+12)!=0 || I16(track+10)!=0
            || I32(track+20)!=0 || I16(command+10)!=0
            || !PapTimelineBinding.ReadAnimationReferences(result,1).SequenceEqual(new[]{lookup},StringComparer.Ordinal))
            throw Unsupported();
        // Existing helper checks the reachable actor/track/command graph and
        // the exact local lookup. No command is discarded in this operation.
        _=PapStartupBypass.BuildTimeline(result,lookup);
        BinaryPrimitives.WriteInt16LittleEndian(result.AsSpan(header+12),(short)frames);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(command+12),frames);
        return result;

        uint U32(int p)=>BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(p));
        int I32(int p)=>BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(p));
        short I16(int p)=>BinaryPrimitives.ReadInt16LittleEndian(result.AsSpan(p));
    }
    private static InvalidDataException Unsupported()=>new("This animation uses a more complex game timeline; its timing cannot be changed safely.");
}
