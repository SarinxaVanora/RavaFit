using System.Numerics;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Core.Animation;

/// <summary>
/// Finds an actual repeatable movement cycle, comparing local poses, several
/// surrounding samples, angular/linear velocity and native relative foot
/// trajectories. When no good interior cycle exists, closes the original clip
/// through a short velocity-matched transition rather than snapping its ends.
/// Game timing is retained: a selected interior cycle is repeated/resampled
/// within the original duration. This does not change the game's action mode.
/// </summary>
public static class AnimationLoopBuilder
{
    public sealed record Rig(IReadOnlyList<string?> Names, IReadOnlyList<short> Parents,
        IReadOnlyList<Pose> Rest, IReadOnlyList<short> Tracks, bool Additive = false);
    public sealed record Result(Pose[] Frames, float[] Floats, int FrameCount, int Start, int End,
        int Cycles, int BridgeFrames, bool InPlaceRoot, float SeamCost, float WholeClipCost);
    private readonly record struct Window(int Start, int End, float Cost, int Cycles);
    private readonly record struct World(Vector3 P, Quaternion Q, Vector3 S);
    private readonly record struct Foot(Vector3 Relative, Vector3 World);

    public static Result Build(Pose[] input, float[] floats, int frameCount, int trackCount, int floatTrackCount,
        float duration, Rig? rig = null, bool allowInteriorWindow = true)
    {
        if (frameCount < 1 || trackCount < 1 || floatTrackCount < 0
            || input.Length != checked(frameCount * trackCount)
            || floats.Length != checked(frameCount * floatTrackCount)
            || duration <= 0 || !float.IsFinite(duration)
            || input.Any(p => !Finite(p.Translation) || !Finite(p.Scale) || !Finite(p.Rotation)
                || p.Rotation.LengthSquared() < 1e-12f)
            || floats.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("The animation does not have valid sampled motion to repeat.");
        if (frameCount == 1 || IsStatic(input, trackCount, frameCount, floats, floatTrackCount))
            return new(input, floats, frameCount, 0, frameCount - 1, 1, 0, false, 0, 0);
        if (input.Length > 6_000_000)
            throw new InvalidDataException("The animation exceeds the supported repeat sample budget.");

        var originalCount = frameCount;
        // A very short non-static clip needs at least enough control samples
        // for a smooth start, bridge and matching end derivative. Upsampling
        // does not change the authored duration or external event timing.
        if (frameCount < 8)
        {
            frameCount = 1 + (int)Math.Ceiling(7.0 / (frameCount - 1)) * (frameCount - 1);
            input = Resample(input, trackCount, originalCount, frameCount);
            floats = ResampleFloats(floats, floatTrackCount, originalCount, frameCount);
        }

        var dt = duration / (frameCount - 1);
        if (dt < 1e-5f || dt > 10f) throw new InvalidDataException("The animation sample timing cannot be interpreted safely.");
        var validRig = rig is not null && rig.Tracks.Count == trackCount && !rig.Additive
            && rig.Names.Count == rig.Parents.Count && rig.Names.Count == rig.Rest.Count
            && rig.Tracks.All(i => i >= -1 && i < rig.Names.Count);
        var rootTrack = validRig ? FindRootTrack(rig!, input, frameCount, trackCount) : -1;
        var selectedTracks = TrackWeights(validRig ? rig : null, trackCount);
        var feet = validRig ? BuildFeet(rig!, input, frameCount, trackCount, rootTrack) : [];
        var trackWeight = selectedTracks.Sum(s => s.Weight);
        var footFloors = feet.Select(trajectory => trajectory.Min(f => f.World.Y)).ToArray();
        var step = Math.Max(1, (frameCount - 1) / 72);
        var horizon = Math.Clamp((int)MathF.Round(.065f / dt), 1, 3);
        var energy = new float[frameCount];
        for (var frame = 1; frame < frameCount; frame++)
        {
            var sum = 0f;
            foreach (var (track, weight) in selectedTracks)
                sum += weight * PoseCost(input[(frame - 1) * trackCount + track],
                    input[frame * trackCount + track], track == rootTrack);
            energy[frame] = energy[frame - 1] + sum / trackWeight;
        }
        var wholeEnergy = energy[^1] / (frameCount - 1);
        var minWindow = Math.Min(frameCount - 1, Math.Max(6, Math.Max((frameCount - 1) / 5, (int)MathF.Ceiling(.30f / dt))));
        var whole = Score(0, frameCount - 1);
        var best = whole;
        if (allowInteriorWindow && minWindow < frameCount - 1)
        {
            var boundaries = Enumerable.Range(0, (frameCount - 1) / step + 1)
                .Select(i => i * step).Append(frameCount - 1).Distinct().ToArray();
            foreach (var start in boundaries)
            foreach (var end in boundaries)
            {
                if (end - start < minWindow) continue;
                var trial = Score(start, end);
                if (trial.Cost < best.Cost) best = trial;
            }
            // Refine the provisional best on real sampled frames, not merely
            // the coarse search grid. Deterministic bounded neighbourhood.
            var coarse = best;
            var radius = Math.Min(step, 10);
            for (var start = Math.Max(0, coarse.Start - radius); start <= Math.Min(frameCount - 1, coarse.Start + radius); start++)
            for (var end = Math.Max(start + minWindow, coarse.End - radius); end <= Math.Min(frameCount - 1, coarse.End + radius); end++)
            {
                var trial = Score(start, end);
                if (trial.Cost < best.Cost) best = trial;
            }
            // Interior extraction changes which authored portion repeats. Use
            // it only for a materially better seam; small numerical gains do
            // not justify discarding the beginning/end of a one-shot motion.
            if (best.Cost > whole.Cost * .82f || whole.Cost - best.Cost < .012f) best = whole;
        }

        var cycleCount = best.End - best.Start + 1;
        var cycle = input.AsSpan(best.Start * trackCount, cycleCount * trackCount).ToArray();
        var cycleFloats = floats.AsSpan(best.Start * floatTrackCount, cycleCount * floatTrackCount).ToArray();
        bool inPlaceRoot = false;
        if (rootTrack >= 0)
        {
            // A repeating emote needs an in-place local root. Remove only the
            // accumulated horizontal drift of that native root control; retain
            // authored vertical motion, step oscillations and all other joints.
            var drift = cycle[(cycleCount - 1) * trackCount + rootTrack].Translation - cycle[rootTrack].Translation;
            drift.Y = 0;
            if (drift.LengthSquared() > 1e-6f)
            {
                inPlaceRoot = true;
                for (var frame = 1; frame < cycleCount; frame++)
                {
                    var i = frame * trackCount + rootTrack;
                    cycle[i] = cycle[i] with { Translation = cycle[i].Translation - drift * (frame / (float)(cycleCount - 1)) };
                }
            }
        }

        var bridge = Math.Clamp(Math.Max(4, (int)MathF.Round(.23f / dt)), 4, cycleCount - 2);
        bridge = Math.Min(bridge, Math.Max(4, (int)MathF.Ceiling((cycleCount - 1) * .25f)));
        // If the seam already agrees in pose AND sampled derivative, keep the
        // exact original cycle. No needless transition is introduced.
        if (IsClosed(cycle, cycleCount, trackCount) && IsClosedFloats(cycleFloats, cycleCount, floatTrackCount))
            bridge = 0;
        else
        {
            for (var track = 0; track < trackCount; track++) ClosePoseTrack(cycle, cycleCount, trackCount, track, bridge);
            for (var track = 0; track < floatTrackCount; track++) CloseFloatTrack(cycleFloats, cycleCount, floatTrackCount, track, bridge);
        }
        var output = Tile(cycle, cycleCount, trackCount, frameCount, best.Cycles);
        var outputFloats = TileFloats(cycleFloats, cycleCount, floatTrackCount, frameCount, best.Cycles);
        // Preserve exact sampled wrap velocity even when the chosen repeat
        // window was resampled to the original game timing.
        if (best.Start != 0 || best.End != frameCount - 1 || !IsClosed(output, frameCount, trackCount))
            for (var track = 0; track < trackCount; track++) MatchWrapVelocity(output, frameCount, trackCount, track);
        if (best.Start != 0 || best.End != frameCount - 1 || !IsClosedFloats(outputFloats, frameCount, floatTrackCount))
            for (var track = 0; track < floatTrackCount; track++) MatchWrapVelocity(outputFloats, frameCount, floatTrackCount, track);
        if (output.Any(p => !Finite(p.Translation) || !Finite(p.Scale) || !Finite(p.Rotation))
            || outputFloats.Any(x => !float.IsFinite(x))
            || (input.All(p => p.Scale.X > 0 && p.Scale.Y > 0 && p.Scale.Z > 0)
                && output.Any(p => p.Scale.X <= 0 || p.Scale.Y <= 0 || p.Scale.Z <= 0)))
            throw new InvalidDataException("The repeat transition would produce invalid transforms.");

        return new(output, outputFloats, frameCount, best.Start, best.End, best.Cycles, bridge,
            inPlaceRoot, best.Cost, whole.Cost);

        Window Score(int start, int end)
        {
            var length = end - start;
            var cycles = Math.Clamp((int)MathF.Round((frameCount - 1f) / length), 1,
                Math.Max(1, Math.Min(8, (frameCount - 1) / 6)));
            var rate = length * cycles / (frameCount - 1f);
            // Avoid choosing a convenient stationary pause which discards
            // the very movement the user selected.
            var movement = (energy[end] - energy[start]) / length;
            var idlePenalty = wholeEnergy > 1e-5f ? .8f * Math.Max(0, .45f - movement / wholeEnergy) : 0f;
            var cost = 0f;
            foreach (var (track, weight) in selectedTracks)
            {
                var a = input[start * trackCount + track];
                var b = input[end * trackCount + track];
                var v0 = Derivative(start, track);
                var v1 = Derivative(end, track);
                var deltaVelocity = v0.T - v1.T;
                if (track == rootTrack) deltaVelocity.Y *= 1.3f;
                var velocityCost = 4f * deltaVelocity.Length() + Vector3.Distance(v0.R, v1.R);
                var context = 0f; var used = 0;
                for (var offset = -horizon; offset <= horizon; offset++)
                {
                    if (start + offset < 0 || end + offset >= frameCount) continue;
                    context += PoseCost(input[(start + offset) * trackCount + track],
                        input[(end + offset) * trackCount + track], track == rootTrack);
                    used++;
                }
                var continuity = 0f; var compared = 0;
                for (var o = 1; o <= horizon && start + o <= end - o; o++)
                {
                    var ahead = input[(start + o) * trackCount + track];
                    var behind = input[(end - o) * trackCount + track];
                    continuity += 4f * Vector3.Distance(ahead.Translation - a.Translation, b.Translation - behind.Translation)
                        + Vector3.Distance(RotationVector(Quaternion.Inverse(Normalize(a.Rotation)) * Normalize(ahead.Rotation)),
                            RotationVector(Quaternion.Inverse(Normalize(behind.Rotation)) * Normalize(b.Rotation)));
                    compared++;
                }
                cost += weight * (.6f * PoseCost(a, b, track == rootTrack)
                    + .4f * context / Math.Max(1, used) + 1.8f * horizon * velocityCost + continuity / Math.Max(1, compared));
            }
            var footCost = 0f;
            for (var foot = 0; foot < feet.Length; foot++)
            {
                var trajectory = feet[foot];
                var p0 = trajectory[start]; var p1 = trajectory[end];
                var v0 = (trajectory[Math.Min(start + 1, frameCount - 1)].Relative
                    - trajectory[Math.Max(0, start - 1)].Relative) / Math.Max(1, Math.Min(start + 1, frameCount - 1) - Math.Max(0, start - 1));
                var v1 = (trajectory[Math.Min(end + 1, frameCount - 1)].Relative
                    - trajectory[Math.Max(0, end - 1)].Relative) / Math.Max(1, Math.Min(end + 1, frameCount - 1) - Math.Max(0, end - 1));
                var footFloor = footFloors[foot];
                var contact0 = p0.World.Y - footFloor < .035f;
                var contact1 = p1.World.Y - footFloor < .035f;
                footCost += 4f * Vector3.Distance(p0.Relative, p1.Relative)
                    + 6f * horizon * Vector3.Distance(v0, v1) + (contact0 == contact1 ? 0f : .4f);
            }
            return new(start, end, cost / trackWeight + .3f * footCost / Math.Max(1, feet.Length)
                + .13f * (1f - length / (frameCount - 1f)) + .16f * MathF.Abs(MathF.Log(rate)) + idlePenalty, cycles);
        }

        (Vector3 T, Vector3 R) Derivative(int frame, int track)
        {
            var a = Math.Max(0, frame - 1); var b = Math.Min(frameCount - 1, frame + 1);
            var p = input[a * trackCount + track]; var q = input[b * trackCount + track];
            var divisor = Math.Max(1, b - a);
            return ((q.Translation - p.Translation) / divisor,
                RotationVector(Quaternion.Inverse(Normalize(p.Rotation)) * Normalize(q.Rotation)) / divisor);
        }
    }

    private static (int Track, float Weight)[] TrackWeights(Rig? rig, int count)
    {
        return Enumerable.Range(0, count).Select(track =>
        {
            var name = rig is not null && rig.Tracks[track] >= 0 ? rig.Names[rig.Tracks[track]]?.ToLowerInvariant() ?? "" : "";
            float weight = name is "n_root" or "j_kosi" or "j_sebo_a" ? 3f
                : name.StartsWith("j_asi_") || name.StartsWith("j_ude_") || name.StartsWith("j_kubi") ? 2f
                : name.StartsWith("j_te") || name.StartsWith("j_kao") ? .65f : 1f;
            return (Track: track, Weight: weight);
        }).OrderByDescending(row => row.Weight).ThenBy(row => row.Track).Take(64).ToArray();
    }

    private static int FindRootTrack(Rig rig, Pose[] frames, int count, int width)
    {
        // Prefer the real hierarchy root with horizontal movement. A pelvis
        // translation can carry the trajectory when the rig root is unbound.
        var candidates = Enumerable.Range(0, width).Where(track => rig.Tracks[track] >= 0)
            .Where(track => rig.Parents[rig.Tracks[track]] < 0
                || rig.Names[rig.Tracks[track]] is "n_root" or "j_kosi").ToArray();
        return candidates.OrderByDescending(track =>
        {
            var origin = frames[track].Translation; float max = 0;
            for (var f = 0; f < count; f++)
            {
                var d = frames[f * width + track].Translation - origin; d.Y = 0;
                max = MathF.Max(max, d.LengthSquared());
            }
            return max;
        }).DefaultIfEmpty(-1).First();
    }

    private static Foot[][] BuildFeet(Rig rig, Pose[] frames, int count, int width, int rootTrack)
    {
        var names = rig.Names;
        var feet = Enumerable.Range(0, names.Count).Where(i => names[i]?.ToLowerInvariant() is
            "j_asi_d_l" or "j_asi_d_r" or "j_asi_e_l" or "j_asi_e_r" or "j_asi_toe_l" or "j_asi_toe_r")
            .Distinct().Take(4).ToArray();
        if (feet.Length == 0) return [];
        var order = new List<int>(); var state = new byte[names.Count];
        bool Visit(int i)
        {
            if (state[i] == 2) return true;
            if (state[i] == 1) return false;
            state[i] = 1;
            int parent = rig.Parents[i];
            if (parent >= names.Count || (parent >= 0 && !Visit(parent))) return false;
            state[i] = 2; order.Add(i); return true;
        }
        for (var i = 0; i < names.Count; i++) if (!Visit(i)) return [];
        var result = feet.Select(_ => new Foot[count]).ToArray();
        var world = new World[names.Count];
        var locals = rig.Rest.ToArray();
        var rootBone = rootTrack >= 0 ? rig.Tracks[rootTrack] : -1;
        for (var f = 0; f < count; f++)
        {
            for (var t = 0; t < width; t++) if (rig.Tracks[t] >= 0) locals[rig.Tracks[t]] = frames[f * width + t];
            foreach (var bone in order)
            {
                var l = locals[bone]; var p = rig.Parents[bone];
                if (p < 0) world[bone] = new(l.Translation, Normalize(l.Rotation), l.Scale);
                else
                {
                    var parent = world[p];
                    world[bone] = new(parent.P + Vector3.Transform(l.Translation * parent.S, parent.Q),
                        Normalize(parent.Q * l.Rotation), parent.S * l.Scale);
                }
            }
            var origin = rootBone >= 0 ? world[rootBone].P : Vector3.Zero;
            origin.Y = 0;
            for (var j = 0; j < feet.Length; j++)
            {
                var p = world[feet[j]].P;
                result[j][f] = new(p - origin, p);
            }
        }
        return result;
    }

    private static float PoseCost(Pose a, Pose b, bool root)
    {
        var displacement = a.Translation - b.Translation;
        if (root) { displacement.X = 0; displacement.Z = 0; }
        return 5f * displacement.Length()
            + RotationVector(Quaternion.Inverse(Normalize(a.Rotation)) * Normalize(b.Rotation)).Length()
            + .5f * Vector3.Distance(a.Scale, b.Scale);
    }

    private static void ClosePoseTrack(Pose[] frames, int count, int width, int track, int bridge)
    {
        var start = count - 1 - bridge;
        var a = frames[start * width + track];
        var previous = frames[(start - 1) * width + track];
        var end = frames[track];
        var next = frames[width + track];
        var initialVelocity = a.Translation - previous.Translation;
        var endVelocity = next.Translation - end.Translation;
        var initialAngular = RotationVector(Quaternion.Inverse(Normalize(previous.Rotation)) * Normalize(a.Rotation));
        var endAngular = RotationVector(Quaternion.Inverse(Normalize(end.Rotation)) * Normalize(next.Rotation));
        var left = new Pose(a.Translation + initialVelocity, Normalize(a.Rotation * Exp(initialAngular)),
            a.Scale + (a.Scale - previous.Scale));
        var right = new Pose(end.Translation - endVelocity, Normalize(end.Rotation * Exp(-endAngular)),
            end.Scale - (next.Scale - end.Scale));
        var span = bridge - 2;
        frames[(start + 1) * width + track] = left;
        for (var i = 1; i < span; i++)
        {
            float t = i / (float)span;
            var q0 = left.Rotation;
            var q1 = Normalize(q0 * Exp(ClampRotation(initialAngular * (span / 3f))));
            var q3 = right.Rotation;
            var q2 = Normalize(q3 * Exp(ClampRotation(-endAngular * (span / 3f))));
            var q = Bezier(q0, q1, q2, q3, t);
            frames[(start + 1 + i) * width + track] = new(
                Hermite(left.Translation, right.Translation, initialVelocity * span, endVelocity * span, t),
                q, Hermite(left.Scale, right.Scale, (a.Scale - previous.Scale) * span, (next.Scale - end.Scale) * span, t));
        }
        frames[(count - 2) * width + track] = right;
        frames[(count - 1) * width + track] = end;
    }

    private static void MatchWrapVelocity(Pose[] frames, int count, int width, int track)
    {
        var first = frames[track]; var next = frames[width + track];
        var angular = RotationVector(Quaternion.Inverse(Normalize(first.Rotation)) * Normalize(next.Rotation));
        frames[(count - 2) * width + track] = new(first.Translation - (next.Translation - first.Translation),
            Normalize(first.Rotation * Exp(-angular)), first.Scale - (next.Scale - first.Scale));
        frames[(count - 1) * width + track] = first;
    }

    private static void CloseFloatTrack(float[] frames, int count, int width, int track, int bridge)
    {
        int start = count - 1 - bridge;
        float a = frames[start * width + track], b = frames[track];
        float v0 = a - frames[(start - 1) * width + track], v1 = frames[width + track] - b;
        float left = a + v0, right = b - v1;
        int span = bridge - 2;
        for (var i = 0; i <= span; i++)
            frames[(start + 1 + i) * width + track] = Hermite(left, right, v0 * span, v1 * span, i / (float)span);
        frames[(count - 1) * width + track] = b;
    }

    private static void MatchWrapVelocity(float[] frames, int count, int width, int track)
    {
        frames[(count - 2) * width + track] = 2 * frames[track] - frames[width + track];
        frames[(count - 1) * width + track] = frames[track];
    }

    private static bool IsClosed(Pose[] frames, int count, int width)
    {
        for (var t = 0; t < width; t++)
        {
            var a = frames[t]; var b = frames[width + t];
            var z = frames[(count - 1) * width + t]; var y = frames[(count - 2) * width + t];
            if (PoseCost(a, z, false) > 1e-5f
                || ((b.Translation - a.Translation) - (z.Translation - y.Translation)).Length() > 1e-5f
                || Vector3.Distance(RotationVector(Quaternion.Inverse(Normalize(a.Rotation)) * Normalize(b.Rotation)),
                    RotationVector(Quaternion.Inverse(Normalize(y.Rotation)) * Normalize(z.Rotation))) > 1e-5f
                || ((b.Scale - a.Scale) - (z.Scale - y.Scale)).Length() > 1e-5f) return false;
        }
        return true;
    }

    private static bool IsClosedFloats(float[] frames, int count, int width)
    {
        for (var t = 0; t < width; t++)
            if (MathF.Abs(frames[t] - frames[(count - 1) * width + t]) > 1e-6f
                || MathF.Abs((frames[width + t] - frames[t]) - (frames[(count - 1) * width + t] - frames[(count - 2) * width + t])) > 1e-6f)
                return false;
        return true;
    }

    private static bool IsStatic(Pose[] frames, int width, int count, float[] floats, int floatWidth)
    {
        for (var f = 1; f < count; f++)
        {
            for (var t = 0; t < width; t++) if (PoseCost(frames[t], frames[f * width + t], false) > 1e-6f) return false;
            for (var t = 0; t < floatWidth; t++) if (MathF.Abs(floats[t] - floats[f * floatWidth + t]) > 1e-6f) return false;
        }
        return true;
    }

    private static Pose[] Resample(Pose[] data, int width, int from, int to) => Tile(data, from, width, to, 1);
    private static float[] ResampleFloats(float[] data, int width, int from, int to) => TileFloats(data, from, width, to, 1);

    private static Pose[] Tile(Pose[] source, int from, int width, int to, int cycles)
    {
        if (from == to && cycles == 1) return source;
        var result = new Pose[checked(to * width)];
        for (var frame = 0; frame < to; frame++)
        {
            double phase = frame == to - 1 ? 1 : (frame * (double)cycles / (to - 1)) % 1.0;
            double native = phase * (from - 1);
            int a = Math.Min(from - 1, (int)native), b = Math.Min(from - 1, a + 1);
            float t = (float)(native - a);
            for (var track = 0; track < width; track++)
            {
                var x = source[a * width + track]; var y = source[b * width + track];
                result[frame * width + track] = t == 0 ? x : new(
                    Vector3.Lerp(x.Translation, y.Translation, t), Slerp(x.Rotation, y.Rotation, t), Vector3.Lerp(x.Scale, y.Scale, t));
            }
        }
        return result;
    }

    private static float[] TileFloats(float[] source, int from, int width, int to, int cycles)
    {
        if (from == to && cycles == 1) return source;
        var result = new float[checked(to * width)];
        for (var frame = 0; frame < to; frame++)
        {
            double phase = frame == to - 1 ? 1 : (frame * (double)cycles / (to - 1)) % 1.0;
            double native = phase * (from - 1);
            int a = Math.Min(from - 1, (int)native), b = Math.Min(from - 1, a + 1);
            float t = (float)(native - a);
            for (var track = 0; track < width; track++)
            {
                float x = source[a * width + track], y = source[b * width + track];
                result[frame * width + track] = x + (y - x) * t;
            }
        }
        return result;
    }

    private static Quaternion Normalize(Quaternion q) => Quaternion.Normalize(q);
    private static Quaternion Slerp(Quaternion a, Quaternion b, float t) => Normalize(Quaternion.Slerp(Normalize(a), Normalize(b), t));
    private static Quaternion Bezier(Quaternion a, Quaternion b, Quaternion c, Quaternion d, float t)
        => Slerp(Slerp(Slerp(a, b, t), Slerp(b, c, t), t), Slerp(Slerp(b, c, t), Slerp(c, d, t), t), t);
    private static Vector3 ClampRotation(Vector3 v) => v.Length() > MathF.PI / 2f ? Vector3.Normalize(v) * (MathF.PI / 2f) : v;
    private static Vector3 RotationVector(Quaternion q)
    {
        q = Normalize(q);
        if (q.W < 0) q = new(-q.X, -q.Y, -q.Z, -q.W);
        var v = new Vector3(q.X, q.Y, q.Z);
        var length = v.Length();
        return length < 1e-8f ? 2f * v : v * (2f * MathF.Atan2(length, Math.Clamp(q.W, -1f, 1f)) / length);
    }
    private static Quaternion Exp(Vector3 v)
    {
        float angle = v.Length();
        return angle < 1e-8f ? Quaternion.Identity : Quaternion.CreateFromAxisAngle(v / angle, angle);
    }
    private static Vector3 Hermite(Vector3 a, Vector3 b, Vector3 m0, Vector3 m1, float t)
        => a * (2 * t * t * t - 3 * t * t + 1) + m0 * (t * t * t - 2 * t * t + t)
            + b * (-2 * t * t * t + 3 * t * t) + m1 * (t * t * t - t * t);
    private static float Hermite(float a, float b, float m0, float m1, float t)
        => a * (2 * t * t * t - 3 * t * t + 1) + m0 * (t * t * t - 2 * t * t + t)
            + b * (-2 * t * t * t + 3 * t * t) + m1 * (t * t * t - t * t);
    private static bool Finite(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
    private static bool Finite(Quaternion q) => float.IsFinite(q.X) && float.IsFinite(q.Y) && float.IsFinite(q.Z) && float.IsFinite(q.W);
}
