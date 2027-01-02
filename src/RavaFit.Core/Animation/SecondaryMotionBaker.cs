using System.Numerics;
using Pose = RavaFit.Core.Animation.AnimationRetargetMath.Pose;

namespace RavaFit.Core.Animation;

[Flags]
public enum SecondaryMotionOptions
{
    None = 0,
    Skirt = 1,
    Tail = 2,
}

/// <summary>
/// Deterministic, rig-driven secondary bone motion. Simulates a damped inertial spring at each
/// articulated native skirt/tail bone using the actual sampled target animation, then bakes a
/// bounded local rotation offset. This is bone physics, not garment mesh collision simulation.
/// </summary>
public static class SecondaryMotionBaker
{
    public sealed record Result(short[] Tracks, Pose[] Frames, int[] ChangedSkirtTracks, int[] ChangedTailTracks)
    {
        public int AddedTracks(int originalCount) => Tracks.Length - originalCount;
    }

    private readonly record struct WorldPose(Vector3 Position, Quaternion Rotation, Vector3 Scale);
    private readonly record struct Candidate(int Bone, SecondaryMotionOptions Kind, int Depth, Vector3 LocalTip);
    private readonly record struct Leg(int Thigh, int Knee, float Radius);

    public static Result Bake(
        IReadOnlyList<string?> names, IReadOnlyList<short> parents, IReadOnlyList<Pose> referencePose,
        short[] tracks, Pose[] frames, int frameCount, float duration, SecondaryMotionOptions options, bool loop = false)
    {
        Result Unchanged() => new(tracks, frames, [], []);
        if (options == SecondaryMotionOptions.None || frameCount < 3 || duration <= 0 || !float.IsFinite(duration))
            return Unchanged();
        var boneCount = names.Count;
        if (boneCount == 0 || parents.Count != boneCount || referencePose.Count != boneCount)
            throw new InvalidDataException("Secondary bone motion requires the selected skeleton's complete native parent hierarchy and reference pose.");
        if (tracks.Length == 0 || frames.Length != checked(frameCount * tracks.Length)
            || tracks.Where(t => t >= 0).Distinct().Count() != tracks.Count(t => t >= 0) || tracks.Any(t => t < -1 || t >= boneCount))
            throw new InvalidDataException("Secondary bone motion received an invalid or ambiguous animation transform binding.");

        // Actual native hierarchy drives eligibility, not a fixed list of pelvis track names.
        // Upper-body overlay PAPs are excluded by the caller. A tail-only clip or a custom
        // animated attachment ancestor can still contain meaningful absolute tail motion.
        var order = RequiredPoseBones(names, parents, options);
        if (order.Length == 0) return Unchanged();
        var restWorld = EvaluateWorld(referencePose, parents, order, names);
        var slots = new Dictionary<int, int>();
        for (int i = 0; i < tracks.Length; i++) if (tracks[i] >= 0) slots[tracks[i]] = i;
        var candidates = FindCandidates(names, parents, order, restWorld, options);
        var closedLoop = loop && HasClosedPose(frames, tracks, frameCount, order.ToHashSet());
        if (candidates.Count == 0) return Unchanged();

        // Temporary candidate channels carry native target rest values only when the real clip
        // lacked a track. Unchanged temporary channels are never emitted.
        var expandedTracks = tracks.Select(static x => (int)x).ToList();
        foreach (var candidate in candidates)
            if (!slots.ContainsKey(candidate.Bone))
            {
                slots[candidate.Bone] = expandedTracks.Count;
                expandedTracks.Add(candidate.Bone);
            }
        int width = expandedTracks.Count;
        int poseCount = checked(frameCount * width);
        if (poseCount > 6_000_000)
            throw new InvalidDataException("Secondary bone motion exceeds the supported animation sample budget.");
        var samples = new Pose[poseCount];
        for (int frame = 0; frame < frameCount; frame++)
        {
            Array.Copy(frames, frame * tracks.Length, samples, frame * width, tracks.Length);
            for (int j = tracks.Length; j < width; j++)
                samples[frame * width + j] = referencePose[expandedTracks[j]];
        }

        var legs = new List<Leg>();
        foreach (var side in candidates.Any(c => c.Kind == SecondaryMotionOptions.Skirt)
                     ? new[] { "l", "r" } : Array.Empty<string>())
        {
            var thigh = Find(names, "j_asi_a_" + side);
            var knee = Find(names, "j_asi_c_" + side);
            if (knee < 0) knee = Find(names, "j_asi_b_" + side);
            if (thigh < 0 || knee < 0) continue;
            float length = Vector3.Distance(restWorld[thigh].Position, restWorld[knee].Position);
            if (length > 0.02f) legs.Add(new Leg(thigh, knee, length * 0.23f));
        }

        // Evaluate candidate trajectories after baking upstream selected bones, so downstream tail
        // and skirt segments inherit their actual parent's motion instead of moving independently.
        var changedSkirt = new List<int>();
        var changedTail = new List<int>();
        var restLocals = referencePose.ToArray();
        var local = new Pose[boneCount];
        var world = new WorldPose[boneCount];
        var tips = new Vector3[frameCount];
        var pivots = new Vector3[frameCount];
        var rotations = new Quaternion[frameCount];
        var legPush = new Vector3[frameCount];
        float dt = duration / (frameCount - 1);
        if (dt < 0.0001f || dt > 2f) throw new InvalidDataException("Secondary bone motion cannot safely integrate this clip's sample interval.");

        foreach (var candidate in candidates)
        {
            var idx = candidate.Bone;
            var slot = slots[idx];
            var restTip = RestTip(restWorld[idx], candidate.LocalTip);
            float length = Vector3.Distance(restTip, restWorld[idx].Position);
            if (length < 0.0001f) continue;
            for (var frame = 0; frame < frameCount; frame++)
            {
                // Start from reference pose for missing channels, then evaluate the real sampled
                // target local transforms in parent-first order.
                Array.Copy(restLocals, local, boneCount);
                for (var j = 0; j < width; j++) if (expandedTracks[j] >= 0) local[expandedTracks[j]] = samples[frame * width + j];
                EvaluateWorld(local, parents, order, world, names, frame);
                pivots[frame] = world[idx].Position;
                rotations[frame] = world[idx].Rotation;
                tips[frame] = RestTip(world[idx], candidate.LocalTip);
                legPush[frame] = Vector3.Zero;
                if (candidate.Kind == SecondaryMotionOptions.Skirt)
                {
                    // Skeleton-only leg clearance proxy. Only additional penetration versus
                    // bind pose supplies force; the base garment fit is not re-authored.
                    foreach (var leg in legs)
                    {
                        var restNearest = Nearest(restTip, restWorld[leg.Thigh].Position, restWorld[leg.Knee].Position);
                        float restOverlap = MathF.Max(0, leg.Radius - Vector3.Distance(restNearest, restTip));
                        var nearest = Nearest(tips[frame], world[leg.Thigh].Position, world[leg.Knee].Position);
                        var outward = tips[frame] - nearest;
                        float d = outward.Length();
                        float extra = MathF.Max(0, leg.Radius - d - restOverlap);
                        if (extra > 0 && d > 1e-5f) legPush[frame] += outward / d * extra;
                    }
                }
            }

            if (!tips.Any(point => Vector3.DistanceSquared(point, tips[0]) > 1e-10f)
                && !legPush.Any(force => Vector3.DistanceSquared(force, legPush[0]) > 1e-10f)) continue;

            // No motion means no added channels. Spring forcing comes solely from the
            // measured clip (tip acceleration + moving thigh proximity), never a canned sway.
            var changed = false;
            var offset = Vector3.Zero;
            var velocity = Vector3.Zero;
            float stiffnessHz = candidate.Kind == SecondaryMotionOptions.Tail
                ? 2.5f / (1f + candidate.Depth * 0.27f)
                : 3.4f / (1f + candidate.Depth * 0.16f);
            float omega = 2f * MathF.PI * stiffnessHz;
            float maxAngle = (candidate.Kind == SecondaryMotionOptions.Tail ? 24f : 18f) * MathF.PI / 180f;
            float damping = 0.72f * 2f * omega;
            float limit = length * MathF.Tan(maxAngle);
            int substeps = Math.Max(1, (int)MathF.Ceiling(dt / (1f / 120f)));
            float subdt = dt / substeps;
            Vector3 Drive(int frame, int previous, int next)
            {
                var acceleration = (tips[next] - 2f * tips[frame] + tips[previous]) / (dt * dt);
                // Limit impulses from low-rate or discontinuous source keys before integration.
                acceleration = ClampLength(acceleration, 120f * length);
                var drive = -acceleration * (candidate.Kind == SecondaryMotionOptions.Tail ? 0.75f : 0.45f)
                    + ClampLength(legPush[frame], limit) * (omega * omega);
                if (candidate.Kind == SecondaryMotionOptions.Tail)
                {
                    var g = new Vector3(0, -9.81f, 0);
                    var restDirection = Vector3.Normalize(restTip - restWorld[idx].Position);
                    var currentDirection = Vector3.Normalize(tips[frame] - pivots[frame]);
                    if (Finite(currentDirection))
                        drive += 0.35f * ((g - Vector3.Dot(g, currentDirection) * currentDirection)
                            - (g - Vector3.Dot(g, restDirection) * restDirection));
                }
                return drive;
            }
            void Integrate(Vector3 drive)
            {
                for (var sub = 0; sub < substeps; sub++)
                {
                    velocity += (drive - omega * omega * offset - damping * velocity) * subdt;
                    offset += velocity * subdt;
                    if (offset.LengthSquared() > limit * limit)
                    {
                        offset = ClampLength(offset, limit);
                        float along = Vector3.Dot(velocity, offset);
                        if (along > 0) velocity -= offset * (along / offset.LengthSquared());
                    }
                }
            }

            Vector3[]? cycle = null;
            if (closedLoop)
            {
                // The final sample duplicates the first authored pose. Integrate a circular
                // acceleration field and warm the spring to periodic equilibrium, rather than
                // forcing it to rest at the start of every dance repetition.
                var count = frameCount - 1;
                var drives = new Vector3[count];
                for (var frame = 0; frame < count; frame++)
                    drives[frame] = Drive(frame, (frame + count - 1) % count, (frame + 1) % count);
                var tolerance = MathF.Max(1e-7f, length * 1e-5f);
                for (var warm = 0; warm < 64; warm++)
                {
                    var previousOffset = offset; var previousVelocity = velocity;
                    foreach (var drive in drives) Integrate(drive);
                    if (warm >= 1 && Vector3.Distance(offset, previousOffset) <= tolerance
                        && Vector3.Distance(velocity, previousVelocity) <= tolerance * omega) break;
                }
                cycle = new Vector3[frameCount];
                for (var frame = 0; frame < count; frame++)
                {
                    Integrate(drives[frame]);
                    cycle[frame] = offset;
                }
                cycle[^1] = cycle[0];
            }

            // Non-loop clips preserve authored endpoints and transition timing.
            var firstFrame = closedLoop ? 0 : 1;
            var lastFrame = closedLoop ? frameCount : frameCount - 1;
            for (var frame = firstFrame; frame < lastFrame; frame++)
            {
                float envelope;
                if (cycle is not null)
                {
                    offset = cycle[frame];
                    envelope = 1f;
                }
                else
                {
                    Integrate(Drive(frame, frame - 1, frame + 1));
                    float edge = MathF.Min(frame, frameCount - 1 - frame) / MathF.Max(1f, (frameCount - 1) * 0.12f);
                    float e = Math.Clamp(edge, 0f, 1f);
                    envelope = e * e * (3f - 2f * e);
                }
                var from = tips[frame] - pivots[frame];
                if (from.LengthSquared() < 1e-10f) continue;
                var localFrom = Vector3.Transform(from, Quaternion.Inverse(rotations[frame]));
                var bend = offset - Vector3.Dot(offset, Vector3.Normalize(from)) * Vector3.Normalize(from);
                var localTo = localFrom + Vector3.Transform(bend * envelope, Quaternion.Inverse(rotations[frame]));
                if (localTo.LengthSquared() < 1e-10f) continue;
                var delta = Swing(localFrom, localTo, maxAngle);
                if (MathF.Abs(delta.W) > 0.9999998f) continue;
                var at = frame * width + slot;
                var authored = samples[at];
                samples[at] = authored with { Rotation = Normalize(authored.Rotation * delta) };
                changed = true;
            }

            if (changed)
            {
                (candidate.Kind == SecondaryMotionOptions.Tail ? changedTail : changedSkirt).Add(idx);
            }
        }

        if (changedSkirt.Count + changedTail.Count == 0) return Unchanged();
        var changedBones = changedSkirt.Concat(changedTail).ToHashSet();
        var selectedSlots = Enumerable.Range(0, width).Where(slot => slot < tracks.Length || changedBones.Contains(expandedTracks[slot])).ToArray();
        var selected = selectedSlots.Select(slot => expandedTracks[slot]).ToArray();
        var output = new Pose[checked(frameCount * selected.Length)];
        for (int frame = 0; frame < frameCount; frame++)
            for (int j = 0; j < selected.Length; j++)
                output[frame * selected.Length + j] = samples[frame * width + selectedSlots[j]];
        var outputSlots = selected.Select((bone, slot) => (bone, slot)).Where(x => x.bone >= 0).ToDictionary(x => x.bone, x => x.slot);
        return new Result(selected.Select(static x => checked((short)x)).ToArray(), output,
            changedSkirt.Select(x => outputSlots[x]).ToArray(), changedTail.Select(x => outputSlots[x]).ToArray());
    }

    private static bool HasClosedPose(Pose[] samples, short[] tracks, int frameCount, HashSet<int> required)
    {
        for (var track = 0; track < tracks.Length; track++)
        {
            var a = samples[track];
            var b = samples[(frameCount - 1) * tracks.Length + track];
            // Unbound or non-finite unrelated channels cannot drive the spring.
            // Keep their bytes but do not use a corrupt placeholder to decide
            // the relevant motion's loop boundary. Required data fails closed.
            if ((!Valid(a) || !Valid(b)) && !required.Contains(tracks[track])) continue;
            if (!Valid(a) || !Valid(b)) return false;
            if (Vector3.DistanceSquared(a.Translation, b.Translation) > 1e-8f
                || Vector3.DistanceSquared(a.Scale, b.Scale) > 1e-8f
                || MathF.Abs(Quaternion.Dot(Normalize(a.Rotation), Normalize(b.Rotation))) < 0.999999f)
                return false;
        }
        return true;
    }

    /// <summary>Determine which requested chains actually exist and have measurable native segments.</summary>
    public static SecondaryMotionOptions GetSupportedChains(
        IReadOnlyList<string?> names, IReadOnlyList<short> parents, IReadOnlyList<Pose> referencePose)
    {
        if (names.Count == 0 || parents.Count != names.Count || referencePose.Count != names.Count)
            return SecondaryMotionOptions.None;
        var order = RequiredPoseBones(names, parents, SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail);
        var restWorld = EvaluateWorld(referencePose, parents, order, names);
        return FindCandidates(names, parents, order, restWorld,
            SecondaryMotionOptions.Skirt | SecondaryMotionOptions.Tail)
            .Aggregate(SecondaryMotionOptions.None, (options, candidate) => options | candidate.Kind);
    }

    /// <summary>Native indices whose reference and animated transforms may
    /// affect secondary motion: actual named articulated chains, their
    /// ancestors and (for skirt movement) the thigh/knee clearance drivers.
    /// Unrelated branches are never evaluated or sanitized.</summary>
    public static int[] RequiredPoseBones(IReadOnlyList<string?> names, IReadOnlyList<short> parents,
        SecondaryMotionOptions options)
    {
        if (names.Count != parents.Count) throw new InvalidDataException("Selected skeleton has no complete parent hierarchy.");
        var topological = TopologicalOrder(parents);
        var required = new HashSet<int>();
        void Include(int i)
        {
            for (; i >= 0 && required.Add(i); i = parents[i]) { }
        }
        bool skirt = false;
        foreach (int i in topological)
        {
            var kind = Kind(names[i]);
            if ((options & kind) == 0 || parents[i] < 0) continue;
            if (Kind(names[parents[i]]) != kind && !topological.Any(child => parents[child] == i && Kind(names[child]) == kind))
                continue;
            Include(i);
            skirt |= kind == SecondaryMotionOptions.Skirt;
        }
        if (skirt)
            foreach (var side in new[] { "l", "r" })
            {
                var thigh = Find(names, "j_asi_a_" + side);
                var knee = Find(names, "j_asi_c_" + side);
                if (knee < 0) knee = Find(names, "j_asi_b_" + side);
                if (thigh >= 0 && knee >= 0) { Include(thigh); Include(knee); }
            }
        return topological.Where(required.Contains).ToArray();
    }

    private static List<Candidate> FindCandidates(IReadOnlyList<string?> names, IReadOnlyList<short> parents,
        int[] order, WorldPose[] restWorld, SecondaryMotionOptions options)
    {
        var candidates = new List<Candidate>();
        foreach (int i in order)
        {
            var kind = Kind(names[i]);
            if ((options & kind) == 0 || parents[i] < 0) continue;
            // Select only genuine native articulated chains with a measurable segment. Do not
            // animate a generic attachment root, arbitrary mod bone, or a zero-length control.
            Vector3 worldTip = Vector3.Zero;
            foreach (int child in order)
            {
                if (parents[child] == i && Kind(names[child]) == kind)
                {
                    var edge = restWorld[child].Position - restWorld[i].Position;
                    if (edge.LengthSquared() > worldTip.LengthSquared()) worldTip = edge;
                }
            }
            if (worldTip.LengthSquared() < 1e-8f && Kind(names[parents[i]]) == kind)
                worldTip = restWorld[i].Position - restWorld[parents[i]].Position;
            if (worldTip.LengthSquared() < 1e-8f) continue;
            var localTip = Divide(Vector3.Transform(worldTip, Quaternion.Inverse(restWorld[i].Rotation)), restWorld[i].Scale);
            if (!Finite(localTip) || localTip.LengthSquared() < 1e-8f) continue;
            int depth = 0;
            for (var p = parents[i]; p >= 0 && Kind(names[p]) == kind; p = parents[p]) depth++;
            candidates.Add(new Candidate(i, kind, depth, localTip));
        }
        return candidates;
    }

    public static bool IsRequestedPhysicsBone(string? name, SecondaryMotionOptions options)
        => (Kind(name) & options) != 0;

    private static SecondaryMotionOptions Kind(string? name)
    {
        var n = name?.ToLowerInvariant() ?? "";
        if (n.StartsWith("j_sk_", StringComparison.Ordinal)) return SecondaryMotionOptions.Skirt;
        if (n == "n_sippo" || n.StartsWith("n_sippo_", StringComparison.Ordinal)
            || n == "j_sippo" || n.StartsWith("j_sippo_", StringComparison.Ordinal)
            || n == "j_tail" || n.StartsWith("j_tail_", StringComparison.Ordinal)) return SecondaryMotionOptions.Tail;
        return SecondaryMotionOptions.None;
    }

    private static int Find(IReadOnlyList<string?> names, string name)
    {
        for (int i = 0; i < names.Count; i++)
            if (string.Equals(names[i], name, StringComparison.OrdinalIgnoreCase)) return i;
        return -1;
    }

    private static int[] TopologicalOrder(IReadOnlyList<short> parents)
    {
        var result = new List<int>(parents.Count);
        var marks = new byte[parents.Count];
        void Visit(int i)
        {
            if (marks[i] == 2) return;
            if (marks[i] == 1) throw new InvalidDataException("Selected skeleton contains a cyclic bone hierarchy.");
            marks[i] = 1;
            int p = parents[i];
            if (p < -1 || p >= parents.Count) throw new InvalidDataException("Selected skeleton has an invalid bone parent.");
            if (p >= 0) Visit(p);
            marks[i] = 2;
            result.Add(i);
        }
        for (int i = 0; i < parents.Count; i++) Visit(i);
        return result.ToArray();
    }

    private static WorldPose[] EvaluateWorld(IReadOnlyList<Pose> local, IReadOnlyList<short> parents, int[] order, IReadOnlyList<string?> names)
    {
        var output = new WorldPose[local.Count];
        EvaluateWorld(local, parents, order, output, names);
        return output;
    }

    private static void EvaluateWorld(IReadOnlyList<Pose> local, IReadOnlyList<short> parents, int[] order,
        WorldPose[] output, IReadOnlyList<string?> names, int frame = -1)
    {
        foreach (int i in order)
        {
            var pose = local[i];
            if (!Valid(pose))
                throw new InvalidDataException($"Secondary motion needs bone '{names[i] ?? i.ToString()}', but its {(frame < 0 ? "reference pose" : $"sample at frame {frame + 1}")} is non-finite.");
            int p = parents[i];
            if (p < 0) output[i] = new(pose.Translation, Normalize(pose.Rotation), pose.Scale);
            else
            {
                var parent = output[p];
                output[i] = new(parent.Position + Vector3.Transform(parent.Scale * pose.Translation, parent.Rotation),
                    Normalize(parent.Rotation * pose.Rotation), parent.Scale * pose.Scale);
            }
            var w = output[i];
            if (!Finite(w.Position) || !Finite(w.Scale) || !float.IsFinite(w.Rotation.LengthSquared()))
                throw new InvalidDataException($"Secondary motion needs bone '{names[i] ?? i.ToString()}', but its accumulated transform is non-finite.");
        }
    }

    private static bool Valid(Pose pose) => Finite(pose.Translation) && Finite(pose.Scale) && float.IsFinite(pose.Rotation.LengthSquared());

    private static Vector3 RestTip(WorldPose pose, Vector3 tip) => pose.Position + Vector3.Transform(pose.Scale * tip, pose.Rotation);
    private static Vector3 Divide(Vector3 a, Vector3 b) => new(a.X / b.X, a.Y / b.Y, a.Z / b.Z);
    private static bool Finite(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
    private static Quaternion Normalize(Quaternion q) => q.LengthSquared() > 1e-12f ? Quaternion.Normalize(q) : Quaternion.Identity;
    private static Vector3 ClampLength(Vector3 v, float limit) => v.LengthSquared() <= limit * limit ? v : Vector3.Normalize(v) * limit;
    private static Vector3 Nearest(Vector3 p, Vector3 a, Vector3 b)
    {
        var ab = b - a;
        float d = ab.LengthSquared();
        return d < 1e-10f ? a : a + ab * Math.Clamp(Vector3.Dot(p - a, ab) / d, 0f, 1f);
    }
    private static Quaternion Swing(Vector3 from, Vector3 to, float max)
    {
        var a = Vector3.Normalize(from); var b = Vector3.Normalize(to);
        float dot = Math.Clamp(Vector3.Dot(a, b), -1f, 1f);
        var axis = Vector3.Cross(a, b);
        if (axis.LengthSquared() < 1e-12f) return Quaternion.Identity;
        return Quaternion.CreateFromAxisAngle(Vector3.Normalize(axis), MathF.Min(max, MathF.Acos(dot)));
    }
}
