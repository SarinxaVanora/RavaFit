using System.Runtime.ExceptionServices;

namespace RavaFit.Core.Conversion;

/// <summary>Schedules independent fits without changing an individual solver's arithmetic.</summary>
public static class OrderedFitBatch
{
    private const long GiB = 1024L * 1024 * 1024;

    /// <summary>Bound independent solvers by live physical RAM and commit headroom.</summary>
    public static long AvailableWorkerMemory(long totalPhysicalBytes, long availablePhysicalBytes, long availableCommitBytes)
        => Math.Max(0, Math.Min(totalPhysicalBytes, Math.Min(availablePhysicalBytes, availableCommitBytes)));

    // Each fit owns an isolated Python process. Include an ample runtime
    // allowance plus expansion of GLB streams into dense geometry, rig,
    // optimizer and native-export buffers. Use the largest possible
    // overlapping workloads, not just the first three in the queue.
    private const long GameReserve = 2 * GiB;
    private const long RuntimeAllowance = 5 * GiB / 4;
    private const long AssetExpansion = 16;

    public static long EstimateWorkerMemory(long artifactBytes)
        => artifactBytes <= 0 || artifactBytes > (long.MaxValue - RuntimeAllowance) / AssetExpansion
            ? long.MaxValue : RuntimeAllowance + artifactBytes * AssetExpansion;

    public static int WorkerCount(int itemCount, int logicalProcessors, long totalMemoryBytes, long availableMemoryBytes,
        IReadOnlyList<long>? artifactBytes = null)
    {
        // Unknown inputs retain the historical conservative budget.
        var known = artifactBytes is not null && artifactBytes.Count == itemCount
            && artifactBytes.All(bytes => bytes > 0);
        bool FitsMemory(int workers)
        {
            if (!known) return availableMemoryBytes >= (workers == 3 ? 10 : 5) * GiB;
            var budget = availableMemoryBytes - GameReserve;
            if (budget < 0) return false;
            foreach (var bytes in artifactBytes!.OrderByDescending(value => value).Take(workers))
            {
                var estimate = EstimateWorkerMemory(bytes);
                if (estimate > budget) return false;
                budget -= estimate;
            }
            return true;
        }

        // For known workloads, the live physical/commit budget is already
        // bounded by total RAM. Don't require a nominal 24 GiB machine when
        // a smaller machine has the same genuinely available memory.
        bool EnoughTotal(int workers) => known
            ? totalMemoryBytes > 0 && availableMemoryBytes <= totalMemoryBytes
            : totalMemoryBytes >= (workers == 3 ? 24 : 12) * GiB;
        if (itemCount >= 3 && logicalProcessors >= 8 && EnoughTotal(3) && FitsMemory(3))
            return 3;
        return itemCount >= 2 && logicalProcessors >= 4 && EnoughTotal(2) && FitsMemory(2) ? 2 : 1;
    }

    public static async Task<TResult[]> RunAsync<TInput, TResult>(
        IReadOnlyList<TInput> inputs,
        int workerCount,
        Func<int, int, TInput, CancellationToken, Task<TResult>> solve,
        Action<int>? completed = null,
        CancellationToken cancellationToken = default,
        Action<int>? workerFinished = null)
    {
        if (workerCount < 1) throw new ArgumentOutOfRangeException(nameof(workerCount));
        cancellationToken.ThrowIfCancellationRequested();
        if (inputs.Count == 0) return [];
        var results = new TResult[inputs.Count];
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var next = -1;
        var finished = 0;
        var completionGate = new object();
        ExceptionDispatchInfo? firstFailure = null;

        async Task WorkerAsync(int worker)
        {
            try
            {
                while (true)
                {
                    stop.Token.ThrowIfCancellationRequested();
                    var index = Interlocked.Increment(ref next);
                    if (index >= inputs.Count) return;
                    results[index] = await solve(worker, index, inputs[index], stop.Token).ConfigureAwait(false);
                    lock (completionGate) completed?.Invoke(++finished);
                }
            }
            catch (Exception error)
            {
                // Preserve a real solver error rather than masking it with a sibling's cancellation.
                if (error is not OperationCanceledException || !stop.IsCancellationRequested)
                    Interlocked.CompareExchange(ref firstFailure, ExceptionDispatchInfo.Capture(error), null);
                stop.Cancel();
                throw;
            }
            finally
            {
                workerFinished?.Invoke(worker);
            }
        }

        try
        {
            await Task.WhenAll(Enumerable.Range(0, Math.Min(workerCount, inputs.Count)).Select(WorkerAsync)).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            return results;
        }
        catch
        {
            firstFailure?.Throw();
            throw;
        }
    }
}
