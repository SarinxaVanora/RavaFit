using System.Runtime.ExceptionServices;

namespace RavaFit.Core.Conversion;

/// <summary>Schedules independent fits without changing an individual solver's arithmetic.</summary>
public static class OrderedFitBatch
{
    private const long GiB = 1024L * 1024 * 1024;

    /// <summary>Bound independent solvers by live physical RAM and commit headroom.</summary>
    public static long AvailableWorkerMemory(long totalPhysicalBytes, long availablePhysicalBytes, long availableCommitBytes)
        => Math.Max(0, Math.Min(totalPhysicalBytes, Math.Min(availablePhysicalBytes, availableCommitBytes)));

    public static int WorkerCount(int itemCount, int logicalProcessors, long totalMemoryBytes, long availableMemoryBytes)
    {
        // Each worker is single-threaded and owns its own Python runtime.
        // Reserve physical and commit headroom for the game and OS.
        if (itemCount >= 3 && logicalProcessors >= 8 && totalMemoryBytes >= 24 * GiB && availableMemoryBytes >= 10 * GiB)
            return 3;
        return itemCount >= 2 && logicalProcessors >= 4 && totalMemoryBytes >= 12 * GiB && availableMemoryBytes >= 5 * GiB ? 2 : 1;
    }

    public static async Task<TResult[]> RunAsync<TInput, TResult>(
        IReadOnlyList<TInput> inputs,
        int workerCount,
        Func<int, int, TInput, CancellationToken, Task<TResult>> solve,
        Action<int>? completed = null,
        CancellationToken cancellationToken = default)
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
