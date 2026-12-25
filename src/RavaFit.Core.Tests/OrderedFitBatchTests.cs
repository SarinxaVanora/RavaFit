using RavaFit.Core.Conversion;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class OrderedFitBatchTests
{
    private const long GiB = 1024L * 1024 * 1024;

    [Theory]
    [InlineData(1, 16, 32, 20, 1)]
    [InlineData(4, 2, 32, 20, 1)]
    [InlineData(4, 8, 8, 6, 1)]
    [InlineData(4, 8, 16, 4, 1)]
    [InlineData(4, 8, 16, 0, 1)]
    [InlineData(4, 8, 16, 6, 2)]
    [InlineData(12, 32, 64, 40, 3)]
    [InlineData(3, 8, 24, 10, 3)]
    [InlineData(3, 6, 32, 20, 2)]
    [InlineData(3, 8, 24, 9, 2)]
    [InlineData(2, 16, 64, 40, 2)]
    public void WorkerBudgetReservesResources(int count, int cores, int total, int available, int expected)
        => Assert.Equal(expected, OrderedFitBatch.WorkerCount(count, cores, total * GiB, available * GiB));

    [Theory]
    [InlineData(32, 18, 24, 18, 3)]
    [InlineData(32, 18, 4, 4, 1)]
    [InlineData(16, 4, 20, 4, 1)]
    [InlineData(16, 8, 0, 0, 1)]
    [InlineData(0, 20, 30, 0, 1)]
    public void LiveMemoryBudgetUsesBothPhysicalAndCommitHeadroom(int total, int physical, int commit, int available, int workers)
    {
        var bytes = OrderedFitBatch.AvailableWorkerMemory(total * GiB, physical * GiB, commit * GiB);
        Assert.Equal(available * GiB, bytes);
        Assert.Equal(workers, OrderedFitBatch.WorkerCount(3, 8, total * GiB, bytes));
    }

    [Fact]
    public void SmallPreparedModelsCanUseThreeWorkersWithSixGiBFree()
    {
        long MiB = GiB / 1024;
        var assets = new[] { 5 * MiB, 4 * MiB, 3 * MiB };
        Assert.Equal(3, OrderedFitBatch.WorkerCount(3, 16, 32 * GiB, 7 * GiB, assets));
        Assert.Equal(3, OrderedFitBatch.WorkerCount(3, 16, 32 * GiB, 6 * GiB, assets));
        Assert.Equal(2, OrderedFitBatch.WorkerCount(3, 16, 32 * GiB, 5 * GiB, assets));
        Assert.Equal(3, OrderedFitBatch.WorkerCount(3, 16, 16 * GiB, 7 * GiB, assets));
        Assert.Equal(3, OrderedFitBatch.WorkerCount(3, 8, 8 * GiB, 6 * GiB, assets));
        Assert.Equal(2, OrderedFitBatch.WorkerCount(3, 8, 8 * GiB, 5 * GiB, assets));
        Assert.Equal(1, OrderedFitBatch.WorkerCount(3, 8, 8 * GiB, 4 * GiB, assets));
        Assert.Equal(1, OrderedFitBatch.WorkerCount(3, 8, 0, 7 * GiB, assets));
        Assert.Equal(1, OrderedFitBatch.WorkerCount(3, 8, 4 * GiB, 7 * GiB, assets));
        Assert.Equal(2, OrderedFitBatch.WorkerCount(3, 16, 32 * GiB, 7 * GiB, [5 * MiB, 0, 3 * MiB]));
    }

    [Fact]
    public void HeavyQueuedFitsUseWorstCaseMemoryAndRetainHeadroom()
    {
        long MiB = GiB / 1024;
        var assets = new[] { 5 * MiB, 4 * MiB, 3 * MiB, 192 * MiB };
        Assert.Equal(1, OrderedFitBatch.WorkerCount(4, 16, 32 * GiB, 7 * GiB, assets));
        Assert.Equal(2, OrderedFitBatch.WorkerCount(4, 16, 32 * GiB, 8 * GiB, assets));
        Assert.Equal(3, OrderedFitBatch.WorkerCount(4, 16, 32 * GiB, 9 * GiB, assets));
        Assert.Equal(long.MaxValue, OrderedFitBatch.EstimateWorkerMemory(long.MaxValue));
    }

    [Fact]
    public async Task IndependentFitsOverlapButResultsAndProgressStayOrdered()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseFirst = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var progress = new List<int>();
        var batch = OrderedFitBatch.RunAsync<int, int>([10, 20, 30], 2, async (_, index, value, token) =>
        {
            if (index == 0) await releaseFirst.Task.WaitAsync(token);
            if (index == 1) started.TrySetResult();
            return value * 2;
        }, progress.Add);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(batch.IsCompleted);
        releaseFirst.TrySetResult();
        Assert.Equal(new[] { 20, 40, 60 }, await batch.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(new[] { 1, 2, 3 }, progress);
    }

    [Fact]
    public async Task ThreeIndependentWorkersStartConcurrentlyAndKeepResultOrder()
    {
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var slots = new System.Collections.Concurrent.ConcurrentDictionary<int,int>();
        var startedCount = 0;
        var finished = new System.Collections.Concurrent.ConcurrentDictionary<int,int>();
        var batch = OrderedFitBatch.RunAsync<int, int>([1, 2, 3], 3, async (worker, index, value, token) =>
        {
            slots.TryAdd(worker, index);
            if (Interlocked.Increment(ref startedCount) == 3) started.TrySetResult();
            await release.Task.WaitAsync(token);
            return value * 10;
        }, workerFinished: worker => finished.AddOrUpdate(worker, 1, (_, old) => old + 1));
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(3, slots.Count);
        Assert.False(batch.IsCompleted);
        release.TrySetResult();
        Assert.Equal(new[] { 10, 20, 30 }, await batch.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(3, finished.Count);
        Assert.All(finished.Values, count => Assert.Equal(1, count));
    }

    [Fact]
    public async Task CompletedPeerReleasesResourcesBeforeSlowFitFinishes()
    {
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var peerReleased = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var batch = OrderedFitBatch.RunAsync<int, int>([1, 2], 2, async (worker, _, value, token) =>
        {
            if (worker == 0) await release.Task.WaitAsync(token);
            return value;
        }, workerFinished: worker => { if (worker == 1) peerReleased.TrySetResult(); });
        await peerReleased.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(batch.IsCompleted);
        release.TrySetResult();
        Assert.Equal(new[] { 1, 2 }, await batch);
    }

    [Fact]
    public async Task ErrorCancelsSiblingAndPreservesOriginalFailure()
    {
        var siblingStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var siblingStopped = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var batch = OrderedFitBatch.RunAsync<int, int>([1, 2, 3], 2, async (_, index, value, token) =>
        {
            if (index == 0)
            {
                siblingStarted.TrySetResult();
                try { await Task.Delay(Timeout.InfiniteTimeSpan, token); }
                finally { siblingStopped.TrySetResult(); }
            }
            else if (index == 1)
            {
                await siblingStarted.Task.WaitAsync(token);
                throw new InvalidOperationException("original fit failure");
            }
            return value;
        });
        var error = await Assert.ThrowsAsync<InvalidOperationException>(async () => await batch.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("original fit failure", error.Message);
        Assert.True(siblingStopped.Task.IsCompleted);
    }

    [Fact]
    public async Task ExternalCancellationStopsInFlightWork()
    {
        using var stop = new CancellationTokenSource();
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var batch = OrderedFitBatch.RunAsync<int, int>([1, 2], 1, async (_, _, value, token) =>
        {
            started.TrySetResult();
            await Task.Delay(Timeout.InfiniteTimeSpan, token);
            return value;
        }, cancellationToken: stop.Token);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        stop.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await batch.WaitAsync(TimeSpan.FromSeconds(5)));
    }
}
