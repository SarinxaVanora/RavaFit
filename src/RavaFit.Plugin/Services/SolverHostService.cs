using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Dalamud.Plugin.Services;
using RavaFit.Core.Conversion;

namespace RavaFit.Services;

internal sealed class SolverHostService : IDisposable
{
    internal const string DefaultProductionRevision = "1.1.1-multi-region-support-source-preserve";
    private static readonly string[] RequiredCapabilities =
    [
        "convert",
        "graft_native_body",
        "analyze_coverage",
        "detect_source_bodies",
        "inspect_mdl_parts",
        "hide_mdl_parts",
        "tag_mdl_parts",
        "split_mdl_parts",
        "piercing_customisation",
    ];

    private readonly Configuration _config;
    private readonly IPluginLog _log;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly object _processGate = new();
    private bool _disposed;
    private Process? _process;
    private StreamWriter? _stdin;
    private StreamReader? _stdout;
    private long _nextId;
    private volatile string _fitProgress = string.Empty;
    private volatile SolverHostService[]? _batchPeers;

    public SolverHostService(Configuration config, IPluginLog log)
    {
        _config = config;
        _log = log;
    }

    public bool Ready { get; private set; }
    public string Status { get; private set; } = "Offline";
    public string LastError { get; private set; } = string.Empty;
    public bool ConversionReady { get; private set; }
    public bool RaceProxyReady { get; private set; }
    public bool WeightRepairReady { get; private set; }
    public bool ContactRepairReady { get; private set; }
    public string FitProgress
    {
        get
        {
            var peers = _batchPeers;
            if (peers is null || peers.Length == 0) return _fitProgress;
            var statuses = new string[peers.Length + 1];
            statuses[0] = $"CPU 1: {(_fitProgress.Length == 0 ? "preparing" : _fitProgress)}";
            for (var index = 0; index < peers.Length; index++)
            {
                var progress = peers[index]._fitProgress;
                statuses[index + 1] = $"CPU {index + 2}: {(progress.Length == 0 ? "preparing" : progress)}";
            }
            return string.Join(" | ", statuses);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PhysicalMemoryStatus
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhysical;
        public ulong AvailablePhysical;
        public ulong TotalPageFile;
        public ulong AvailablePageFile;
        public ulong TotalVirtual;
        public ulong AvailableVirtual;
        public ulong AvailableExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref PhysicalMemoryStatus status);

    private static long AsBytes(ulong value) => (long)Math.Min(value, (ulong)long.MaxValue);

    private static bool TryGetPhysicalMemory(out long total, out long available)
    {
        total = available = 0;
        if (!OperatingSystem.IsWindows()) return false;
        try
        {
            // Supported by Windows and Wine. Unlike the managed GC snapshot,
            // this reports current system-wide RAM including both Python workers.
            var status = new PhysicalMemoryStatus { Length = (uint)Marshal.SizeOf<PhysicalMemoryStatus>() };
            if (!GlobalMemoryStatusEx(ref status) || status.TotalPhysical == 0) return false;
            total = AsBytes(status.TotalPhysical);
            available = OrderedFitBatch.AvailableWorkerMemory(total, AsBytes(status.AvailablePhysical), AsBytes(status.AvailablePageFile));
            return true;
        }
        catch (DllNotFoundException) { return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    private static long EstimateFitArtifactBytes(string specPath)
    {
        // Specs and GLBs were prepared by ConversionService before queueing.
        // Inspect metadata only; never load model bytes into the game process.
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(specPath));
            var spec = doc.RootElement;
            var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            bool AddPath(JsonElement element)
            {
                if (element.ValueKind == JsonValueKind.Null) return true;
                if (element.ValueKind != JsonValueKind.String) return false;
                var path = element.GetString();
                if (string.IsNullOrWhiteSpace(path)) return false;
                paths.Add(Path.GetFullPath(path));
                return true;
            }
            if (!spec.TryGetProperty("source_glb", out var source) || !AddPath(source)) return 0;
            foreach (var property in new[] { "source_rest_glb", "target_rig_glb", "target_body_glb" })
                if (spec.TryGetProperty(property, out var item) && !AddPath(item)) return 0;
            foreach (var property in new[] { "source_body_glbs", "target_body_glbs" })
            {
                if (!spec.TryGetProperty(property, out var item) || item.ValueKind == JsonValueKind.Null) continue;
                if (item.ValueKind != JsonValueKind.Object) return 0;
                foreach (var entry in item.EnumerateObject())
                    if (!AddPath(entry.Value)) return 0;
            }
            long bytes = 0;
            foreach (var path in paths)
            {
                var info = new FileInfo(path);
                if (!info.Exists || info.Length <= 0) return 0;
                bytes = checked(bytes + info.Length);
            }
            return bytes;
        }
        catch (Exception) { return 0; }
    }

    public int FitWorkerCount(IReadOnlyList<string> specs)
    {
        var itemCount = specs.Count;
        var live = TryGetPhysicalMemory(out var total, out var available);
        if (!live)
        {
            // If the OS cannot supply a live reading, keep the conservative
            // previous managed estimate. Unknown headroom never enables a peer.
            var memory = GC.GetGCMemoryInfo();
            total = memory.TotalAvailableMemoryBytes;
            available = memory.MemoryLoadBytes > 0 ? Math.Max(0, total - memory.MemoryLoadBytes) : 0;
        }
        var processors = Environment.ProcessorCount;
        var artifacts = live ? specs.Select(EstimateFitArtifactBytes).ToArray() : null;
        var workers = OrderedFitBatch.WorkerCount(itemCount, processors, total, available, artifacts);
        if (!live) workers = Math.Min(workers, 2);
        const double gib = 1024.0 * 1024 * 1024;
        _log.Information("RavaFit fit batch: {Models} model(s), {Workers} worker(s), {Processors} logical CPU(s), {TotalGiB:F1} GiB total, {AvailableGiB:F1} GiB available ({MemorySource}).",
            itemCount, workers, processors, total / gib, available / gib, live ? "live RAM/commit" : "GC fallback");
        if (artifacts is not null && artifacts.Length > 0 && artifacts.All(size => size > 0))
            _log.Debug("RavaFit workload-aware fit memory estimates: {WorkerGiB}.",
                string.Join(", ", artifacts.Select(size => (OrderedFitBatch.EstimateWorkerMemory(size) / gib).ToString("F2"))));
        return workers;
    }

    public async Task<JsonElement[]> ConvertBatchAsync(IReadOnlyList<string> specs, int workers, Action<int>? completed, CancellationToken cancellationToken)
    {
        // The existing host remains the first worker. Each additional host
        // is an isolated single-threaded CPU process; results remain ordered.
        var count = Math.Min(Math.Clamp(workers, 1, 3), Math.Max(specs.Count, 1));
        var peers = Enumerable.Range(0, count - 1).Select(_ => new SolverHostService(_config, _log)).ToArray();
        _batchPeers = peers;
        try
        {
            return await OrderedFitBatch.RunAsync<string, JsonElement>(
                specs, count, async (worker, _, spec, token) =>
                {
                    var host = worker == 0 ? this : peers[worker - 1];
                    using var reply = await host.CallAsync("convert", new { spec }, token).ConfigureAwait(false);
                    host._fitProgress = "complete";
                    return reply.RootElement.Clone();
                }, completed, cancellationToken, workerFinished: worker =>
                {
                    if (worker == 0) return; // Keep the main RPC host warm.
                    try { peers[worker - 1].Dispose(); }
                    catch (Exception ex) { _log.Debug(ex, "RavaFit could not release an idle fit worker immediately."); }
                }).ConfigureAwait(false);
        }
        finally
        {
            _batchPeers = null;
            foreach (var peer in peers) peer.Dispose();
        }
    }

    public async Task ProbeAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            var reply = await CallAsync("health", new { }, cancellationToken).ConfigureAwait(false);
            Ready = reply.RootElement.TryGetProperty("ok", out var ok) && ok.GetBoolean();
            var missingCapability = string.Empty;
            var capabilitiesReady = Ready
                && reply.RootElement.TryGetProperty("capabilities", out var capabilities)
                && HasRequiredCapabilities(capabilities, out missingCapability);
            var productionRevision = reply.RootElement.TryGetProperty("production_revision", out var revisionElement)
                && revisionElement.ValueKind == JsonValueKind.String
                    ? revisionElement.GetString() ?? string.Empty
                    : string.Empty;
            var runtimeRoot = reply.RootElement.TryGetProperty("runtime_root", out var runtimeRootElement)
                && runtimeRootElement.ValueKind == JsonValueKind.String
                    ? runtimeRootElement.GetString() ?? string.Empty
                    : string.Empty;
            var expectedProductionRevision = string.IsNullOrWhiteSpace(_config.RuntimeProductionRevision)
                ? DefaultProductionRevision
                : _config.RuntimeProductionRevision;
            ConversionReady = capabilitiesReady
                && string.Equals(productionRevision, expectedProductionRevision, StringComparison.Ordinal);
            RaceProxyReady = ConversionReady && reply.RootElement.TryGetProperty("capabilities", out var featureCapabilities)
                && featureCapabilities.TryGetProperty("prepare_race_proxy", out var proxyCapability)
                && proxyCapability.ValueKind == JsonValueKind.True;
            WeightRepairReady = ConversionReady && reply.RootElement.TryGetProperty("capabilities", out var weightCapabilities)
                && weightCapabilities.TryGetProperty("correct_outfit_weights", out var weightCapability) && weightCapability.ValueKind == JsonValueKind.True;
            ContactRepairReady = WeightRepairReady && reply.RootElement.TryGetProperty("capabilities", out var contactCapabilities)
                && contactCapabilities.TryGetProperty("correct_outfit_contact", out var contactCapability) && contactCapability.ValueKind == JsonValueKind.True;
            if (Ready && ConversionReady)
            {
                Status = "Ready";
                LastError = string.Empty;
                _log.Information("RavaFit SolverHost ready. Runtime={RuntimeRoot}, ProductionRevision={ProductionRevision}", runtimeRoot, productionRevision);
            }
            else if (Ready && capabilitiesReady)
            {
                Status = "Runtime mismatch";
                LastError = $"RavaFit runtime does not match the active GitHub asset manifest. Loaded production revision '{(string.IsNullOrWhiteSpace(productionRevision) ? "missing" : productionRevision)}', expected '{expectedProductionRevision}'. Re-download the RavaFit runtime asset.";
                _log.Error("{Message} Runtime={RuntimeRoot}", LastError, runtimeRoot);
            }
            else if (Ready)
            {
                Status = "Incomplete";
                LastError = !string.IsNullOrWhiteSpace(missingCapability)
                    ? $"Solver runtime is missing required capability '{missingCapability}'."
                    : reply.RootElement.TryGetProperty("conversion_error", out var conversionError)
                        && conversionError.ValueKind == JsonValueKind.String
                        && !string.IsNullOrWhiteSpace(conversionError.GetString())
                            ? $"Solver runtime could not load: {conversionError.GetString()}"
                            : "Solver runtime is incomplete.";
            }
            else
            {
                Status = "Unavailable";
                LastError = "Solver health check did not return ok=true.";
            }
        }
        catch (Exception ex)
        {
            Ready = false;
            ConversionReady = false;
            RaceProxyReady = false;
            WeightRepairReady = false;
            ContactRepairReady = false;
            Status = "Offline";
            LastError = ex.Message;
            _log.Debug(ex, "RavaFit SolverHost probe failed.");
        }
    }

    private static bool HasRequiredCapabilities(JsonElement capabilities, out string missingCapability)
    {
        foreach (var name in RequiredCapabilities)
        {
            if (!capabilities.TryGetProperty(name, out var capability) || capability.ValueKind != JsonValueKind.True)
            {
                missingCapability = name;
                return false;
            }
        }

        missingCapability = string.Empty;
        return true;
    }

    public async Task<JsonDocument> CallAsync(string method, object payload, CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            EnsureStarted();
            if (method == "convert") _fitProgress = string.Empty;
            var id = Interlocked.Increment(ref _nextId);
            var request = JsonSerializer.Serialize(new { id, method, payload });
            await _stdin!.WriteLineAsync(request.AsMemory(), cancellationToken).ConfigureAwait(false);
            await _stdin.FlushAsync(cancellationToken).ConfigureAwait(false);

            while (true)
            {
                var line = await _stdout!.ReadLineAsync(cancellationToken).ConfigureAwait(false);
                if (line is null)
                    throw new IOException("SolverHost closed its output stream.");
                using var response = JsonDocument.Parse(line);
                if (!response.RootElement.TryGetProperty("id", out var responseId) || responseId.GetInt64() != id)
                    continue;
                if (response.RootElement.TryGetProperty("error", out var error) && error.ValueKind == JsonValueKind.String)
                    throw new InvalidOperationException(error.GetString());
                return JsonDocument.Parse(response.RootElement.GetRawText());
            }
        }
        catch (OperationCanceledException)
        {
            // A canceled RPC must not remain active or answer a future request.
            DisposeProcess();
            throw;
        }
        finally
        {
            _gate.Release();
        }
    }

    private void EnsureStarted()
    {
        lock (_processGate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            EnsureStartedCore();
        }
    }

    private void EnsureStartedCore()
    {
        if (_process is { HasExited: false })
            return;
        DisposeProcess();

        var runtime = !string.IsNullOrWhiteSpace(_config.DeveloperPythonPath) && File.Exists(_config.DeveloperPythonPath)
            ? Path.GetDirectoryName(Path.GetFullPath(_config.DeveloperPythonPath)) ?? Path.GetFullPath(_config.RuntimeDirectory)
            : Path.GetFullPath(_config.RuntimeDirectory);
        var python = ResolvePython(runtime);
        var server = Path.Combine(runtime, "solver", "server.py");
        if (!File.Exists(server))
            throw new FileNotFoundException("RavaFit solver runtime is not installed. Missing solver/server.py.", server);

        var start = new ProcessStartInfo
        {
            FileName = python,
            Arguments = $"-I -u \"{server}\"",
            WorkingDirectory = runtime,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };
        start.Environment["PYTHONUTF8"] = "1";
        start.Environment["PYTHONHASHSEED"] = "0";
        start.Environment["OMP_NUM_THREADS"] = "1";
        start.Environment["OPENBLAS_NUM_THREADS"] = "1";
        start.Environment["MKL_NUM_THREADS"] = "1";
        start.Environment["NUMEXPR_NUM_THREADS"] = "1";
        // The only inner parallel operations partition independent output
        // rows. Three fits with two such threads each still reserve CPU
        // capacity on an eight-or-more logical CPU system.
        start.Environment["NUMBA_NUM_THREADS"] = Environment.ProcessorCount >= 8 ? "2" : "1";

        var process = Process.Start(start) ?? throw new InvalidOperationException("Could not launch RavaFit SolverHost.");
        _process = process;
        _log.Debug("RavaFit SolverHost process started: PID {Pid}.", process.Id);
        _stdin = process.StandardInput;
        _stdout = process.StandardOutput;
        _ = Task.Run(async () =>
        {
            try
            {
                while (!process.HasExited && await process.StandardError.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    _log.Debug("[SolverHost] {Line}", line);
                    if (line.StartsWith("[LoBoFit] layer ", StringComparison.Ordinal))
                    {
                        var fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        if (fields.Length >= 6 && int.TryParse(fields[2], out var layer) && layer >= 0
                            && (fields[3] is "coarse" or "fine") && fields[4] == "iteration"
                            && int.TryParse(fields[5].TrimEnd(':'), out var step) && step >= 0)
                            _fitProgress = $"Layer {layer + 1}, {fields[3]} iteration {step + 1:N0}";
                    }
                }
            }
            catch { }
        });
    }

    private string ResolvePython(string runtime)
    {
        if (!string.IsNullOrWhiteSpace(_config.DeveloperPythonPath) && File.Exists(_config.DeveloperPythonPath))
            return _config.DeveloperPythonPath;
        foreach (var candidate in new[] { "python.exe", "pythonw.exe" })
        {
            var path = Path.Combine(runtime, candidate);
            if (File.Exists(path))
                return path;
        }
        throw new FileNotFoundException("RavaFit private Python runtime is missing. Open RavaFit and install the GitHub runtime asset.");
    }

    private void DisposeProcess()
    {
        lock (_processGate) DisposeProcessCore();
    }

    private void DisposeProcessCore()
    {
        try { _stdin?.Dispose(); } catch { }
        try { _stdout?.Dispose(); } catch { }
        try
        {
            if (_process is { HasExited: false })
            {
                _process.Kill(true);
                try { _process.WaitForExit(5000); } catch { }
            }
        }
        catch { }
        _process?.Dispose();
        _process = null;
        _stdin = null;
        _stdout = null;
    }

    public async Task RestartAsync(CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            DisposeProcess();
            Ready = false;
            ConversionReady = false;
            RaceProxyReady = false;
            WeightRepairReady = false;
            ContactRepairReady = false;
            Status = "Restarting";
            LastError = string.Empty;
        }
        finally
        {
            _gate.Release();
        }

        cancellationToken.ThrowIfCancellationRequested();
        await ProbeAsync(cancellationToken).ConfigureAwait(false);
    }

    public void Dispose()
    {
        lock (_processGate)
        {
            if (_disposed) return;
            _disposed = true;
            DisposeProcessCore();
        }
    }
}
