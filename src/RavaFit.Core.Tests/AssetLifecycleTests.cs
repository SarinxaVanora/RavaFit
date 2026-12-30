using System.Buffers.Binary;
using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using Dalamud.Plugin.Services;
using RavaFit.Core.Skeletons;
using RavaFit.Services;
using Xunit;

namespace RavaFit.Core.Tests;

public sealed class AssetLifecycleTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "rava-asset-test-" + Guid.NewGuid().ToString("N"));
    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private sealed class Log : IPluginLog
    {
        public void Debug(string message, params object?[] args) { }
        public void Debug(Exception error, string message, params object?[] args) { }
        public void Warning(Exception error, string message, params object?[] args) { }
        public void Error(Exception error, string message, params object?[] args) { }
    }

    private sealed class Http : HttpMessageHandler
    {
        internal volatile string Version = "1";
        internal volatile bool Fail;
        internal TaskCompletionSource? Hold;
        internal int AssetChecks;
        internal int Downloads;
        internal byte[] Body = BodyBytes("original");
        internal readonly string RuntimeHash = new('a', 64);
        internal readonly string SkeletonHash = new('b', 64);
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("/ravafit-assets.json"))
            {
                Interlocked.Increment(ref AssetChecks);
                if (Hold is { } hold) await hold.Task.WaitAsync(token);
                if (Fail) return new(HttpStatusCode.ServiceUnavailable);
                return Json(new { Schema = 1, Runtime = new { Version = "1", Url = "https://fixture.invalid/runtime",
                    Sha256 = RuntimeHash, Size = 0, ProductionRevision = "revision" },
                    Bodies = new { Version, Url = "https://fixture.invalid/body", Sha256 = Hash(Body), Size = Body.Length } });
            }
            if (path.EndsWith("/skeletons.json"))
                return Json(new { Schema = 1, Skeletons = new { Version = "1", Url = "https://fixture.invalid/skeletons", Sha256 = SkeletonHash, Size = 0 } });
            Interlocked.Increment(ref Downloads);
            return new(HttpStatusCode.OK) { Content = new ByteArrayContent(Body) };
        }
        private static HttpResponseMessage Json(object value) => new(HttpStatusCode.OK)
        { Content = new StringContent(JsonSerializer.Serialize(value)) };
    }

    private static byte[] BodyBytes(string name)
    {
        using var buffer = new MemoryStream();
        using (var zip = new ZipArchive(buffer, ZipArchiveMode.Create, leaveOpen: true))
        {
            // Fixed entry timestamps keep repeated fixture creation deterministic.
            void Add(string path, object value)
            {
                var entry = zip.CreateEntry(path);
                entry.LastWriteTime = new DateTimeOffset(2024, 1, 1, 0, 0, 0, TimeSpan.Zero);
                using var stream = entry.Open();
                JsonSerializer.Serialize(stream, value);
            }
            Add("manifest.json", new { format = "RBODY" });
            Add("catalogue.json", new { name });
        }
        return buffer.ToArray();
    }

    private RavaFitAssetService Installed(Http http, TimeSpan? interval = null)
    {
        var root = Path.Combine(_root, "Assets");
        var runtime = Path.Combine(root, "Runtime", "installed");
        var bodies = Path.Combine(root, "Bodies", "installed");
        var skeletons = Path.Combine(root, "Skeletons", "installed");
        Directory.CreateDirectory(runtime);
        Directory.CreateDirectory(bodies);
        Directory.CreateDirectory(skeletons);
        foreach (var file in new[] { "python.exe", "solver/server.py", "solver/production_b14.py", "solver/b14_compat.py",
            "solver/native_body_graft.py", "rbody/rbody_v3_loader.py", "b14_frozen/scripts/b14_mesh_worker.py" })
        {
            var path = Path.Combine(runtime, file);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, "");
        }
        File.WriteAllText(Path.Combine(runtime, ".ravafit-runtime.json"), """{"ProductionRevision":"revision"}""");
        File.WriteAllBytes(Path.Combine(bodies, "Bodies.rbody"), http.Body);
        var sklb = new byte[48];
        BinaryPrimitives.WriteUInt32LittleEndian(sklb, 0x736B6C62);
        BinaryPrimitives.WriteUInt16LittleEndian(sklb.AsSpan(6), 0x3133);
        BinaryPrimitives.WriteInt32LittleEndian(sklb.AsSpan(12), 16);
        new byte[] { 0x1e, 0x0d, 0xb0, 0xca, 0xce, 0xfa, 0x11, 0xd0 }.CopyTo(sklb, 16);
        var rigHash = Hash(sklb).ToUpperInvariant();
        File.WriteAllBytes(Path.Combine(skeletons, rigHash + ".sklb"), sklb);
        File.WriteAllText(Path.Combine(skeletons, "catalogue.json"), JsonSerializer.Serialize(new { Schema = 1,
            Variants = new[] { new SkeletonVariant(rigHash, "Fixture", "Fixture", "1", new Dictionary<string,string> { ["0201"] = rigHash }) } }));
        File.WriteAllText(Path.Combine(root, "installed-assets.json"), JsonSerializer.Serialize(new
        {
            Schema = 1,
            Runtime = new { Version = "1", Sha256 = http.RuntimeHash, Directory = runtime, ProductionRevision = "revision" },
            Bodies = new { Version = "1", Sha256 = Hash(http.Body), Directory = bodies, Size = http.Body.Length },
            Skeletons = new { Version = "1", Sha256 = http.SkeletonHash, Directory = skeletons },
        }));
        var service = new RavaFitAssetService(_root, new Log(), http, interval);
        service.ApplyInstalledState(new Configuration());
        Assert.True(service.GetStatus().Ready);
        return service;
    }

    private static async Task Until(Func<bool> condition)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        while (!condition()) await Task.Delay(10, timeout.Token);
    }

    [Fact]
    public async Task MonitorDetectsNewAssetsWithoutRestartOrAutomaticInstallAndRecoversFromError()
    {
        var http = new Http();
        using var service = Installed(http, TimeSpan.FromMilliseconds(100));
        var activation = 0;
        service.ActivationReady += (_, _) => { Interlocked.Increment(ref activation); return Task.CompletedTask; };
        service.StartMonitoring();
        service.StartMonitoring(); // idempotent
        await Until(() => service.GetStatus().Stage == "Ready" && service.GetStatus().RemoteBodiesVersion == "1");
        Assert.False(service.GetStatus().UpdateAvailable);
        http.Fail = true;
        await Until(() => service.GetStatus().LastError.Length > 0);
        Assert.True(service.GetStatus().Ready);
        Assert.False(service.GetStatus().Busy);
        http.Version = "2";
        http.Fail = false;
        await Until(() => service.GetStatus().UpdateAvailable && service.GetStatus().LastError.Length == 0);
        Assert.Equal("2", service.GetStatus().RemoteBodiesVersion);
        Assert.Equal("1", service.GetStatus().BodiesVersion);
        Assert.Equal(0, http.Downloads);
        Assert.Equal(0, activation);
    }

    [Fact]
    public async Task InFlightCheckDoesNotBlockWorkOrQueueDuplicatesAndDisposalStopsIt()
    {
        var http = new Http { Hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) };
        using var service = Installed(http, TimeSpan.FromMilliseconds(30));
        service.StartMonitoring();
        await Until(() => service.GetStatus().Checking && Volatile.Read(ref http.AssetChecks) == 1);
        Assert.True(service.GetStatus().Ready);
        Assert.False(service.GetStatus().Busy);
        await Task.WhenAll(Enumerable.Range(0, 10).Select(_ => service.RefreshManifestAsync()));
        Assert.Equal(1, http.AssetChecks);
        service.Dispose();
        var checks = http.AssetChecks;
        await Task.Delay(150);
        Assert.Equal(checks, http.AssetChecks);
        Assert.Equal(0, http.Downloads);
    }

    [Fact]
    public async Task InstallRemainsBusyUntilActivationCompletesAndPollingSkipsIt()
    {
        var http = new Http();
        using var service = Installed(http, TimeSpan.FromMilliseconds(30));
        await service.RefreshManifestAsync();
        http.Body = BodyBytes("updated");
        http.Version = "2";
        await service.RefreshManifestAsync();
        Assert.True(service.GetStatus().UpdateAvailable);
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var finish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        service.ActivationReady += async (_, token) =>
        {
            entered.SetResult();
            await finish.Task.WaitAsync(token);
        };
        var install = service.InstallAvailableAsync();
        await entered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(service.GetStatus().Busy);
        var checks = http.AssetChecks;
        service.StartMonitoring();
        await Task.Delay(120);
        Assert.Equal(checks, http.AssetChecks);
        finish.SetResult();
        await install;
        Assert.False(service.GetStatus().Busy);
        Assert.Equal("2", service.GetStatus().BodiesVersion);
        Assert.False(service.GetStatus().UpdateAvailable);
        Assert.Equal(1, http.Downloads);
    }

    [Fact]
    public async Task FailedActivationRestoresInstalledDescriptorAndCanBeRetried()
    {
        var http = new Http();
        using var service = Installed(http);
        await service.RefreshManifestAsync();
        http.Body = BodyBytes("candidate");
        http.Version = "2";
        await service.RefreshManifestAsync();
        var failure = true;
        var calls = 0;
        service.ActivationReady += (activation, token) =>
        {
            Interlocked.Increment(ref calls);
            Assert.True(activation.RestartWorker);
            if (failure) throw new InvalidOperationException("Candidate worker couldn't activate");
            return Task.CompletedTask;
        };
        await service.InstallAvailableAsync();
        Assert.True(service.GetStatus().Ready);
        Assert.True(service.GetStatus().UpdateAvailable);
        Assert.False(service.GetStatus().Busy);
        Assert.Equal("1", service.GetStatus().BodiesVersion);
        Assert.Contains("couldn't activate", service.GetStatus().LastError);
        string StateVersion()
        {
            using var state = JsonDocument.Parse(File.ReadAllText(Path.Combine(_root, "Assets", "installed-assets.json")));
            return state.RootElement.GetProperty("Bodies").GetProperty("Version").GetString()!;
        }
        Assert.Equal("1", StateVersion());
        failure = false;
        await service.InstallAvailableAsync();
        Assert.Equal("2", StateVersion());
        Assert.Equal("2", service.GetStatus().BodiesVersion);
        Assert.False(service.GetStatus().UpdateAvailable);
        Assert.Equal(2, calls);
        Assert.Equal(1, http.Downloads);
    }

    public void Dispose() { try { Directory.Delete(_root, recursive: true); } catch { } }
}
