// Minimal host surface for the linked asset service. The tests execute the
// production manifest/install logic without starting Dalamud or the game.
namespace Dalamud.Plugin.Services
{
    internal interface IPluginLog
    {
        void Debug(string message, params object?[] args);
        void Debug(Exception error, string message, params object?[] args);
        void Warning(Exception error, string message, params object?[] args);
        void Error(Exception error, string message, params object?[] args);
    }
}
namespace RavaFit
{
    internal sealed class Configuration
    {
        public string RuntimeDirectory { get; set; } = "";
        public string RuntimeProductionRevision { get; set; } = "";
        public string BodyLibraryDirectory { get; set; } = "";
    }
}
