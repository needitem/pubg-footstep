using System.Text.Json;

namespace FootstepEq.App;

public sealed class AppSettings
{
    public SoundSettings Sound { get; set; } = new();
    public string? HeadphoneId { get; set; }
    public string? HeadphoneName { get; set; }
    public bool Record { get; set; } = true;
    public bool AutoStart { get; set; }
    public bool Stable { get; set; }
    /// <summary>PUBG 출력을 케이블로 보내 두고 아직 되돌리지 않았다(PUBG가 먼저 꺼졌거나 프로그램이 갑자기 꺼짐)</summary>
    public bool GameRouted { get; set; }
    public string? GamePrevious { get; set; }

    public static readonly string Folder = AppContext.BaseDirectory;
    static readonly string File = Path.Combine(Folder, "gui_settings.json");
    static readonly JsonSerializerOptions Options = new() { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static AppSettings Load(out string? problem)
    {
        problem = null;
        try
        {
            if (!System.IO.File.Exists(File)) return new();
            var s = JsonSerializer.Deserialize<AppSettings>(System.IO.File.ReadAllText(File)) ?? new();
            s.Sound = (s.Sound ?? new()).Clamped();
            return s;
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException) { problem = "저장된 설정을 읽지 못해 기본값으로 시작합니다."; return new(); }
    }

    public string? Save()
    {
        try { System.IO.File.WriteAllText(File, JsonSerializer.Serialize(this, Options)); return null; }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return "설정을 저장하지 못했습니다. 프로그램을 쓰기 가능한 폴더로 옮겨 주세요."; }
    }
}
