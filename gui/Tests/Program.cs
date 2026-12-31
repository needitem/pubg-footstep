// dotnet run --project gui/Tests -c Release -- <make_reference.py로 만든 폴더> ...
using System.Diagnostics;
using System.Runtime.InteropServices;
using FootstepEq;

int failed = 0;
void Check(string name, bool ok, string detail = "") { Console.WriteLine($"{(ok ? "통과" : "실패")}  {name} {detail}"); if (!ok) failed++; }
float[] Read(string p) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(p)).ToArray();
float[] Run(FootstepFilter f, float[] x) { var y = new float[x.Length]; for (int i = 0; i + 256 <= x.Length; i += 256) f.Process(x.AsSpan(i, 256), y.AsSpan(i, 256)); return y; }
var rng = new Random(1);
float[] Noise(int hops, double size) => [.. Enumerable.Range(0, hops * 256).Select(_ => (float)((rng.NextDouble() * 2 - 1) * size))];

foreach (var folder in args)
{
    var x = Read(Path.Combine(folder, "input.f32"));
    foreach (var (name, s, bypass) in new[] { ("default", new SoundSettings(), false), ("changed", new SoundSettings { Volume = 5, Foot = 3, Gun = 50, Treble = 150 }, false),
                 ("no_treble", new SoundSettings { Treble = 0 }, false), ("bypass", new SoundSettings(), true) })
    {
        var want = Read(Path.Combine(folder, name + ".f32"));
        var got = Run(new FootstepFilter { Settings = s, Bypass = bypass }, x);
        double err = 0, sum = 0, worst = 0;
        for (int i = 0; i < want.Length; i++) { double d = got[i] - want[i]; err += d * d; sum += want[i] * want[i]; worst = Math.Max(worst, Math.Abs(d)); }
        double db = 10 * Math.Log10(err / sum);
        Check($"파이썬과 같은 소리: {Path.GetFileName(folder)}/{name}", db < -60, $"차이 {db:0} dB, 최대 {worst:0.0e0}");
    }
}
{
    var x = Noise(2000, 0.02); var f = new FootstepFilter(); var y = new float[256]; var ms = new List<double>();
    for (int i = 0; i < x.Length; i += 256) { long t = Stopwatch.GetTimestamp(); f.Process(x.AsSpan(i, 256), y); ms.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds); }
    ms = [.. ms.Skip(500).Order()];
    Check("처리 시간이 한도 2.67 ms의 60% 아래", ms[(int)(ms.Count * .99)] < 1.6, $"중앙값 {ms[ms.Count / 2]:0.00} ms, 상위 1% {ms[(int)(ms.Count * .99)]:0.00} ms");
}
{
    var x = Noise(600, 1.5); x[5000] = float.NaN; x[9000] = float.PositiveInfinity;
    var y = Run(new FootstepFilter { Settings = new() { Volume = 24, Gun = 0, Foot = 16, Treble = 0 } }, x);
    Check("가장 센 설정과 잘못된 입력에도 상한을 넘지 않음", y.All(float.IsFinite) && y.Max(Math.Abs) <= Dsp.Db(-9) + 1e-6);
}
{
    var x = Noise(300, 0.01); var y = Run(new FootstepFilter { Bypass = true }, x); double worst = 0;
    for (int i = 1024; i < y.Length; i++) worst = Math.Max(worst, Math.Abs(y[i] - x[i - 1024]));
    Check("원래 소리 듣기는 입력 그대로(512표본 지연)", worst < 1e-4, $"{worst:0.0e0}");
}
{
    var c = new SoundSettings { Volume = 99, Treble = double.NaN, Gun = -5 }.Clamped();
    Check("범위를 벗어난 설정을 바로잡음", c is { Volume: 24, Treble: 100, Gun: 0, Foot: 8 });
}
{
    var j = new JitterBuffer(4); var o = new float[960]; var one = Enumerable.Repeat(1f, 256).ToArray();
    j.Read(o); bool silent = o.All(v => v == 0) && j.Underruns == 0;
    for (int r = 0; r < 200; r++) { for (int k = 0; k < (r % 4 == 3 ? 3 : 4); k++) j.Write(one); if (r > 0) j.Read(o); }   // 10 ms마다 480표본씩 주고받는 실제 상황
    Check("버퍼: 차기 전에는 무음, 이후 끊김 없음", silent && j.Underruns == 0 && o.All(v => v > .99), $"끊김 {j.Underruns} 보정 {j.Drops}");
    for (int r = 0; r < 50; r++) j.Write(one);
    Check("버퍼: 밀리면 줄임", j.Drops > 0);
    for (int r = 0; r < 10; r++) j.Read(o);
    Check("버퍼: 바닥나면 무음과 끊김 기록", j.Underruns >= 1 && o.All(v => v == 0));
}
{
    var dir = Directory.CreateTempSubdirectory("feq").FullName;
    try
    {
        var x = Noise(900, 0.5);
        using (var r = new Recorder(dir, "t", minFreeGb: 0, partMinutes: 1.0 / 60)) for (int i = 0; i < x.Length; i += 256) r.Push(x.AsSpan(i, 256));
        var files = Directory.GetFiles(dir).Order().ToArray(); var all = files.SelectMany(p => File.ReadAllBytes(p).Skip(44)).ToArray();
        bool same = all.Length == x.Length * 3;
        for (int i = 0; same && i < x.Length; i++) same = Math.Abs((((sbyte)all[3 * i + 2] << 16) | (all[3 * i + 1] << 8) | all[3 * i]) / 8388608f - x[i]) < 2e-7;
        Check("녹음: 나눠 저장하고 값이 그대로", files.Length == 3 && same, $"파일 {files.Length}개");
        using var full = new Recorder(dir, "u", maxGb: 0, minFreeGb: 0); full.Push(x.AsSpan(0, 256)); Thread.Sleep(300);
        Check("녹음: 용량이 차면 이유를 남기고 멈춤", full.Stopped != null);
        var log = new SessionLog(dir, "t"); log.Write(1.5, "시작", "a", 12, true, 0, 0, 0, 0); log.Write(2, "v", "10", 10, false, 1, 2, 3, 4);
        var lines = File.ReadAllLines(Path.Combine(dir, "t.csv")); Check("기록: 머리줄과 두 줄", lines.Length == 3 && lines[2].EndsWith(",2.0,v,10,10,꺼짐,1,2,3,4"), lines[^1]);
    }
    finally { Directory.Delete(dir, true); }
}
{
    int[] games = []; var at = new Dictionary<string, string?> { ["pubg"] = "speaker" }; int sets = 0; bool refuse = false;
    GameRouter New() => new(() => games, _ => at["pubg"], (_, d) => { if (refuse) throw new InvalidOperationException("거절"); at["pubg"] = d; sets++; });
    var r = New();
    r.Update(true, "cable", null); Check("출력: PUBG가 없으면 아무것도 안 함", sets == 0 && !r.Routed && !r.Running);
    games = [7, 8]; r.Update(true, "cable", null); Check("출력: 나중에 켠 PUBG를 케이블로", at["pubg"] == "cable" && r is { Routed: true, AtCable: true, Previous: "speaker" });
    r.Update(true, "cable", null); Check("출력: 이미 바꿨으면 다시 안 바꿈", sets == 1);
    r.Update(false, "cable", null); Check("출력: 끄면 원래 장치로", at["pubg"] == "speaker" && r is { Routed: false, AtCable: false, Previous: null });
    r.Update(true, "cable", null); at["pubg"] = "tv"; r.Update(true, "cable", null); r.Update(false, "cable", null);
    Check("출력: 사용자가 직접 바꾼 것은 그대로", at["pubg"] == "tv" && !r.Routed);
    at["pubg"] = "cable"; r.Update(true, "cable", null); r.Update(false, "cable", null); Check("출력: 처음부터 케이블이었으면 기본값으로", at["pubg"] == null);
    r.Update(true, "cable", "phone"); r.Update(false, "cable", "phone"); Check("출력: 기본 출력이 케이블이면 헤드폰으로", at["pubg"] == "phone");
    at["pubg"] = null; r.Update(true, "cable", null); games = []; r.Update(false, "cable", null); bool kept = r.Routed && at["pubg"] == "cable";
    var next = New(); (next.Routed, next.Previous) = (r.Routed, r.Previous); games = [9]; next.Update(false, "cable", null);
    Check("출력: PUBG가 먼저 꺼지면 다음에 켤 때 되돌림", kept && at["pubg"] == null && !next.Routed);
    at["pubg"] = "cable"; next.Update(false, "cable", null); bool left = at["pubg"] == "cable"; next.ForceRelease(); next.Update(false, "cable", null);
    Check("출력: 직접 지정한 케이블은 눌렀을 때만 되돌림", left && at["pubg"] == null && !next.Routed);
    refuse = true; next.Update(true, "cable", null); bool told = next.Error != null && !next.Routed; refuse = false; next.Update(true, "cable", null);
    Check("출력: 실패하면 알리고 다시 시도", told && next is { Error: null, AtCable: true });
    foreach (int[] order in new int[][] { [1, 2], [2, 1] })   // 1은 소리를 내지 않아 윈도우가 거절하는 껍데기 프로세스
    {
        string? body = "speaker"; int[] seen = [1];
        var two = new GameRouter(() => seen, id => id == 1 ? throw new ArgumentException("거절") : body, (id, d) => { if (id == 1) throw new ArgumentException("거절"); body = d; });
        two.Update(true, "cable", null); bool alone = two.Error != null && !two.Routed && !two.AtCable;
        seen = order; two.Update(true, "cable", null); bool sent = body == "cable" && two is { Error: null, AtCable: true, Routed: true, Previous: "speaker" };
        two.Update(false, "cable", null);
        Check("출력: 프로세스 하나가 거절돼도 본체는 바꾸고 되돌림", alone && sent && body == "speaker" && two is { Error: null, AtCable: false, Routed: false });
    }
}
Console.WriteLine(failed == 0 ? "모두 통과" : $"{failed}개 실패");
return failed;
