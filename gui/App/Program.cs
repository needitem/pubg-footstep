using System.Diagnostics;
using System.Drawing.Imaging;

namespace FootstepEq.App;

static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        if (args is ["--selftest", var picture]) return SelfTest(picture);
        using var one = new Mutex(true, "PUBG_Footstep_GUI", out bool first);
        if (!first) { MessageBox.Show("이미 실행 중입니다.", "PUBG 발소리 필터"); return 1; }
        Application.Run(new MainForm());
        return 0;
    }

    /// <summary>창을 띄우지 않고 화면 모양을 그림으로 저장하고, 처리 시간과 소리 장치를 확인한다.</summary>
    static int SelfTest(string picture)
    {
        var lines = new List<string>();
        using (var f = new MainForm(true))
        {
            f.StartPosition = FormStartPosition.Manual; f.Location = Environment.UserInteractive ? new Point(-20000, -20000) : Point.Empty; f.ShowInTaskbar = false; f.Show(); f.Refresh(); Application.DoEvents();
            using var b = new Bitmap(f.Width, f.Height); f.DrawToBitmap(b, new Rectangle(Point.Empty, f.Size)); f.AddPhone(b); b.Save(picture, ImageFormat.Png);
        }
        var filter = new FootstepFilter(); var x = new float[256]; var y = new float[256]; var r = new Random(0); var ms = new List<double>();
        for (int i = 0; i < 1500; i++) { for (int k = 0; k < 256; k++) x[k] = (float)(r.NextDouble() - .5) * .02f; long t = Stopwatch.GetTimestamp(); filter.Process(x, y); ms.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds); }
        ms.Sort();
        lines.Add($"처리 시간 중앙값 {ms[750]:0.00} ms, 상위 1% {ms[1485]:0.00} ms (한도 2.67 ms)");
        try
        {
            if (AudioRunner.CableOutput() is { } cable && (AudioRunner.DefaultOutput() is { } d && !AudioRunner.IsCable(d.Name) ? d : AudioRunner.Outputs().FirstOrDefault()) is { } phone)
            {
                var folder = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(picture))!, "data");
                using var run = new AudioRunner(cable, phone, new(), false, 4, true, folder);
                Thread.Sleep(1000);
                var (b0, t0, u0) = (run.Blocks, Stopwatch.GetTimestamp(), run.Underruns);
                Thread.Sleep(5000);
                lines.Add($"소리 장치 5초: 초당 {(run.Blocks - b0) * 128 / Stopwatch.GetElapsedTime(t0).TotalSeconds:0}표본, 끊김 {run.Underruns - u0}(시작 때 {u0}), 보정 {run.Drops}, 장치경고 {run.Warnings}, 오류 {run.Error ?? "없음"}, 녹음 {run.RecordProblem ?? "정상"}");
            }
        }
        catch (Exception e) { lines.Add("소리 장치 시험 실패: " + e.Message); }
        try { lines.Add($"가상 케이블: {(AudioRunner.CableOutput() != null ? "있음" : "없음")}, 헤드폰 후보 {AudioRunner.Outputs().Count}개"); }
        catch (Exception e) { lines.Add("소리 장치 확인 실패: " + e.Message); }
        try
        {
            // 이 시험 프로그램 자신의 출력만 잠깐 케이블로 바꿔 본다. PUBG는 건드리지 않는다
            int me = Environment.ProcessId; var before = GameOutput.Get(me); var input = GameOutput.CableInput();
            GameOutput.Set(me, input); var during = GameOutput.Get(me); var heard = AudioRunner.DefaultOutput()?.Name;
            GameOutput.Set(me, before); var after = GameOutput.Get(me);
            lines.Add($"출력 전환: {(input != null && string.Equals(during, input, StringComparison.OrdinalIgnoreCase) ? "됨" : "안 됨")}, 바뀐 동안 기본 출력 {heard}, 되돌림 {(after == before ? "됨" : "안 됨")}, PUBG 실행 {GameOutput.Find().Length}개");
        }
        catch (Exception e) { lines.Add("출력 전환 시험 실패: " + e.Message); }
        File.WriteAllLines(picture + ".txt", lines);
        return 0;
    }
}
