using System.Diagnostics;

namespace FootstepEq.App;

sealed class MainForm : Form
{
    readonly AppSettings settings;
    readonly bool preview;
    AudioRunner? runner;
    Device? cable;
    bool bypass, loading;
    int ticks, quietTicks;
    DateTime saveAt = DateTime.MaxValue;
    readonly System.Windows.Forms.Timer timer = new() { Interval = 100 };
    readonly Button power = new(), compare = new();
    readonly Label status = new(), hint = new(), cableState = new(), gameState = new();
    readonly Meter inMeter = new(), outMeter = new();
    readonly ComboBox phones = new() { DropDownStyle = ComboBoxStyle.DropDownList, DrawMode = DrawMode.OwnerDrawFixed, FlatStyle = FlatStyle.Flat, BackColor = Theme.Back, ForeColor = Theme.Text, Dock = DockStyle.Fill };
    readonly CheckBox record = new(), autoStart = new(), stable = new();
    readonly Slider volume = new() { Max = 24, Step = 1, Normal = 12 }, treble = new() { Max = 200, Step = 5, Normal = 100 },
        gun = new() { Max = 150, Step = 5, Normal = 100 }, foot = new() { Max = 16, Step = 1, Normal = 8 };
    readonly Button cableButton;
    readonly GameRouter router = new(GameOutput.Find, GameOutput.Get, GameOutput.Set);

    public MainForm(bool preview = false)
    {
        this.preview = preview;
        settings = preview ? new() : AppSettings.Load(out var problem) is var s && problem is { } p ? Warn(s, p) : s;
        (router.Routed, router.Previous) = (settings.GameRouted, settings.GamePrevious);
        SuspendLayout();
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Text = "PUBG 발소리 필터";
        Font = Theme.Font(9.5f);
        BackColor = Theme.Back; ForeColor = Theme.Text;
        FormBorderStyle = FormBorderStyle.FixedSingle; MaximizeBox = false; StartPosition = FormStartPosition.CenterScreen;
        try { Icon = Icon.ExtractAssociatedIcon(Environment.ProcessPath!); } catch (Exception e) when (e is ArgumentException or IOException) { }
        ClientSize = new Size(560, 692);

        var root = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, Padding = new Padding(16, 14, 16, 12), AutoScroll = true };
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        Controls.Add(root);

        // 1. 켜기
        Style(power, "필터 켜기", Theme.Accent, Color.Black);
        power.Font = Theme.Font(15, true); power.Dock = DockStyle.Fill; power.Height = 58; power.Margin = new Padding(0, 0, 0, 8);
        power.Click += (_, _) => Toggle();
        Row(root, power, 66);
        status.Font = Theme.Font(10.5f, true); status.Dock = DockStyle.Fill; status.TextAlign = ContentAlignment.MiddleLeft;
        Row(root, status, 24);
        hint.ForeColor = Theme.Dim; hint.Dock = DockStyle.Fill;
        Row(root, hint, 38);
        var meters = Grid(4, 24); meters.ColumnStyles.Add(new(SizeType.Absolute, 74)); meters.ColumnStyles.Add(new(SizeType.Percent, 50)); meters.ColumnStyles.Add(new(SizeType.Absolute, 74)); meters.ColumnStyles.Add(new(SizeType.Percent, 50));
        meters.Controls.Add(Dim("게임 소리"), 0, 0); meters.Controls.Add(inMeter, 1, 0); meters.Controls.Add(Dim("  헤드폰"), 2, 0); meters.Controls.Add(outMeter, 3, 0);
        foreach (var m in new[] { inMeter, outMeter }) { m.Dock = DockStyle.Fill; m.Margin = new Padding(0, 8, 0, 8); }
        Row(root, meters, 26);

        // 2. 소리 조절
        var sound = Card(root, 268);
        Knob(sound, "전체 음량", "헤드폰으로 나가는 크기. 귀가 아프면 이것부터 낮추세요", volume, v => $"+{v:0} dB");
        Knob(sound, "따가운 고음 줄이기", "높일수록 부드럽고, 낮출수록 날카롭고 또렷합니다", treble, v => v == 0 ? "끔" : $"{v:0}%");
        Knob(sound, "총소리 누르기", "눈앞의 총소리가 너무 안 들리면 낮추세요", gun, v => v == 0 ? "끔" : $"{v:0}%");
        Knob(sound, "발소리 강조", "발소리로 판단한 소리를 더 키우는 양", foot, v => v == 0 ? "끔" : $"+{v:0} dB");
        var buttons = Grid(3, 36); buttons.Margin = new Padding(0, 4, 0, 0);
        buttons.ColumnStyles.Add(new(SizeType.Percent, 100)); buttons.ColumnStyles.Add(new(SizeType.Absolute, 170)); buttons.ColumnStyles.Add(new(SizeType.Absolute, 110));
        var reset = new Button(); Style(reset, "기본값으로", Theme.Line, Theme.Text); reset.Click += (_, _) => { ShowSound(new()); SoundMoved("기본값"); };
        Style(compare, "원래 소리와 비교", Theme.Line, Theme.Text); compare.Click += (_, _) => { bypass = !bypass; if (runner != null) { runner.Filter.Bypass = bypass; runner.Log("b", bypass ? "꺼짐" : "켜짐"); } Refresh2(); };
        buttons.Controls.Add(Dim("바꾸면 바로 들립니다"), 0, 0); buttons.Controls.Add(compare, 1, 0); buttons.Controls.Add(reset, 2, 0);
        Row(sound, buttons, 40);

        // 3. 연결
        var link = Card(root, 122);
        cableButton = Small("설치 페이지", () => Open("https://vb-audio.com/Cable/"));
        Line(link, "가상 케이블", cableState, cableButton);
        Line(link, "헤드폰", phones, Small("새로 고침", LoadDevices));
        Line(link, "PUBG 출력", gameState, Small("볼륨 믹서", () => Open("ms-settings:apps-volume")));

        // 4. 기타
        var etc = Card(root, 92);
        var checks = Grid(3, 30); for (int i = 0; i < 3; i++) checks.ColumnStyles.Add(new(SizeType.Percent, 33.3f));
        Check(record, "원래 소리 녹음", settings.Record, v => settings.Record = v); Check(autoStart, "실행하면 바로 켜기", settings.AutoStart, v => settings.AutoStart = v); Check(stable, "끊김 줄이기", settings.Stable, v => settings.Stable = v);
        checks.Controls.Add(record, 0, 0); checks.Controls.Add(autoStart, 1, 0); checks.Controls.Add(stable, 2, 0);
        Row(etc, checks, 30);
        var last = Grid(3, 34); last.ColumnStyles.Add(new(SizeType.Percent, 100)); last.ColumnStyles.Add(new(SizeType.Absolute, 170)); last.ColumnStyles.Add(new(SizeType.Absolute, 110));
        last.Controls.Add(Dim("녹음에는 음성 채팅도 들어갑니다"), 0, 0);
        last.Controls.Add(Small("소리가 안 나요?", Recover), 1, 0); last.Controls.Add(Small("녹음 폴더", OpenData), 2, 0);
        Row(etc, last, 34);
        foreach (var p2 in new[] { root, sound, link, etc }) { p2.RowStyles.Add(new RowStyle(SizeType.Percent, 100)); p2.RowCount = p2.RowStyles.Count; }   // 남는 높이는 빈 줄이 갖는다
        var tips = new ToolTip { AutoPopDelay = 15000 };
        tips.SetToolTip(stable, "소리가 끊길 때만 켜세요. 소리가 약 11 ms 늦어집니다.");
        tips.SetToolTip(record, "필터를 거치기 전 소리를 이 PC에만 저장합니다. 1시간에 약 1 GB, 최대 50 GB.");
        tips.SetToolTip(compare, "필터를 잠깐 끄고 게임 원래 소리를 그대로 듣습니다. 총소리가 갑자기 커지니 조심하세요.");

        ShowSound(settings.Sound);
        foreach (var (slider, name) in new[] { (volume, "v"), (treble, "고음"), (gun, "총"), (foot, "강조") }) slider.Moved += () => SoundMoved(name);
        phones.ItemHeight = 20;
        phones.DrawItem += (_, e) =>
        {
            bool edit = (e.State & DrawItemState.ComboBoxEdit) != 0;
            DrawPhone(e.Graphics, e.Bounds, e.Index, !edit && (e.State & DrawItemState.Selected) != 0);
        };
        phones.SelectedIndexChanged += (_, _) =>
        {
            if (loading || phones.SelectedItem is not Item i) return;
            (settings.HeadphoneId, settings.HeadphoneName) = (i.Device.Id, i.Device.Name);
            SaveSoon(); Restart();
        };
        if (preview) { cable = new("", ""); phones.Items.Add(new Item(new("", "헤드폰 (예시)"))); phones.SelectedIndex = 0; } else LoadDevices();
        ResumeLayout(true);
        timer.Tick += (_, _) => Tick();
        Refresh2();
        if (!preview) { timer.Start(); Shown += (_, _) => { if (settings.AutoStart) Start(); else Route(); }; }
    }

    void DrawPhone(Graphics g, Rectangle at, int index, bool picked)
    {
        using var back = new SolidBrush(picked ? Theme.Line : Theme.Back);
        g.FillRectangle(back, at);
        TextRenderer.DrawText(g, index < 0 ? "헤드폰을 고르세요" : phones.Items[index]!.ToString(), phones.Font, at, index < 0 ? Theme.Dim : Theme.Text, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
    }

    /// <summary>창 그림을 저장할 때 윈도우가 선택 칸의 글자를 빼먹어 같은 방법으로 덧그린다.</summary>
    public void AddPhone(Bitmap b)
    {
        using var g = Graphics.FromImage(b);
        var at = phones.PointToScreen(Point.Empty);
        DrawPhone(g, new Rectangle(at.X - Left + 3, at.Y - Top + 3, phones.Width - 24, phones.Height - 6), phones.SelectedIndex, false);
    }

    sealed record Item(Device Device) { public override string ToString() => Device.Name; }

    AppSettings Warn(AppSettings s, string message) { Shown += (_, _) => MessageBox.Show(this, message, Text); return s; }

    // ---- 화면 부품 ----
    static TableLayoutPanel Grid(int columns, int height) => new() { ColumnCount = columns, RowCount = 1, Dock = DockStyle.Fill, Height = height, Margin = Padding.Empty };
    static void Row(TableLayoutPanel p, Control c, int height) { p.RowStyles.Add(new RowStyle(SizeType.Absolute, height)); p.RowCount = p.RowStyles.Count; p.Controls.Add(c, 0, p.RowCount - 1); }
    static Label Dim(string t) => new() { Text = t, ForeColor = Theme.Dim, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft, Margin = Padding.Empty, AutoEllipsis = true };
    static void Style(Button b, string text, Color back, Color fore)
    {
        b.Text = text; b.BackColor = back; b.ForeColor = fore; b.FlatStyle = FlatStyle.Flat; b.FlatAppearance.BorderSize = 0; b.Dock = DockStyle.Fill; b.Cursor = Cursors.Hand; b.Margin = new Padding(6, 2, 0, 2);
    }
    static Button Small(string text, Action click) { var b = new Button(); Style(b, text, Theme.Line, Theme.Text); b.Click += (_, _) => click(); return b; }

    static TableLayoutPanel Card(TableLayoutPanel root, int height)
    {
        var p = new TableLayoutPanel { ColumnCount = 1, Dock = DockStyle.Fill, BackColor = Theme.Card, Padding = new Padding(14, 8, 14, 8), Margin = new Padding(0, 8, 0, 0) };
        p.ColumnStyles.Add(new(SizeType.Percent, 100));
        Row(root, p, height + 8);
        return p;
    }

    void Knob(TableLayoutPanel p, string name, string help, Slider s, Func<double, string> show)
    {
        var g = Grid(3, 54);
        g.RowCount = 2; g.RowStyles.Add(new(SizeType.Absolute, 30)); g.RowStyles.Add(new(SizeType.Absolute, 20));
        g.ColumnStyles.Add(new(SizeType.Absolute, 140)); g.ColumnStyles.Add(new(SizeType.Percent, 100)); g.ColumnStyles.Add(new(SizeType.Absolute, 64));
        var title = new Label { Text = name, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft, Margin = Padding.Empty };
        var value = new Label { Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleRight, Font = Theme.Font(10.5f, true), ForeColor = Theme.Accent, Margin = Padding.Empty };
        s.Dock = DockStyle.Fill; s.Margin = Padding.Empty; s.AccessibleName = name;
        s.Tag = () => value.Text = show(s.Value);
        var small = Dim(help); small.Font = Theme.Font(8.5f); small.TextAlign = ContentAlignment.TopLeft;
        g.Controls.Add(title, 0, 0); g.Controls.Add(s, 1, 0); g.Controls.Add(value, 2, 0); g.Controls.Add(small, 0, 1); g.SetColumnSpan(small, 3);
        Row(p, g, 53);
    }

    static void Line(TableLayoutPanel p, string name, Control middle, Button button)
    {
        var g = Grid(3, 34);
        g.ColumnStyles.Add(new(SizeType.Absolute, 84)); g.ColumnStyles.Add(new(SizeType.Percent, 100)); g.ColumnStyles.Add(new(SizeType.Absolute, 110));
        middle.Margin = new Padding(0, 4, 0, 0); if (middle is Label l) { l.Dock = DockStyle.Fill; l.TextAlign = ContentAlignment.MiddleLeft; l.Margin = Padding.Empty; l.AutoEllipsis = true; }
        g.Controls.Add(Dim(name), 0, 0); g.Controls.Add(middle, 1, 0); g.Controls.Add(button, 2, 0);
        Row(p, g, 35);
    }

    void Check(CheckBox c, string text, bool on, Action<bool> set)
    {
        c.Text = text; c.Checked = on; c.Dock = DockStyle.Fill; c.Margin = Padding.Empty; c.Cursor = Cursors.Hand;
        c.CheckedChanged += (_, _) => { set(c.Checked); SaveSoon(); if (c != autoStart) Restart(); };
    }

    // ---- 동작 ----
    void ShowSound(SoundSettings s)
    {
        (volume.Value, treble.Value, gun.Value, foot.Value) = (s.Volume, s.Treble, s.Gun, s.Foot);
        foreach (var k in new[] { volume, treble, gun, foot }) (k.Tag as Delegate)?.DynamicInvoke();
    }

    void SoundMoved(string what)
    {
        settings.Sound = new SoundSettings { Volume = volume.Value, Treble = treble.Value, Gun = gun.Value, Foot = foot.Value };
        ShowSound(settings.Sound);
        if (runner != null) { runner.Filter.Settings = settings.Sound; pendingLog = what; }
        SaveSoon();
    }
    string? pendingLog;

    void SaveSoon() => saveAt = DateTime.Now.AddMilliseconds(600);   // 끄는 동안 매번 쓰지 않는다
    void SaveNow()
    {
        saveAt = DateTime.MaxValue;
        if (preview) return;
        if (pendingLog is { } what && runner != null)
        {
            var s = settings.Sound;
            runner.Log(what, what switch { "v" => $"{s.Volume:0}", "고음" => $"{s.Treble:0}", "총" => $"{s.Gun:0}", "강조" => $"{s.Foot:0}", _ => "" });
        }
        pendingLog = null;
        if (settings.Save() is { } problem) hint.Text = problem;
    }

    void LoadDevices()
    {
        loading = true;
        try
        {
            cable = AudioRunner.CableOutput();
            var list = AudioRunner.Outputs();
            phones.Items.Clear();
            foreach (var d in list) phones.Items.Add(new Item(d));
            var usual = AudioRunner.DefaultOutput();
            var pick = list.FirstOrDefault(d => d.Id == settings.HeadphoneId) ?? list.FirstOrDefault(d => d.Name == settings.HeadphoneName) ?? list.FirstOrDefault(d => d.Id == usual?.Id);
            phones.SelectedIndex = pick == null ? -1 : list.IndexOf(pick);
        }
        catch (Exception e) { MessageBox.Show(this, "소리 장치를 읽지 못했습니다.\n" + e.Message, Text); }
        finally { loading = false; }
        Refresh2();
    }

    void Toggle() { if (runner == null) Start(); else { Stop(); Route(); } }

    /// <summary>PUBG 출력을 필터가 켜져 있으면 케이블로, 꺼져 있으면 원래대로 둔다.</summary>
    void Route()
    {
        if (preview) return;
        string? input = null, fallback = null;
        try
        {
            input = GameOutput.CableInput();
            if (AudioRunner.DefaultOutput() is { } d && AudioRunner.IsCable(d.Name)) fallback = settings.HeadphoneId;   // 기본 출력이 케이블이면 기본값으로 되돌려도 안 들린다
        }
        catch (Exception) { }   // 장치가 바뀌는 중이다. 다음에 다시 본다
        router.Update(runner != null, input, fallback);
        if ((settings.GameRouted, settings.GamePrevious) != (router.Routed, router.Previous))
        {
            (settings.GameRouted, settings.GamePrevious) = (router.Routed, router.Previous);
            runner?.Log("PUBG 출력", "케이블");
            SaveSoon();
        }
        Refresh2();
    }

    void Start()
    {
        LoadDevices();
        if (cable == null)
        {
            if (MessageBox.Show(this, "가상 케이블(VB-CABLE)이 없습니다. 게임 소리를 필터로 넘겨받는 데 필요합니다.\n\n설치 페이지를 열까요? 설치한 뒤에는 PC를 다시 켜 주세요.", Text, MessageBoxButtons.YesNo) == DialogResult.Yes) Open("https://vb-audio.com/Cable/");
            return;
        }
        if (phones.SelectedItem is not Item item) { MessageBox.Show(this, "소리를 들을 헤드폰을 먼저 고르세요.", Text); phones.Focus(); return; }
        Cursor = Cursors.WaitCursor;
        try
        {
            runner = new AudioRunner(cable, item.Device, settings.Sound, bypass, settings.Stable ? 8 : 4, settings.Record, Path.Combine(AppSettings.Folder, "data"));
            (settings.HeadphoneId, settings.HeadphoneName) = (item.Device.Id, item.Device.Name);
            quietTicks = 0;
            SaveSoon();
        }
        catch (Exception e) { MessageBox.Show(this, "필터를 켜지 못했습니다.\n\n" + e.Message, Text); }
        finally { Cursor = Cursors.Default; }
        Route();
    }

    void Stop() { if (pendingLog != null) SaveNow(); var r = runner; runner = null; r?.Dispose(); inMeter.Show(0); outMeter.Show(0); Refresh2(); }
    void Restart() { if (runner != null) { Stop(); Start(); } }

    void Tick()
    {
        ticks++;
        if (DateTime.Now >= saveAt) SaveNow();
        if (ticks % 20 == 0) Route();   // PUBG를 나중에 켜거나 다시 켜도 따라간다
        if (runner == null) { inMeter.Show(0); outMeter.Show(0); return; }
        if (runner.Error is { } e)
        {
            Stop();
            LoadDevices();
            Route();
            status.Text = "필터가 멈췄습니다"; status.ForeColor = Theme.Bad; hint.Text = e + " 장치를 확인하고 다시 켜 주세요.";
            return;
        }
        var (i, o) = runner.TakePeaks();
        inMeter.Show(i); outMeter.Show(o);
        quietTicks = i > 1e-4 ? 0 : quietTicks + 1;
        if (ticks % 10 == 0) { runner.LogGaps(); Refresh2(); }
    }

    void Refresh2()
    {
        bool on = runner != null;
        power.Text = on ? "필터 끄기" : "필터 켜기";
        power.BackColor = on ? Theme.Line : Theme.Accent; power.ForeColor = on ? Theme.Text : Color.Black;
        compare.Text = bypass ? "필터 소리로 돌아가기" : "원래 소리와 비교"; compare.BackColor = bypass ? Theme.Accent : Theme.Line; compare.ForeColor = bypass ? Color.Black : Theme.Text;
        cableState.Text = cable != null ? "설치됨" : "설치되지 않음"; cableState.ForeColor = cable != null ? Theme.Good : Theme.Bad; cableButton.Visible = cable == null;
        bool sounding = on && quietTicks < 30;
        (gameState.Text, gameState.ForeColor) = !on ? (router.AtCable ? "필터 쪽에 연결됨 (지금은 안 들림)" : router.Running ? "원래 장치로 나가는 중" : "필터를 켜면 자동으로 연결", router.AtCable ? Theme.Accent : Theme.Dim)
            : sounding ? ("소리가 들어오고 있음", Theme.Good)
            : !router.Running ? ("PUBG를 기다리는 중", Theme.Accent)
            : router.AtCable ? ("연결됨, 아직 소리 없음", Theme.Accent) : ("연결되지 않음", Theme.Bad);
        if (!on)
        {
            status.Text = "꺼져 있음"; status.ForeColor = Theme.Dim;
            hint.Text = router.Error is { } x ? "PUBG 출력을 되돌리지 못했습니다. 볼륨 믹서에서 '기본값'으로 바꾸세요. " + x
                : router.AtCable ? "PUBG 소리가 필터 쪽으로 나가고 있어 들리지 않습니다. 필터를 켜거나 '소리가 안 나요?'를 누르세요."
                : router.Routed ? "PUBG가 먼저 꺼져 출력을 되돌리지 못했습니다. 이 창을 켜 둔 채 PUBG를 실행하면 자동으로 되돌립니다."
                : "필터를 켜면 PUBG 출력이 자동으로 필터에 연결되고, 끄면 원래대로 돌아갑니다.";
            return;
        }
        status.Text = (bypass ? "원래 소리로 듣는 중" : "필터 켜짐") + $"   {runner!.Elapsed:h\\:mm\\:ss}" + (runner.Recording ? "   ● 녹음 중" : ""); status.ForeColor = bypass ? Theme.Accent : Theme.Good;
        hint.Text = !sounding ? (router.Error is { } x2 ? "PUBG 출력을 자동으로 바꾸지 못했습니다. 볼륨 믹서에서 'CABLE Input'으로 바꾸세요. " + x2
                : !router.Running ? "PUBG를 켜면 자동으로 연결됩니다."
                : router.AtCable ? "PUBG에 연결했습니다. 게임 소리가 나는데도 이대로면 PUBG를 다시 켜 주세요."
                : "PUBG 출력이 다른 장치로 되어 있습니다. 필터를 껐다 켜면 다시 연결합니다.")
            : runner.RecordProblem is { } r ? "녹음이 멈췄습니다(소리는 계속 나옵니다): " + r
            : runner.LogProblem is { } l ? "기록을 저장하지 못합니다(소리는 계속 나옵니다): " + l
            : runner.Underruns > 5 + runner.Elapsed.TotalMinutes ? $"소리가 {runner.Underruns}번 끊겼습니다. 거슬리면 '끊김 줄이기'를 켜세요." : "정상입니다.";
    }

    void Open(string address)
    {
        try { Process.Start(new ProcessStartInfo(address) { UseShellExecute = true }); }
        catch (Exception e) { MessageBox.Show(this, $"열지 못했습니다: {address}\n{e.Message}", Text); }
    }

    void OpenData() { try { Open(Directory.CreateDirectory(Path.Combine(AppSettings.Folder, "data", "play")).FullName); } catch (Exception e) when (e is IOException or UnauthorizedAccessException) { MessageBox.Show(this, e.Message, Text); } }

    void Recover()
    {
        string extra = "";
        try { if (AudioRunner.DefaultOutput() is { } d && AudioRunner.IsCable(d.Name)) extra = "\n\n※ 지금 윈도우 기본 출력이 가상 케이블입니다. 모든 소리가 안 들릴 수 있으니 소리 설정에서 헤드폰으로 바꾸세요."; } catch (Exception) { }
        if (MessageBox.Show(this, "필터를 끄고 PUBG 출력을 원래대로 되돌릴까요?\n\nPUBG를 켜 둔 상태에서 누르면 바로 되돌립니다. 그래도 안 들리면 PUBG를 다시 켜 주세요.\n총소리가 갑자기 커질 수 있으니 헤드폰 볼륨을 먼저 낮추세요." + extra, "소리가 안 나요?", MessageBoxButtons.YesNo) != DialogResult.Yes) return;
        Stop();
        router.ForceRelease();   // 예전에 볼륨 믹서에서 직접 지정한 것도 되돌린다
        Route();
        if (router.Error != null || router.AtCable) Open("ms-settings:apps-volume");
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (runner != null && e.CloseReason == CloseReason.UserClosing
            && MessageBox.Show(this, "닫으면 필터가 꺼지고 PUBG 소리가 원래대로 나옵니다. 총소리가 갑자기 커질 수 있습니다. 닫을까요?", Text, MessageBoxButtons.YesNo) != DialogResult.Yes) { e.Cancel = true; return; }
        timer.Stop();
        Stop();
        Route();
        if (saveAt != DateTime.MaxValue) SaveNow();
        base.OnFormClosing(e);
    }
}
