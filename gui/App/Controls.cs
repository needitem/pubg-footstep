using System.ComponentModel;
using System.Drawing.Drawing2D;

namespace FootstepEq.App;

static class Theme
{
    public static readonly Color Back = Color.FromArgb(24, 26, 31), Card = Color.FromArgb(34, 37, 44), Line = Color.FromArgb(62, 67, 78), Text = Color.FromArgb(236, 238, 242),
        Dim = Color.FromArgb(164, 170, 182), Accent = Color.FromArgb(242, 169, 59), Good = Color.FromArgb(76, 175, 110), Bad = Color.FromArgb(232, 104, 92);
    public static Font Font(float size, bool bold = false) => new("맑은 고딕", size, bold ? FontStyle.Bold : FontStyle.Regular);
}

/// <summary>기본값 눈금이 보이는 슬라이더. 두 번 누르면 기본값, 화살표·휠로 한 칸씩 움직인다.</summary>
sealed class Slider : Control
{
    double value;
    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)] public double Max { get; init; } = 100;
    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)] public double Step { get; init; } = 1;
    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)] public double Normal { get; init; }
    public event Action? Moved;

    public Slider()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.UserPaint | ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
        TabStop = true; Cursor = Cursors.Hand; AccessibleRole = AccessibleRole.Slider;
    }

    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)]
    public double Value
    {
        get => value;
        set { this.value = Math.Clamp(Math.Round(value / Step) * Step, 0, Max); AccessibleDescription = this.value.ToString("0.#"); Invalidate(); }
    }

    int Pad => Height / 3;
    float X(double v) => Pad + (float)(v / Max) * (Width - 2 * Pad);
    void SetByUser(double v) { double old = value; Value = v; if (value != old) Moved?.Invoke(); }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Parent?.BackColor ?? Theme.Card);
        float y = Height / 2f, t = Math.Max(4, Height / 7f), r = Height * .28f;
        using Pen back = new(Theme.Line, t) { StartCap = LineCap.Round, EndCap = LineCap.Round }, on = new(Theme.Accent, t) { StartCap = LineCap.Round, EndCap = LineCap.Round }, tick = new(Theme.Dim, 2);
        g.DrawLine(tick, X(Normal), y - r - 2, X(Normal), y + r + 2);
        g.DrawLine(back, X(0), y, X(Max), y);
        if (value > 0) g.DrawLine(on, X(0), y, X(value), y);
        using var knob = new SolidBrush(Theme.Text);
        g.FillEllipse(knob, X(value) - r, y - r, 2 * r, 2 * r);
        if (Focused) { using var ring = new Pen(Theme.Accent, 2); g.DrawEllipse(ring, X(value) - r - 2, y - r - 2, 2 * r + 4, 2 * r + 4); }
    }

    protected override void OnMouseDown(MouseEventArgs e) { Focus(); if (e.Button == MouseButtons.Left) SetByUser(e.Clicks == 2 ? Normal : (e.X - Pad) / (double)(Width - 2 * Pad) * Max); }
    protected override void OnMouseMove(MouseEventArgs e) { if (e.Button == MouseButtons.Left && e.Clicks < 2 && Capture) SetByUser((e.X - Pad) / (double)(Width - 2 * Pad) * Max); }
    protected override void OnMouseWheel(MouseEventArgs e) { if (!Focused) return; SetByUser(value + Math.Sign(e.Delta) * Step); if (e is HandledMouseEventArgs h) h.Handled = true; }
    protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
    protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }
    protected override bool IsInputKey(Keys k) => k is Keys.Left or Keys.Right or Keys.Up or Keys.Down or Keys.Home || base.IsInputKey(k);
    protected override void OnKeyDown(KeyEventArgs e)
    {
        if (e.KeyCode is Keys.Left or Keys.Down) SetByUser(value - Step);
        else if (e.KeyCode is Keys.Right or Keys.Up) SetByUser(value + Step);
        else if (e.KeyCode is Keys.Home) SetByUser(Normal);
        base.OnKeyDown(e);
    }
}

sealed class Meter : Control
{
    double level;
    public Meter() => SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.UserPaint | ControlStyles.ResizeRedraw, true);
    /// <summary>최대 표본값(0~1)을 -60~0 dB 막대로 보인다. 내려갈 때는 서서히.</summary>
    public void Show(float peak) { level = Math.Max(peak > 0 ? Math.Clamp(1 + Math.Log10(peak) / 3, 0, 1) : 0, level - .06); Invalidate(); }
    protected override void OnPaint(PaintEventArgs e)
    {
        e.Graphics.Clear(Theme.Line);
        using var b = new SolidBrush(Theme.Good);
        e.Graphics.FillRectangle(b, 0, 0, (float)(Width * level), Height);
    }
}
