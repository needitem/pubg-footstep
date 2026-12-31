namespace FootstepEq;

/// <summary>사용자가 바꿀 수 있는 소리 값. 기본값은 게임에서 듣고 고른 값(2026-12-31).</summary>
public sealed record SoundSettings
{
    /// <summary>전체 음량(dB, 0~24)</summary>
    public double Volume { get; init; } = 12;
    /// <summary>따가운 고음 줄이기(%, 0~200). 100이면 3 kHz 위를 발소리 중심보다 더 키우지 않고 8 kHz까지 10 dB 더 낮춘다.</summary>
    public double Treble { get; init; } = 100;
    /// <summary>총소리 누르기(%, 0~150)</summary>
    public double Gun { get; init; } = 100;
    /// <summary>발소리 강조(dB, 0~16)</summary>
    public double Foot { get; init; } = 8;

    public SoundSettings Clamped()
    {
        static double C(double v, double hi, double normal) => double.IsFinite(v) ? Math.Clamp(v, 0, hi) : normal;
        return new() { Volume = C(Volume, 24, 12), Treble = C(Treble, 200, 100), Gun = C(Gun, 150, 100), Foot = C(Foot, 16, 8) };
    }
}

/// <summary>comp.py의 CompEngine + extract.attach와 같은 처리. 128표본을 넣으면 128표본이 나오고 512표본 늦는다.</summary>
public sealed class FootstepFilter
{
    const int Win = Dsp.Win, Hop = Dsp.Hop, Bins = Dsp.Bins, Bands = Dsp.Bands;
    const int CoreFrom = 8, CoreTo = 33, LoudFrom = 8, LoudTo = 86;   // 750~3000 Hz, 750~8000 Hz
    const double Target = -20, Ratio = 0.7, MaxUp = 20, MaxDown = 30, LoudDb = 13, CeilingDb = -9;
    static readonly double Fall = 10 * Math.Log10(Math.E) * Dsp.HopMs / 40;
    readonly GateModel gate = new();
    readonly Extractor extract = new();
    readonly float[] input = new float[2 * Win], feats = new float[2 * Bins], logBands = new float[Bands];
    readonly double[] re = new double[Win], im = new double[Win], power = new double[Bins], bands = new double[Bands], level = new double[Bands],
        gainDb = new double[Bands], gain = new double[Bins], output = new double[2 * Win];
    readonly float[] held = new float[2 * Hop], now = new float[2 * Hop];
    double loud = -120, heldReq = 1, limit = 1, lastVolume = double.NaN;
    static readonly double Release = 1 - Math.Exp(-Dsp.HopMs / 80);

    public volatile SoundSettings Settings = new();
    /// <summary>true면 원래 소리를 그대로 낸다(지연은 같다).</summary>
    public volatile bool Bypass;

    public FootstepFilter() => Array.Fill(level, -120);

    /// <summary>x, y: 좌우가 번갈아 놓인 256개(128표본).</summary>
    public void Process(ReadOnlySpan<float> x, Span<float> y)
    {
        if (x.Length != 2 * Hop || y.Length != 2 * Hop) throw new ArgumentException($"{Hop}표본씩 넣어야 합니다.");
        var s = Settings;
        bool bypass = Bypass;
        Array.Copy(input, 2 * Hop, input, 0, 2 * (Win - Hop));
        for (int i = 0; i < 2 * Hop; i++)
            input[2 * (Win - Hop) + i] = float.IsNaN(x[i]) ? 0 : float.IsInfinity(x[i]) ? MathF.CopySign(1, x[i]) : x[i];
        for (int i = 0; i < Win; i++) { re[i] = input[2 * i] * Dsp.Window[i]; im[i] = input[2 * i + 1] * Dsp.Window[i]; }
        Dsp.Fft(re, im, false);   // 왼쪽 + i·오른쪽을 한 번에 변환한다

        double loudNow = 1e-12;
        for (int k = 0; k < Bins; k++)
        {
            int m = (Win - k) % Win;
            double lr = (re[k] + re[m]) / 2, li = (im[k] - im[m]) / 2, rr = (im[k] + im[m]) / 2, ri = (re[m] - re[k]) / 2;
            double pl = lr * lr + li * li, pr = rr * rr + ri * ri;
            power[k] = pl + pr;
            feats[k] = (float)(Math.Log10(pl + 1e-7) / 4 + 1);
            feats[Bins + k] = (float)(Math.Log10(pr + 1e-7) / 4 + 1);
            if (k is >= LoudFrom and < LoudTo) loudNow += power[k];
        }
        extract.Step(feats);
        var mask = extract.Mask;
        Array.Clear(bands);
        for (int k = 0; k < Bins; k++)
        {
            double p = power[k] * mask[k] * mask[k];
            for (int b = 0; b < Bands; b++) bands[b] += p * Dsp.BandMatrix[k * Bands + b];
        }
        for (int b = 0; b < Bands; b++) logBands[b] = (float)(Math.Log10(bands[b] + 1e-7) / 4);
        gate.Step(logBands);
        for (int b = 0; b < Bands; b++)
        {
            level[b] = Math.Max(10 * Math.Log10(bands[b] + 1e-12), level[b] - Fall);   // 커질 때는 즉시, 작아질 때는 서서히
            double g = Math.Clamp((Target - level[b]) * Ratio, -MaxDown, MaxUp), sure = Math.Clamp((level[b] - gate.Floor[b] - 3) / 6, 0, 1);
            gainDb[b] = (g > 0 ? g * sure : g) + gate.Foot[b] * s.Foot * sure;
        }
        loud = Math.Max(10 * Math.Log10(loudNow), loud - Fall / 2);

        if (!bypass)
        {
            double core = 0, push = Math.Max(0, loud - LoudDb) * s.Gun / 100;
            for (int k = 0; k < Bins; k++)
            {
                double g = 0;
                for (int b = 0; b < Bands; b++) g += Dsp.BandMatrix[k * Bands + b] * gainDb[b];
                gain[k] = g;
                if (k is >= CoreFrom and < CoreTo) core += g / (CoreTo - CoreFrom);
            }
            double mix = Math.Min(1, s.Treble / 100), cut = 10 * Math.Max(1, s.Treble / 100);
            for (int k = 0; k < Bins; k++)
            {
                double hz = k * (double)Dsp.Rate / Win;
                if (hz > 3000) gain[k] += mix * Math.Min(0, core - cut * Math.Clamp((hz - 3000) / 5000, 0, 1) - gain[k]);
                double a = Dsp.Db(gain[k] - push) * mask[k];
                re[k] *= a; im[k] *= a;
                if (k > 0 && k < Win / 2) { re[Win - k] *= a; im[Win - k] *= a; }   // 배율이 실수이고 좌우가 같아 방향이 유지된다
            }
        }
        Dsp.Fft(re, im, true);
        for (int i = 0; i < Win; i++)
        {
            output[2 * i] += re[i] * Dsp.Window[i] * 0.5;
            output[2 * i + 1] += im[i] * Dsp.Window[i] * 0.5;
        }
        double volume = bypass ? 1 : Dsp.Db(s.Volume);
        if (double.IsNaN(lastVolume)) lastVolume = volume;
        for (int i = 0; i < Hop; i++)   // 음량을 움직일 때 튀지 않게 조금씩 바꾼다
        {
            double v = lastVolume + (volume - lastVolume) * (i + 1) / Hop;
            now[2 * i] = (float)(output[2 * i] * v);
            now[2 * i + 1] = (float)(output[2 * i + 1] * v);
        }
        lastVolume = volume;
        Array.Copy(output, 2 * Hop, output, 0, 2 * (Win - Hop));
        Array.Clear(output, 2 * (Win - Hop), 2 * Hop);
        Limit(y, bypass ? 1 : Dsp.Db(CeilingDb));
    }

    /// <summary>한 칸 앞을 미리 보는 피크 리미터. 출력은 어떤 설정에서도 상한을 넘지 않는다.</summary>
    void Limit(Span<float> y, double ceiling)
    {
        double peak = 0;
        foreach (var v in now) peak = Math.Max(peak, Math.Abs(v));
        double req = peak > 0 ? Math.Min(1, ceiling / peak) : 1;
        double end = Math.Min(Math.Min(heldReq, req), limit + (1 - limit) * Release), start = Math.Min(limit, heldReq);
        for (int i = 0; i < 2 * Hop; i++) y[i] = (float)Math.Clamp(held[i] * (start + (end - start) * (i / 2) / Hop), -ceiling, ceiling);
        now.CopyTo(held, 0);
        heldReq = req; limit = end;
    }
}
