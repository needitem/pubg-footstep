namespace FootstepEq;

/// <summary>대역마다 발소리 비율을 내는 작은 신경망(model.py의 GateModel).</summary>
public sealed class GateModel
{
    static readonly int[] Lags = [0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 80, 110];
    const int Depth = 111;
    readonly float[] w0, b0, w1, b1, w2, b2;
    readonly float[] ring = new float[Depth * Dsp.Bands], x = new float[Lags.Length * Dsp.Bands], h0 = new float[160], h1 = new float[96];
    int index;
    bool filled;
    public float[] Floor { get; }
    public float[] Foot { get; } = new float[Dsp.Bands];

    public GateModel()
    {
        var z = Npz.LoadEmbedded("comp.npz");
        w0 = z.Get("gate_w0", 160, x.Length); b0 = z.Get("gate_b0", 160);
        w1 = z.Get("gate_w1", 96, 160); b1 = z.Get("gate_b1", 96);
        w2 = z.Get("gate_w2", Dsp.Bands, 96); b2 = z.Get("gate_b2", Dsp.Bands);
        Floor = z.Get("floor", Dsp.Bands);
    }

    public void Step(ReadOnlySpan<float> logEnergy)
    {
        if (!filled) { for (int i = 0; i < Depth; i++) logEnergy.CopyTo(ring.AsSpan(i * Dsp.Bands)); filled = true; }
        index = (index + 1) % Depth;
        logEnergy.CopyTo(ring.AsSpan(index * Dsp.Bands));
        for (int l = 0; l < Lags.Length; l++)
        {
            int at = (index - Lags[l] + Depth) % Depth * Dsp.Bands;
            for (int b = 0; b < Dsp.Bands; b++) x[l * Dsp.Bands + b] = 4 * ring[at + b] + 4;
        }
        Dsp.MatVec(w0, x, b0, h0); Relu(h0);
        Dsp.MatVec(w1, h0, b1, h1); Relu(h1);
        Dsp.MatVec(w2, h1, b2, Foot);
        for (int b = 0; b < Dsp.Bands; b++) Foot[b] = Dsp.Sigmoid(Foot[b]);
    }

    internal static void Relu(Span<float> v) { for (int i = 0; i < v.Length; i++) if (v[i] < 0) v[i] = 0; }
}

/// <summary>주파수마다 발소리만 남기는 배율(extract.py의 Extractor).</summary>
public sealed class Extractor
{
    const int H = 128, H2 = 256;
    const float Floor = 0.2f;
    sealed record Layer(int Dilation, float[] A, float[] Ab, float[] B, float[] Bb, float[] C, float[] Cb, float[] Past);
    readonly float[] iw, ib, ow, ob, h = new float[H], v = new float[H], u = new float[H2], d = new float[H];
    readonly Layer[] layers;
    long step;
    public float[] Mask { get; } = new float[Dsp.Bins];

    public Extractor()
    {
        var z = Npz.LoadEmbedded("extract.npz");
        iw = z.Get("i.weight", H, 2 * Dsp.Bins, 1); ib = z.Get("i.bias", H);
        ow = z.Get("o.weight", Dsp.Bins, H, 1); ob = z.Get("o.bias", Dsp.Bins);
        layers = [.. Enumerable.Range(0, 12).Select(i =>
        {
            int q = 1 << (i % 6);
            return new Layer(q, z.Get($"t.{i}.a.weight", H, 1, 3), z.Get($"t.{i}.a.bias", H), z.Get($"t.{i}.b.weight", H2, H, 1), z.Get($"t.{i}.b.bias", H2),
                z.Get($"t.{i}.c.weight", H, H2, 1), z.Get($"t.{i}.c.bias", H), new float[(2 * q + 1) * H]);
        })];
    }

    /// <summary>features: 왼쪽 257개 + 오른쪽 257개의 log10(크기²+1e-7)/4+1</summary>
    public void Step(ReadOnlySpan<float> features)
    {
        Dsp.MatVec(iw, features, ib, h);
        GateModel.Relu(h);
        foreach (var l in layers)
        {
            int n = 2 * l.Dilation + 1, i = (int)(step % n);
            h.CopyTo(l.Past, i * H);
            int old = (i + 1) % n * H, mid = (i - l.Dilation + n) % n * H;   // 2d칸 전, d칸 전
            for (int k = 0; k < H; k++) v[k] = l.Past[old + k] * l.A[3 * k] + l.Past[mid + k] * l.A[3 * k + 1] + h[k] * l.A[3 * k + 2] + l.Ab[k];
            Dsp.MatVec(l.B, v, l.Bb, u);
            GateModel.Relu(u);
            Dsp.MatVec(l.C, u, l.Cb, d);
            for (int k = 0; k < H; k++) h[k] += d[k];
        }
        step++;
        Dsp.MatVec(ow, h, ob, Mask);
        for (int k = 0; k < Mask.Length; k++) Mask[k] = Math.Max(Dsp.Sigmoid(Mask[k]), Floor);
    }
}
