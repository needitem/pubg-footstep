using System.Numerics;
using System.Runtime.InteropServices;

namespace FootstepEq;

/// <summary>footstep_eq/dsp.py와 같은 STFT·대역 정의.</summary>
public static class Dsp
{
    public const int Rate = 48000, Win = 512, Hop = 128, Bins = Win / 2 + 1, Bands = 32;
    public const float HopMs = Hop * 1000f / Rate;
    public static readonly double[] Window = [.. Enumerable.Range(0, Win).Select(i => Math.Sqrt(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / Win)))];
    public static readonly float[] BandMatrix = MakeBands();   // [bin * Bands + band]
    static readonly double[] Cos = [.. Enumerable.Range(0, Win / 2).Select(i => Math.Cos(2 * Math.PI * i / Win))];
    static readonly double[] Sin = [.. Enumerable.Range(0, Win / 2).Select(i => Math.Sin(2 * Math.PI * i / Win))];

    static float[] MakeBands()
    {
        static double Erb(double f) => 21.4 * Math.Log10(1 + 0.00437 * f);
        const int n = 2000;
        double lo = Erb(40), hi = Erb(20000);
        var c = new double[n];
        for (int i = 0; i < n; i++) c[i] = (Math.Pow(10, (lo + (hi - lo) * i / (n - 1)) / 21.4) - 1) / 0.00437;
        var pos = new double[n];
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            double g = i == 0 ? c[1] - c[0] : i == n - 1 ? c[n - 1] - c[n - 2] : (c[i + 1] - c[i - 1]) / 2;
            pos[i] = sum += g / Math.Max((double)Rate / Win, c[i] * 0.17);
        }
        double first = pos[0], last = pos[n - 1];
        for (int i = 0; i < n; i++) pos[i] = (pos[i] - first) / (last - first) * (Bands - 1);
        var m = new float[Bins * Bands];
        for (int k = 0, j = 0; k < Bins; k++)
        {
            double f = k * (double)Rate / Win, p;
            if (f <= c[0]) p = pos[0];
            else if (f >= c[n - 1]) p = pos[n - 1];
            else { while (c[j + 1] < f) j++; p = pos[j] + (pos[j + 1] - pos[j]) * (f - c[j]) / (c[j + 1] - c[j]); }
            int a = Math.Clamp((int)Math.Floor(p), 0, Bands - 1), b = Math.Min(a + 1, Bands - 1);
            m[k * Bands + a] += (float)(1 - (p - a));
            m[k * Bands + b] += (float)(p - a);
        }
        return m;
    }

    /// <summary>길이 512 복소 FFT. inverse면 1/N까지 곱한다.</summary>
    public static void Fft(double[] re, double[] im, bool inverse)
    {
        for (int i = 1, j = 0; i < Win; i++)
        {
            int bit = Win >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { (re[i], re[j]) = (re[j], re[i]); (im[i], im[j]) = (im[j], im[i]); }
        }
        for (int len = 2; len <= Win; len <<= 1)
        {
            int half = len / 2, step = Win / len;
            for (int i = 0; i < Win; i += len)
                for (int k = 0; k < half; k++)
                {
                    double wr = Cos[k * step], wi = inverse ? Sin[k * step] : -Sin[k * step];
                    int a = i + k, b = a + half;
                    double xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr; im[b] = im[a] - xi;
                    re[a] += xr; im[a] += xi;
                }
        }
        if (inverse) for (int i = 0; i < Win; i++) { re[i] /= Win; im[i] /= Win; }
    }

    /// <summary>y = W x + b. W는 행 우선.</summary>
    public static void MatVec(float[] w, ReadOnlySpan<float> x, float[] b, Span<float> y)
    {
        var vx = MemoryMarshal.Cast<float, Vector<float>>(x);
        int n = x.Length, tail = vx.Length * Vector<float>.Count;
        for (int r = 0; r < y.Length; r++)
        {
            var row = w.AsSpan(r * n, n);
            var vr = MemoryMarshal.Cast<float, Vector<float>>(row);
            var acc = Vector<float>.Zero;
            for (int i = 0; i < vx.Length; i++) acc += vr[i] * vx[i];
            float s = Vector.Sum(acc);
            for (int i = tail; i < n; i++) s += row[i] * x[i];
            y[r] = s + b[r];
        }
    }

    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-Math.Clamp(x, -50f, 50f)));
    public static double Db(double ratio) => Math.Pow(10, ratio / 20);
}
