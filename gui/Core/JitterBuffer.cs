namespace FootstepEq;

/// <summary>입력·출력 장치의 시계 차이를 흡수한다. 밀리면 한 칸을 겹쳐 버리고, 바닥나면 다시 찰 때까지 무음을 낸다.</summary>
public sealed class JitterBuffer(int targetHops)
{
    const int Hop = Dsp.Hop;
    readonly int target = targetHops * Hop;
    readonly float[] buf = new float[2 * (2 * targetHops * Hop + 8 * Hop)];
    readonly Lock gate = new();
    int count;   // 표본 수(좌우 한 쌍이 1)
    bool primed;
    public int Underruns { get; private set; }
    public int Drops { get; private set; }

    public void Write(ReadOnlySpan<float> x)
    {
        lock (gate)
        {
            x.CopyTo(buf.AsSpan(2 * count));
            count += x.Length / 2;
            if (count <= 2 * target + 2 * Hop) return;
            while (count > target + 2 * Hop)
            {
                for (int i = 0; i < 2 * Hop; i++)
                {
                    float f = (i / 2) / (float)(Hop - 1);
                    buf[2 * Hop + i] = buf[i] * (1 - f) + buf[2 * Hop + i] * f;
                }
                Remove(Hop);
                Drops++;
            }
        }
    }

    public void Read(Span<float> y)
    {
        lock (gate)
        {
            if (!primed && count >= target) primed = true;
            y.Clear();
            if (!primed) return;
            int n = y.Length / 2, k = Math.Min(n, count);
            buf.AsSpan(0, 2 * k).CopyTo(y);
            Remove(k);
            if (k < n) { Underruns++; primed = false; }
        }
    }

    void Remove(int n)
    {
        buf.AsSpan(2 * n, 2 * (count - n)).CopyTo(buf);
        count -= n;
    }
}
