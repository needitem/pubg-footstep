using System.Collections.Concurrent;
using System.Globalization;
using System.Text;

namespace FootstepEq;

/// <summary>필터를 거치기 전 원래 소리를 10분 단위 24비트 WAV로 남긴다. 디스크 쓰기는 별도 스레드에서 한다.</summary>
public sealed class Recorder : IDisposable
{
    readonly string folder, stamp;
    readonly long maxBytes, minFree;
    readonly int partSamples;
    readonly BlockingCollection<float[]> queue = new(2000);   // 약 5초
    readonly Thread thread;
    long samples;
    int lost;
    volatile string? stopped;
    public long Samples => Interlocked.Read(ref samples);
    public int Lost => lost;
    /// <summary>녹음이 스스로 멈춘 이유. null이면 진행 중.</summary>
    public string? Stopped => stopped;

    public Recorder(string folder, string stamp, double maxGb = 50, double minFreeGb = 5, double partMinutes = 10)
    {
        (this.folder, this.stamp, maxBytes, minFree, partSamples) = (folder, stamp, (long)(maxGb * 1e9), (long)(minFreeGb * 1e9), (int)(partMinutes * 60 * Dsp.Rate));
        Directory.CreateDirectory(folder);
        thread = new Thread(Run) { IsBackground = true, Name = "녹음" };
        thread.Start();
    }

    /// <summary>소리 스레드에서 부른다. 절대 기다리지 않는다.</summary>
    public void Push(ReadOnlySpan<float> x)
    {
        if (stopped != null || queue.IsAddingCompleted) return;
        if (queue.TryAdd(x.ToArray())) Interlocked.Add(ref samples, x.Length / 2);
        else lost++;
    }

    string? Room()
    {
        if (new DirectoryInfo(folder).EnumerateFiles("*.wav").Sum(f => f.Length) >= maxBytes) return $"녹음 용량 한도({maxBytes / 1e9:0} GB)에 도달";
        return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(folder))!).AvailableFreeSpace < minFree ? "디스크 여유 공간 부족" : null;
    }

    void Run()
    {
        FileStream? f = null;
        int count = 0, part = 0, sinceHeader = 0;
        try
        {
            foreach (var x in queue.GetConsumingEnumerable())
            {
                if (f == null || count >= partSamples)
                {
                    if (f != null) { Header(f); f.Dispose(); f = null; }
                    if (Room() is { } why) { stopped = why; return; }
                    f = new FileStream(Path.Combine(folder, $"{stamp}_{part++:000}.wav"), FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1 << 16);
                    Header(f);
                    count = 0;
                }
                var b = new byte[x.Length * 3];
                for (int i = 0; i < x.Length; i++)
                {
                    int v = (int)Math.Clamp(Math.Round((float.IsFinite(x[i]) ? x[i] : 0) * 8388608.0), -8388608, 8388607);
                    b[3 * i] = (byte)v; b[3 * i + 1] = (byte)(v >> 8); b[3 * i + 2] = (byte)(v >> 16);
                }
                f.Write(b);
                count += x.Length / 2;
                if ((sinceHeader += x.Length / 2) >= Dsp.Rate) { Header(f); sinceHeader = 0; }   // 갑자기 꺼져도 1초 전까지 열린다
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { stopped = "녹음 오류: " + e.Message; }   // 녹음이 실패해도 소리는 계속 나와야 한다
        finally
        {
            try { if (f != null) Header(f); } catch (IOException) { }
            f?.Dispose();
        }
    }

    static void Header(FileStream f)
    {
        long end = Math.Max(f.Length, 44);
        f.Position = 0;
        using (var w = new BinaryWriter(f, Encoding.ASCII, true))
        {
            w.Write("RIFF"u8); w.Write((uint)(end - 8)); w.Write("WAVEfmt "u8); w.Write(16); w.Write((short)1); w.Write((short)2);
            w.Write(Dsp.Rate); w.Write(Dsp.Rate * 6); w.Write((short)6); w.Write((short)24); w.Write("data"u8); w.Write((uint)(end - 44));
        }
        f.Position = end;
        f.Flush();
    }

    public void Dispose()
    {
        queue.CompleteAdding();
        thread.Join(10000);
    }
}

/// <summary>설정을 바꾼 시각·값과 끊김 횟수를 남긴다. 파이썬판(data/logs)과 같은 형식이다.</summary>
public sealed class SessionLog(string folder, string stamp)
{
    readonly string path = Path.Combine(folder, stamp + ".csv");
    readonly Lock gate = new();
    public string? Error { get; private set; }

    public void Write(double seconds, string what, string value, double volume, bool on, int underruns, int drops, int warnings, int lost)
    {
        lock (gate)
        {
            if (Error != null) return;
            try
            {
                Directory.CreateDirectory(folder);
                if (!File.Exists(path)) File.WriteAllText(path, "시각,녹음 초,일,값,전체 음량 dB,필터,끊김,보정,장치경고,녹음 누락\r\n", new UTF8Encoding(true));
                File.AppendAllText(path, string.Create(CultureInfo.InvariantCulture,
                    $"{DateTime.Now:yyyy-MM-dd HH:mm:ss},{seconds:0.0},{what},{value},{volume:0.#},{(on ? "켜짐" : "꺼짐")},{underruns},{drops},{warnings},{lost}\r\n"));
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { Error = e.Message; }
        }
    }
}
