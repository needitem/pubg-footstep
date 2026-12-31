using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace FootstepEq.App;

public sealed record Device(string Id, string Name);

/// <summary>가상 케이블에서 받아 필터를 거쳐 헤드폰으로 낸다. 게임 프로세스·파일·메모리에는 접근하지 않는다.</summary>
public sealed class AudioRunner : IDisposable
{
    const int Hop = Dsp.Hop;
    readonly CancellationTokenSource stop = new();
    readonly JitterBuffer jitter;
    readonly Recorder? recorder;
    readonly SessionLog log;
    readonly DateTime began = DateTime.Now;
    readonly Thread capture, render;
    readonly TaskCompletionSource captureReady = new(TaskCreationOptions.RunContinuationsAsynchronously), renderReady = new(TaskCreationOptions.RunContinuationsAsynchronously);
    long blocks;
    int warnings, loggedUnderruns, loggedDrops, loggedWarnings, loggedLost;
    volatile float inPeak, outPeak;
    volatile string? error;

    public FootstepFilter Filter { get; } = new();
    public string? Error => error;
    public int Underruns => jitter.Underruns;
    public int Drops => jitter.Drops;
    public int Warnings => warnings;
    /// <summary>처리한 128표본 묶음 수</summary>
    public long Blocks => Interlocked.Read(ref blocks);
    public string? RecordProblem => recorder?.Stopped;
    public bool Recording => recorder is { Stopped: null };
    public TimeSpan Elapsed => DateTime.Now - began;
    public string? LogProblem => log.Error;

    public static List<Device> Outputs()
    {
        using var all = new MMDeviceEnumerator();
        return [.. all.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active).Select(d => new Device(d.ID, d.FriendlyName))
            .Where(d => !IsCable(d.Name))];   // 가상 케이블로 되돌리면 소리가 맴돈다
    }

    public static Device? CableOutput()
    {
        using var all = new MMDeviceEnumerator();
        return all.EnumerateAudioEndPoints(DataFlow.Capture, DeviceState.Active).Select(d => new Device(d.ID, d.FriendlyName))
            .FirstOrDefault(d => d.Name.Contains("CABLE Output", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>윈도우 기본 출력. VB-CABLE을 설치하면 이것이 케이블로 바뀌는 일이 있다.</summary>
    public static Device? DefaultOutput()
    {
        using var all = new MMDeviceEnumerator();
        if (!all.HasDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia)) return null;
        using var d = all.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
        return new(d.ID, d.FriendlyName);
    }

    public static bool IsCable(string name) => name.Contains("cable", StringComparison.OrdinalIgnoreCase);

    public AudioRunner(Device cable, Device headphone, SoundSettings sound, bool bypass, int bufferHops, bool record, string dataFolder)
    {
        jitter = new JitterBuffer(bufferHops);
        Filter.Settings = sound;
        Filter.Bypass = bypass;
        var stamp = began.ToString("yyyyMMdd_HHmmss");
        capture = new Thread(() => Guard(() => Capture(cable.Id), captureReady)) { IsBackground = true, Name = "소리 받기", Priority = ThreadPriority.Highest };
        render = new Thread(() => Guard(() => Render(headphone.Id), renderReady)) { IsBackground = true, Name = "소리 내기", Priority = ThreadPriority.Highest };
        log = new SessionLog(Path.Combine(dataFolder, "logs"), stamp);
        if (record) recorder = new Recorder(Path.Combine(dataFolder, "play"), stamp);
        capture.Start();
        render.Start();
        try
        {
            if (!Task.WaitAll([captureReady.Task, renderReady.Task], 8000)) throw new TimeoutException("소리 장치가 응답하지 않습니다.");
        }
        catch (Exception e)
        {
            Shutdown();
            throw new InvalidOperationException((e as AggregateException)?.InnerExceptions[0].Message ?? e.Message, e);
        }
        Log("시작", $"GUI {typeof(AudioRunner).Assembly.GetName().Version?.ToString(3)} 버퍼 {bufferHops} 고음 {sound.Treble:0} 총 {sound.Gun:0} 강조 {sound.Foot:0.#}");
    }

    void Guard(Action run, TaskCompletionSource ready)
    {
        uint index = 0;
        var task = AvSetMmThreadCharacteristicsW("Pro Audio", ref index);
        try { run(); }
        catch (Exception e)
        {
            var message = e is COMException { HResult: unchecked((int)0x88890004) } ? "소리 장치의 연결이 끊겼거나 설정이 바뀌었습니다."
                : e is COMException { HResult: unchecked((int)0x8889000A) } ? "다른 프로그램이 소리 장치를 독점하고 있습니다." : e.Message;
            if (!ready.TrySetException(new InvalidOperationException(message, e)) && !stop.IsCancellationRequested) error = message;
            stop.Cancel();
        }
        finally { if (task != 0) AvRevertMmThreadCharacteristics(task); }
    }

    static AudioClient Open(MMDevice device, EventWaitHandle signal)
    {
        var client = device.AudioClient;
        // 장치가 48 kHz가 아니어도 윈도우가 변환하게 한다
        client.Initialize(AudioClientShareMode.Shared, AudioClientStreamFlags.EventCallback | AudioClientStreamFlags.AutoConvertPcm | AudioClientStreamFlags.SrcDefaultQuality,
            0, 0, WaveFormat.CreateIeeeFloatWaveFormat(Dsp.Rate, 2), Guid.Empty);
        client.SetEventHandle(signal.SafeWaitHandle.DangerousGetHandle());
        return client;
    }

    void Capture(string id)
    {
        using var all = new MMDeviceEnumerator();
        using var device = all.GetDevice(id);
        using var signal = new AutoResetEvent(false);
        using var client = Open(device, signal);
        var source = client.AudioCaptureClient;
        float[] block = new float[2 * Hop], done = new float[2 * Hop], packet = new float[2 * Dsp.Rate];
        int filled = 0;
        bool first = true;
        Filter.Process(block, done);   // 첫 소리가 늦지 않게 미리 준비한다
        client.Start();
        captureReady.TrySetResult();
        while (!stop.IsCancellationRequested)
        {
            signal.WaitOne(100);
            while (source.GetNextPacketSize() > 0)
            {
                var data = source.GetBuffer(out int frames, out var flags);
                int n = Math.Min(2 * frames, packet.Length);
                if ((flags & AudioClientBufferFlags.Silent) != 0) Array.Clear(packet, 0, n);
                else Marshal.Copy(data, packet, 0, n);
                source.ReleaseBuffer(frames);
                if ((flags & AudioClientBufferFlags.DataDiscontinuity) != 0 && !first) warnings++;
                first = false;
                for (int i = 0; i < n;)
                {
                    int k = Math.Min(n - i, block.Length - filled);
                    Array.Copy(packet, i, block, filled, k);
                    i += k;
                    if ((filled += k) < block.Length) continue;
                    filled = 0;
                    recorder?.Push(block);
                    Filter.Process(block, done);
                    jitter.Write(done);
                    Interlocked.Increment(ref blocks);
                    inPeak = Math.Max(inPeak, Peak(block));
                    outPeak = Math.Max(outPeak, Peak(done));
                }
            }
        }
        client.Stop();
    }

    void Render(string id)
    {
        using var all = new MMDeviceEnumerator();
        using var device = all.GetDevice(id);
        using var signal = new AutoResetEvent(false);
        using var client = Open(device, signal);
        var sink = client.AudioRenderClient;
        int size = client.BufferSize;
        var block = new float[2 * size];
        sink.GetBuffer(size);
        sink.ReleaseBuffer(size, AudioClientBufferFlags.Silent);
        client.Start();
        renderReady.TrySetResult();
        while (!stop.IsCancellationRequested)
        {
            signal.WaitOne(100);
            int n = size - client.CurrentPadding;
            if (n <= 0) continue;
            jitter.Read(block.AsSpan(0, 2 * n));
            Marshal.Copy(block, 0, sink.GetBuffer(n), 2 * n);
            sink.ReleaseBuffer(n, AudioClientBufferFlags.None);
        }
        client.Stop();
    }

    static float Peak(float[] v) { float p = 0; foreach (var x in v) p = Math.Max(p, Math.Abs(x)); return p; }

    /// <summary>지난번에 부른 뒤로 가장 컸던 입력과 출력</summary>
    public (float In, float Out) TakePeaks() { var p = (inPeak, outPeak); inPeak = outPeak = 0; return p; }

    double Seconds => recorder != null ? recorder.Samples / (double)Dsp.Rate : Elapsed.TotalSeconds;

    public void Log(string what, string value = "") =>
        log.Write(Seconds, what, value, Filter.Settings.Volume, !Filter.Bypass, loggedUnderruns = jitter.Underruns, loggedDrops = jitter.Drops, loggedWarnings = warnings, loggedLost = recorder?.Lost ?? 0);

    /// <summary>1초마다 불러 끊김이 늘었으면 기록한다.</summary>
    public void LogGaps() { if (jitter.Underruns != loggedUnderruns || jitter.Drops != loggedDrops || warnings != loggedWarnings || (recorder?.Lost ?? 0) != loggedLost) Log("끊김 변화"); }

    void Shutdown()
    {
        stop.Cancel();
        capture.Join(3000);
        render.Join(3000);
        recorder?.Dispose();
    }

    public void Dispose()
    {
        Shutdown();
        Log(error == null ? "종료" : "오류 종료", error?.Replace(',', ' ') ?? "");
    }

    [DllImport("avrt.dll", CharSet = CharSet.Unicode)] static extern nint AvSetMmThreadCharacteristicsW(string task, ref uint index);
    [DllImport("avrt.dll")] static extern bool AvRevertMmThreadCharacteristics(nint handle);
}
