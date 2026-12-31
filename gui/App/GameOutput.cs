using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;

namespace FootstepEq.App;

/// <summary>
/// 윈도우 볼륨 믹서의 "앱별 출력 장치"를 읽고 바꾼다. 게임 프로세스는 열지 않고 번호만 윈도우 소리 서비스에 넘긴다.
/// 마이크로소프트가 공개 문서로 약속한 기능이 아니라 윈도우 업데이트로 안 될 수 있다. 그때는 볼륨 믹서에서 직접 바꾼다.
/// </summary>
static unsafe class GameOutput
{
    const string Game = "TslGame";   // PUBG만 대상으로 한다
    const string Head = @"\\?\SWD#MMDEVAPI#", Tail = "#{e6327cad-dcec-4949-ae8a-991e976a79d2}";
    const int SetSlot = 25, GetSlot = 26;   // IInspectable 6개 + 쓰지 않는 함수 19개 다음
    static readonly Guid[] Versions = [new("ab3d4648-e242-459f-b02f-541c70306324"), new("2a59116d-6c4f-45e0-a74f-707e3fef9258")];   // 윈도우 11, 10

    public static int[] Find()
    {
        var all = Process.GetProcessesByName(Game);
        try { return [.. all.Select(p => p.Id)]; } finally { foreach (var p in all) p.Dispose(); }
    }

    public static string? CableInput()
    {
        using var all = new MMDeviceEnumerator();
        return all.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active).FirstOrDefault(d => d.FriendlyName.Contains("CABLE Input", StringComparison.OrdinalIgnoreCase))?.ID;
    }

    public static string? Get(int process) => Use((self, table) =>
    {
        nint text = 0;
        int hr = ((delegate* unmanaged[Stdcall]<nint, uint, int, int, nint*, int>)table[GetSlot])(self, (uint)process, 0, 1, &text);
        try
        {
            Check(hr);
            if (text == 0) return null;
            var full = Marshal.PtrToStringUni(WindowsGetStringRawBuffer(text, out uint n), (int)n);
            if (full.StartsWith(Head, StringComparison.OrdinalIgnoreCase)) full = full[Head.Length..];
            if (full.EndsWith(Tail, StringComparison.OrdinalIgnoreCase)) full = full[..^Tail.Length];
            return full.Length == 0 ? null : full;
        }
        finally { WindowsDeleteString(text); }
    });

    /// <param name="device">null이면 윈도우 기본값</param>
    public static void Set(int process, string? device) => Use<object?>((self, table) =>
    {
        nint text = device == null ? 0 : Text(Head + device + Tail);
        try
        {
            for (int role = 0; role < 2; role++)   // 일반, 멀티미디어
                Check(((delegate* unmanaged[Stdcall]<nint, uint, int, int, nint, int>)table[SetSlot])(self, (uint)process, 0, role, text));
            return null;
        }
        finally { WindowsDeleteString(text); }
    });

    delegate T Work<T>(nint self, nint* table);

    static T Use<T>(Work<T> work)
    {
        nint name = Text("Windows.Media.Internal.AudioPolicyConfig"), self = 0;
        try
        {
            int hr = 0;
            foreach (var v in Versions) if ((hr = RoGetActivationFactory(name, v, out self)) >= 0) break;
            Check(hr);
            return work(self, *(nint**)self);
        }
        finally { if (self != 0) Marshal.Release(self); WindowsDeleteString(name); }
    }

    static nint Text(string s) { Check(WindowsCreateString(s, s.Length, out nint h)); return h; }
    static void Check(int hr) { if (hr < 0) throw new Win32Exception(hr, $"윈도우가 출력 전환을 거절했습니다(0x{hr:X8})."); }

    [DllImport("combase.dll", CharSet = CharSet.Unicode)] static extern int WindowsCreateString(string s, int length, out nint h);
    [DllImport("combase.dll")] static extern int WindowsDeleteString(nint h);
    [DllImport("combase.dll")] static extern nint WindowsGetStringRawBuffer(nint h, out uint length);
    [DllImport("combase.dll")] static extern int RoGetActivationFactory(nint name, in Guid iid, out nint factory);
}
