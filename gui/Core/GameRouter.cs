namespace FootstepEq;

/// <summary>게임의 출력 장치를 언제 케이블로 보내고 언제 되돌릴지 정한다. 실제로 바꾸는 일은 넘겨받은 함수가 한다.</summary>
public sealed class GameRouter(Func<int[]> find, Func<int, string?> get, Action<int, string?> set)
{
    readonly HashSet<int> done = [];
    bool wasOn;

    /// <summary>우리가 케이블로 보내 두고 아직 되돌리지 않았다. 게임이 먼저 꺼지면 다음에 되돌리도록 저장해 둔다.</summary>
    public bool Routed { get; set; }
    /// <summary>바꾸기 전 출력 장치(null이면 윈도우 기본값)</summary>
    public string? Previous { get; set; }
    public bool Running { get; private set; }
    public bool AtCable { get; private set; }
    public string? Error { get; private set; }

    /// <summary>직접 케이블로 지정해 둔 것까지 다음 확인 때 되돌리게 한다.</summary>
    public void ForceRelease() { Routed = true; done.Clear(); }

    /// <param name="fallback">되돌릴 곳을 모를 때 쓸 장치. 윈도우 기본 출력이 케이블이면 헤드폰, 아니면 null</param>
    public void Update(bool on, string? cable, string? fallback)
    {
        if (on != wasOn) { done.Clear(); wasOn = on; }
        Error = null; AtCable = false;
        try
        {
            var games = find();
            Running = games.Length > 0;
            done.IntersectWith(games);
            if (cable == null) return;
            bool Same(string? id) => string.Equals(id, cable, StringComparison.OrdinalIgnoreCase);
            bool released = false;
            foreach (int id in games)
            {
                if (!done.Contains(id) && (on || Routed))
                {
                    var now = get(id);
                    if (on)
                    {
                        if (!Routed) Previous = Same(now) ? null : now;
                        if (!Same(now)) set(id, cable);
                        Routed = true;
                    }
                    else
                    {
                        if (Same(now)) set(id, Previous ?? fallback);   // 사용자가 그사이 직접 바꿨으면 그대로 둔다
                        released = true;
                    }
                    done.Add(id);   // 켜져 있는 동안 사용자가 믹서에서 바꾸면 다시 빼앗지 않는다
                }
            }
            if (released) { Routed = false; Previous = null; }
            AtCable = Running && games.All(id => Same(get(id)));
        }
        catch (Exception e) { Error = e.Message; }   // 다음 확인 때 다시 해 본다
    }
}
