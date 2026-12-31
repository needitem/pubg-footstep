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
            var refused = new List<Exception>();
            int reached = 0, atCable = 0;
            foreach (int id in games)
            {
                // PUBG는 같은 이름으로 두 개가 뜨고, 소리를 내지 않는 쪽은 윈도우가 거절한다. 하나가 거절돼도 나머지는 계속한다
                try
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
                    if (Same(get(id))) atCable++;
                    reached++;
                }
                catch (Exception e) { refused.Add(e); }
            }
            if (released) { Routed = false; Previous = null; }
            AtCable = reached > 0 && atCable == reached;
            if (reached == 0 && refused.Count > 0) Error = refused[0].Message;   // 모두 거절됐을 때만 실패다
        }
        catch (Exception e) { Error = e.Message; }   // 다음 확인 때 다시 해 본다
    }
}
