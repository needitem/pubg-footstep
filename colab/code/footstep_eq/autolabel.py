"""플레이 녹음을 자동 분류해 학습 데이터로 만든다.

1) python -m footstep_eq.autolabel group    data/play의 소리를 비슷한 것끼리 묶는다
2) python -m footstep_eq.autolabel review   묶음마다 대표 소리를 듣고 종류를 고른다(최초 1회)
3) python -m footstep_eq.autolabel apply    확신이 높은 구간만 data/<종류>/auto_*.wav로 저장

묶음 기준은 models/groups.npz에 남으므로 다음 플레이부터는 3)만 실행하면 된다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dsp import CLASSES, HOP, SR, WIN
from .separate import _energy, analyze, floor_at, split
from .synth import DATA

PLAY = DATA / "play"
GROUPS = DATA.parent / "models" / "groups.npz"
MAX_EVENT = int(1.5 * SR)
MIN_CLIP, MAX_CLIP = SR, 6 * SR
UNKNOWN = -1


@dataclass
class Events:
    path: str
    start: np.ndarray
    end: np.ndarray
    feat: np.ndarray


def features(x):
    """이벤트 하나 -> 음색(대역 모양)·시간 변화·크기·좌우 차이."""
    e = _energy(x)
    band = np.log10(e.sum(0) + 1e-6)
    shape = band - band.mean()
    env = e.sum(1)
    c = np.cumsum(env) / (env.sum() + 1e-12)
    t10, t50, t90 = (np.searchsorted(c, q) * HOP / SR for q in (.1, .5, .9))
    ch = (x ** 2).sum(1) + 1e-9
    level = np.log10(env.max() + 1e-6)
    early = np.log10(e[:max(1, len(e) // 3)].sum(0) + 1e-6)
    late = np.log10(e[-max(1, len(e) // 3):].sum(0) + 1e-6)
    drop = (early - late).reshape(8, 4).mean(1)   # 대역별 감쇠 정도
    return np.concatenate([
        shape.reshape(16, 2).mean(1) * .6, drop * .25,
        [np.log(t50 + .005), np.log(t90 - t10 + .01), 1.2 * level,
         .3 * abs(np.log10(ch[0] / ch[1]))]]).astype(np.float32)


def extract(path):
    """파일 하나에서 이벤트들을 찾아 특징을 계산한다."""
    import soundfile as sf
    rec = analyze(path)
    x, _ = sf.read(path, dtype="float32", always_2d=True)
    x = np.repeat(x.T, 2, axis=0) if x.shape[1] == 1 else x.T[:2]
    s, e, f = [], [], []
    for i, a in enumerate(rec.onsets):
        nxt = rec.onsets[i + 1] if i + 1 < len(rec.onsets) else rec.frames
        b = int(min(nxt, a + MAX_EVENT, rec.frames))
        if b - a < 2 * WIN:
            continue
        ev, _ = split(x[:, a:b], floor_at(rec, a))
        env = (ev ** 2).sum(0)
        if env.sum() <= 0:
            continue
        tail = np.searchsorted(np.cumsum(env), .995 * env.sum()) + HOP
        b = a + int(np.clip(tail, 2 * WIN, b - a))
        s.append(a), e.append(b), f.append(features(ev[:, :b - a]))
    n = len(s)
    return Events(path, np.array(s, int), np.array(e, int),
                  np.array(f, np.float32) if n else np.zeros((0, 28), np.float32))


def extract_all(folder=None):
    folder = folder or PLAY
    files = sorted(str(p) for p in Path(folder).glob("*.wav"))
    if not files:
        raise SystemExit(f"{folder}에 플레이 녹음이 없습니다. live --collect로 먼저 모으세요.")
    with ProcessPoolExecutor(min(4, len(files))) as ex:
        return list(ex.map(extract, files))


def kmeans(x, k, seed=0, iters=60):
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for _ in range(4):
        c = [x[rng.integers(len(x))]]
        for _ in range(k - 1):
            d = np.min([((x - q) ** 2).sum(1) for q in c], axis=0)
            c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[0])
        c = np.array(c)
        for _ in range(iters):
            lab = dist2(x, c).argmin(1)
            new = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c, atol=1e-5):
                break
            c = new
        cost = dist2(x, c).min(1).sum()
        if cost < best[0]:
            best = (cost, c)
    return best[1]


def dist2(x, c):
    return np.maximum((x ** 2).sum(1)[:, None] - 2 * x @ c.T + (c ** 2).sum(1)[None], 0)


def fit(feat, k):
    mean, std = feat.mean(0), feat.std(0) + 1e-3
    z = (feat - mean) / std ** .5   # 변동이 큰 특징을 조금 더 신뢰
    c = kmeans(z, k)
    d = np.sqrt(dist2(z, c))
    lab, near = d.argmin(1), d.min(1)
    # 묶음 중심에서 먼 20%는 섞인 소리일 가능성이 커서 쓰지 않는다
    radius = np.array([np.percentile(near[lab == j], 80) if (lab == j).any() else 0
                       for j in range(k)])
    return dict(mean=mean, std=std, centers=c, radius=radius,
                labels=np.full(k, UNKNOWN), size=np.bincount(lab, minlength=k))


def assign(g, feat):
    """이벤트 -> 종류. 애매하면 UNKNOWN."""
    if not len(feat):
        return np.zeros(0, int)
    d = np.sqrt(dist2((feat - g["mean"]) / g["std"] ** .5, g["centers"]))
    j = d.argmin(1)
    out = g["labels"][j].copy()
    out[d.min(1) > g["radius"][j]] = UNKNOWN
    # 종류가 다른 묶음이 비슷한 거리에 있으면 보류
    for i in range(len(out)):
        rival = d[i][g["labels"] != g["labels"][j[i]]]
        if len(rival) and d[i, j[i]] > .8 * rival.min():
            out[i] = UNKNOWN
    return out


def clips(ev, lab, frames):
    """같은 종류만 이어지는 구간을 (종류, 시작, 끝)으로. 애매한 이벤트가 끼면 끊는다."""
    pad, out = int(.05 * SR), []
    i = 0
    while i < len(lab):
        if lab[i] == UNKNOWN:
            i += 1
            continue
        lo = ev.end[i - 1] if i else 0
        a = max(lo, ev.start[i] - pad)
        j = i
        while (j + 1 < len(lab) and lab[j + 1] == lab[i]
               and ev.end[j + 1] - a < MAX_CLIP and ev.start[j + 1] - ev.end[j] < SR):
            j += 1
        hi = ev.start[j + 1] if j + 1 < len(lab) else frames
        out.append((int(lab[i]), int(a), int(min(hi, ev.end[j] + pad))))
        i = j + 1
    return out


def load_groups():
    if not GROUPS.exists():
        raise SystemExit("묶음 정보가 없습니다. autolabel group을 먼저 실행하세요.")
    with np.load(GROUPS, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def save_groups(g):
    GROUPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GROUPS, **g)


def write_clips(events, g, out_root=None):
    """종류별로 모아 저장한다. 짧은 구간은 같은 종류끼리 이어 붙인다."""
    import soundfile as sf
    pools = {k: [] for k in range(3)}
    fade = np.linspace(0, 1, HOP, dtype=np.float32)[:, None]
    for ev in events:
        found = clips(ev, assign(g, ev.feat), analyze(ev.path).frames)
        with sf.SoundFile(ev.path) as f:
            for k, a, b in found:
                f.seek(a)
                x = f.read(b - a, dtype="float32", always_2d=True)
                x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
                if len(x) > 2 * HOP:
                    x = x.copy()
                    x[:HOP] *= fade
                    x[-HOP:] *= fade[::-1]
                    pools[k].append(x)
    seconds = {}
    for k, parts in pools.items():
        folder = Path(out_root or DATA) / CLASSES[k]
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("auto_*.wav"):   # 이 도구가 만든 파일만 교체
            old.unlink()
        total = sum(map(len, parts))
        seconds[CLASSES[k]] = total / SR
        if total < 3 * SR:
            continue
        joined = np.concatenate(parts)
        size = 60 * SR
        chunks = [joined[i:i + size] for i in range(0, total, size)]
        for i, c in enumerate(chunks):
            if len(c) >= SR:
                sf.write(folder / f"auto_{i:04d}.wav", c, SR, subtype="PCM_24")
    return seconds


def cmd_group(k):
    ev = extract_all()
    feat = np.concatenate([e.feat for e in ev])
    print(f"녹음 {len(ev)}개에서 소리 {len(feat)}개를 찾았습니다.")
    if len(feat) < 10 * k:
        raise SystemExit(f"소리가 부족합니다(최소 {10 * k}개). 더 플레이한 뒤 다시 실행하세요.")
    if GROUPS.exists():
        GROUPS.replace(GROUPS.with_suffix(".bak.npz"))
        print("이전 묶음은 groups.bak.npz로 보관했습니다.")
    save_groups(fit(feat, k))
    print(f"{k}개 묶음을 만들었습니다. 다음: autolabel review")


def representatives(d, near, j, n=5):
    """묶음 중심부터 가장자리까지 고르게 뽑아, 섞인 묶음을 알아챌 수 있게 한다."""
    idx = np.flatnonzero(near == j)
    if not len(idx):
        return idx
    idx = idx[np.argsort(d[idx, j])]
    return idx[np.linspace(0, .75 * (len(idx) - 1), n).astype(int)]


def cmd_review(output):
    import sounddevice as sd
    import soundfile as sf

    from .live import find_device
    g = load_groups()
    dev = find_device(sd, output, "output")
    ev = extract_all()
    feat = np.concatenate([e.feat for e in ev])
    where = [(e.path, a, b) for e in ev for a, b in zip(e.start, e.end)]
    d = np.sqrt(dist2((feat - g["mean"]) / g["std"] ** .5, g["centers"]))
    near = d.argmin(1)
    keys = {"1": 0, "2": 1, "3": 2, "0": UNKNOWN}
    order = np.argsort(-g["size"])
    print("묶음마다 5개를 들려줍니다. 섞여 있거나 모르겠으면 0을 누르세요.")
    for n, j in enumerate(order, 1):
        if g["labels"][j] != UNKNOWN:
            continue
        idx = representatives(d, near, j)
        while len(idx):
            for i in dict.fromkeys(idx):
                path, a, b = where[i]
                with sf.SoundFile(path) as f:
                    f.seek(max(0, int(a) - SR // 10))
                    x = f.read(int(b - a) + SR // 5, dtype="float32", always_2d=True)
                x = x * min(20, .25 / (np.abs(x).max() + 1e-9))   # 듣기 편한 크기로
                sd.play(x, SR, device=dev, blocking=True)
                sd.sleep(250)
            ans = input(f"[{n}/{len(order)}] 소리 {g['size'][j]}개 | "
                        "1=발소리 2=총성·폭발 3=기타 0=모름 r=다시 q=저장 후 종료: ").strip()
            if ans == "q":
                return
            if ans in keys:
                g["labels"][j] = keys[ans]
                save_groups(g)
                break
    print("확인을 마쳤습니다. 다음: autolabel apply")


def cmd_apply():
    g = load_groups()
    if (g["labels"] == UNKNOWN).all():
        raise SystemExit("종류가 정해진 묶음이 없습니다. autolabel review를 먼저 실행하세요.")
    ev = extract_all()
    lab = np.concatenate([assign(g, e.feat) for e in ev])
    print(f"소리 {len(lab)}개 중 {np.mean(lab != UNKNOWN):.0%}를 사용하고 나머지는 보류했습니다.")
    for name, sec in write_clips(ev, g).items():
        note = "" if sec >= 60 else "  <- 부족(60초 이상 권장)"
        print(f"  {name:9s} {sec:6.0f}초{note}")
    print("다음: python -m footstep_eq.train")


def main():
    ap = argparse.ArgumentParser(description="플레이 녹음 자동 분류")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("group")
    p.add_argument("--groups", type=int, default=24)
    p = sub.add_parser("review")
    p.add_argument("--output", required=True, help="들을 장치")
    sub.add_parser("apply")
    a = ap.parse_args()
    if a.cmd == "group":
        if not 4 <= a.groups <= 100:
            ap.error("--groups는 4~100이어야 합니다.")
        cmd_group(a.groups)
    elif a.cmd == "review":
        cmd_review(a.output)
    else:
        cmd_apply()


if __name__ == "__main__":
    main()
