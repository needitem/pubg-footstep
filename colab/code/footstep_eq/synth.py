"""합성 학습 데이터. data/ 아래 실제 녹음(wav)이 있으면 절반을 실제 소리로 섞는다."""
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .dsp import SR
from .separate import analyze, floor_at, split

DATA = Path(__file__).resolve().parent.parent / "data"


def _filt(x, kind, freq):
    freq = np.clip(freq, 20, SR / 2 * 0.95)
    return sosfilt(butter(2, freq, kind, fs=SR, output="sos"), x)


def _norm(x):
    return x / (np.abs(x).max() + 1e-9)


def _add(buf, x, at):
    if at < len(buf):
        n = min(len(x), len(buf) - at)
        buf[at:at + n] += x[:n]


def _reverb(rng, x, t60, wet):
    n = int(SR * t60)
    ir = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    ir = _filt(ir, "lowpass", rng.uniform(1500, 7000))
    ir /= np.sqrt((ir ** 2).sum())
    return x + wet * fftconvolve(x, ir)[:len(x)]


def footsteps(rng, n):
    """뒤꿈치 저역 충격 + 바닥 재질 질감음, 걷기~달리기 박자."""
    out = np.zeros(n)
    period = 1 / rng.uniform(1.4, 3.4)
    body_f, body_tau = rng.uniform(60, 260), rng.uniform(.012, .04)
    lo = rng.uniform(250, 2000)
    hi = lo * rng.uniform(2, 7)
    tex_tau, tex_amt = rng.uniform(.012, .07), rng.uniform(.3, 1.6)
    grain = rng.uniform(0, 1)
    t_at = rng.uniform(0, period)
    while t_at < n / SR:
        m = int(SR * .25)
        t = np.arange(m) / SR
        body = np.sin(2 * np.pi * body_f * rng.uniform(.9, 1.1) * t) * np.exp(-t / body_tau)
        tex = _norm(_filt(rng.standard_normal(m), "bandpass", [lo, hi]))
        if grain > .5:  # 자갈·풀
            tex *= np.repeat(rng.random(m // 200 + 1) ** 3, 200)[:m] * 2
        attack = np.minimum(1, t / rng.uniform(.001, .008))
        step = attack * (body + tex_amt * tex * np.exp(-t / tex_tau))
        toe = int(SR * rng.uniform(.03, .09))
        step[toe:] += rng.uniform(.1, .6) * step[:-toe]
        _add(out, step * rng.uniform(.6, 1), int(t_at * SR))
        t_at += period * rng.uniform(.9, 1.1)
    if rng.random() < .5:
        out = _reverb(rng, out, rng.uniform(.1, .5), rng.uniform(.05, .4))
    return _norm(_filt(out, "lowpass", rng.uniform(1500, 14000)))


def gunshots(rng, n):
    m = int(SR * 1.5)
    t = np.arange(m) / SR
    crack = rng.standard_normal(m) * np.exp(-t / rng.uniform(.004, .03))
    body = _filt(rng.standard_normal(m), "lowpass", rng.uniform(200, 1200))
    body = _norm(body) * np.exp(-t / rng.uniform(.03, .15)) * rng.uniform(1, 4)
    shot = _reverb(rng, crack + body, rng.uniform(.3, 1.4), rng.uniform(.1, .8))
    shot = np.tanh(2 * _norm(_filt(shot, "lowpass", 10 ** rng.uniform(3, 4.3))))
    out = np.zeros(n)
    at = rng.uniform(0, n / SR * .7)
    for _ in range(rng.integers(1, 4)):
        gap = 60 / rng.uniform(550, 1000) if rng.random() < .6 else rng.uniform(.3, 1.2)
        for _ in range(rng.integers(1, 12)):
            _add(out, shot * rng.uniform(.8, 1), int(at * SR))
            at += gap
        at += rng.uniform(.3, 1.5)
    return _norm(out)


def explosion(rng, n):
    m = int(SR * 3)
    t = np.arange(m) / SR
    x = _filt(rng.standard_normal(m), "lowpass", rng.uniform(80, 700))
    x = _norm(x) * np.exp(-t / rng.uniform(.2, .8))
    x += rng.uniform(.1, .6) * rng.standard_normal(m) * np.exp(-t / rng.uniform(.02, .15))
    out = np.zeros(n)
    _add(out, np.tanh(3 * _norm(x)), int(rng.uniform(0, n * .7)))
    return _norm(out)


def ambience(rng, n):
    """바람·비·엔진·톤·잡동작음. 발소리로 오인하기 쉬운 소리를 포함한다."""
    t = np.arange(n) / SR
    out = np.zeros(n)
    noise = rng.standard_normal(n)
    out += rng.uniform(.1, 1) * _norm(_filt(noise, "lowpass", 10 ** rng.uniform(2, 3.7))) * (
        1 + rng.uniform(0, .9) * np.sin(2 * np.pi * rng.uniform(.1, .8) * t + rng.uniform(0, 6)))
    if rng.random() < .3:
        out += rng.uniform(.05, .4) * _norm(_filt(noise, "highpass", rng.uniform(1500, 6000)))
    if rng.random() < .35:  # 차량
        f = rng.uniform(35, 120) * (1 + .2 * np.sin(2 * np.pi * rng.uniform(.05, .4) * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        out += rng.uniform(.2, 1) * _norm(sum(np.sin(k * ph) / k ** .8 for k in range(1, 14)))
    if rng.random() < .35:  # 음성·UI 비슷한 화음
        f = rng.uniform(100, 900)
        env = np.maximum(0, np.sin(2 * np.pi * rng.uniform(.5, 4) * t + rng.uniform(0, 6)))
        out += rng.uniform(.1, .7) * env * _norm(
            sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8)))
    if rng.random() < .5:  # 재장전·문 등 불규칙한 클릭
        for _ in range(rng.integers(1, 6)):
            m = int(SR * .08)
            tt = np.arange(m) / SR
            c = rng.standard_normal(m) * .3 + np.sin(2 * np.pi * rng.uniform(1500, 6000) * tt)
            _add(out, rng.uniform(.2, 1) * c * np.exp(-tt / rng.uniform(.003, .02)),
                 int(rng.integers(0, n)))
    return _norm(out)


def pan(rng, x):
    """좌우 시간차·음량차. (2, n)"""
    p = rng.uniform(-1, 1)
    d = int(abs(p) * .0007 * SR)
    far = np.concatenate([np.zeros(d), x[:len(x) - d]]) * 10 ** (-abs(p) * rng.uniform(3, 14) / 20)
    return np.stack([x, far] if p < 0 else [far, x])


def real_clip(rng, kind, n):
    """data/<kind>/*.wav에서 임의 구간 -> (해당 소리, 배경). 파일이 없으면 None.

    footstep·loud 녹음은 이벤트 부분만 해당 종류로 쓰고, 깔린 배경음은 other로 돌린다.
    """
    files = sorted((DATA / kind).glob("*.wav"))
    if not files:
        return None
    import soundfile as sf
    path = str(files[rng.integers(len(files))])
    rec = analyze(path)
    if kind == "other":
        at = int(rng.integers(0, max(1, rec.frames - n)))
    else:
        if not len(rec.onsets):
            raise ValueError(f"{path}: 배경과 구분되는 소리가 없습니다. 다시 녹음하세요.")
        at = int(rec.onsets[rng.integers(len(rec.onsets))]) - int(rng.integers(0, n * 3 // 4))
        at = max(0, min(at, rec.frames - n))
    with sf.SoundFile(path) as f:
        f.seek(at)
        x = f.read(n, dtype="float32", always_2d=True).T
    x = np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2]
    rest = np.zeros((2, n))
    if kind != "other":
        x, bg = split(x, floor_at(rec, at + n // 2))
        rest[:, :bg.shape[1]] = bg
    x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    peak = np.abs(x).max() + 1e-9
    return x / peak, rest / peak


def _source(rng, kind, n, make, use_real):
    r = real_clip(rng, kind, n) if use_real and rng.random() < .5 else None
    return (pan(rng, make(rng, n)), 0.0) if r is None else r


def relocate(rng, x):
    """본인 발소리를 다른 위치의 발소리처럼 바꾼다: 거리·벽, 잔향, 좌우 위치."""
    m = x.mean(0)
    if rng.random() < .7:   # 멀거나 벽 너머면 높은 소리가 먼저 사라진다
        f = np.fft.rfftfreq(len(m), 1 / SR)
        cut = 10 ** rng.uniform(2.6, 4.1)
        m = np.fft.irfft(np.fft.rfft(m) / np.sqrt(1 + (f / cut) ** 2), len(m))
    out = pan(rng, m)
    if rng.random() < .5:   # 짧은 실내 잔향
        k = int(SR * rng.uniform(.08, .45))
        ir = rng.standard_normal((2, k)) * 10 ** (-3 * np.arange(k) / k)
        ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
        out += rng.uniform(.1, .7) * np.stack([fftconvolve(m, i)[:len(m)] for i in ir])
    return out / (np.abs(out).max() + 1e-9)


def _db(rng, lo, hi):
    return 10 ** (rng.uniform(lo, hi) / 20)


def add_room_noise(rng, s, n):
    """녹음마다 다른 웅웅거림·잡음(기타)과 총성 뒤의 긴 잔향(큰소리)을 더한다.

    이것이 없으면 학습한 환경에서만 발소리를 잘 찾는다.
    """
    q, t = rng.standard_normal(n), np.arange(n) / SR
    if rng.random() < .45:
        hum = _norm(_filt(q, "lowpass", 10 ** rng.uniform(1.6, 2.5)))
        swell = 1 + rng.uniform(0, .8) * np.sin(2 * np.pi * rng.uniform(.1, 1.5) * t)
        s[2] += hum * swell * _db(rng, -45, -18)
    if rng.random() < .5:
        s[2] += pan(rng, _norm(q)) * _db(rng, -62, -32)
    if rng.random() < .35:
        a = int(rng.integers(0, n * 2 // 3))
        tail = np.zeros(n)
        tail[a:] = q[a:] * np.exp(-t[:n - a] / rng.uniform(.15, .8))
        tail = _norm(_filt(tail, "lowpass", 10 ** rng.uniform(2.6, 3.9)))
        s[1] += pan(rng, tail) * _db(rng, -38, -12)


def colour(rng, s, n):
    """녹음 경로의 음색 차이와 고역 잘림. 세 소리에 똑같이 적용한다."""
    f = np.fft.rfftfreq(n, 1 / SR)
    bend = np.interp(np.log2(f + 30), np.log2([60, 250, 1000, 4000, 16000]), rng.uniform(-7, 7, 5))
    g = 10 ** (bend / 20)
    if rng.random() < .5:
        g = g * (f < rng.uniform(12000, 20000))
    return np.fft.irfft(np.fft.rfft(s) * g, n)


def scene(rng, seconds=3.0, use_real=True):
    """발소리/큰소리/기타 stem 3개를 (3, 2, n)으로 반환. 합치면 게임 소리."""
    n = int(SR * seconds)
    s = np.zeros((3, 2, n))
    if rng.random() < .7:
        for _ in range(rng.integers(1, 3)):
            x, bg = _source(rng, "footstep", n, footsteps, use_real)
            if rng.random() < .7:
                x = relocate(rng, x)
            # 이보다 크게 넣으면 총성을 발소리로 착각하는 일이 늘었다
            g = _db(rng, -48, -18)
            s[0] += x * g
            s[2] += bg * g
    if rng.random() < .65:
        make = explosion if rng.random() < .25 else gunshots
        x, bg = _source(rng, "loud", n, make, use_real)
        g = _db(rng, -24, 0)
        s[1] += x * g
        s[2] += bg * g
    s[2] += _source(rng, "other", n, ambience, use_real)[0] * _db(rng, -56, -20)
    add_room_noise(rng, s, n)
    if rng.random() < .6:
        s = colour(rng, s, n)
    s *= _db(rng, -14, 8)  # 게임 볼륨 차이
    return (s / max(1.0, np.abs(s.sum(0)).max())).astype(np.float32)
