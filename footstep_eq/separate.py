"""한 종류만 녹음한 파일을 '그 소리'와 '배경'으로 나눈다.

계속 깔려 있는 소리(바람, 잡음)의 밴드별 크기를 바닥값으로 잡고, 그보다 뚜렷하게
커지는 순간만 이벤트로 본다. 이벤트 + 배경 = 원본이므로 버려지는 소리는 없다.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .dsp import BAND_MATRIX, HOP, OLA_GAIN, SR, WIN, WINDOW, band_energy, stft

BLOCK = 10 * SR        # 배경 크기는 10초 단위로 갱신
FLOOR_PCT = 15         # 이벤트 사이 조용한 구간을 대표하는 백분위
RISE_DB = 12           # 바닥값보다 이만큼 커진 밴드가
MIN_BANDS = 4          # 이 개수 이상이면 이벤트
OVERSUB = 4.0          # 배경의 순간 변동까지 빼기 위한 여유
PRE, POST = 3, 24      # 이벤트 앞 8 ms, 뒤 64 ms까지 포함


def _energy(x):
    e = band_energy(stft(x))
    pad = np.pad(e, ((1, 1), (0, 0)), mode="edge")
    return (pad[:-2] + pad[1:-1] + pad[2:]) / 3


def noise_floor(x):
    return np.maximum(np.percentile(_energy(x), FLOOR_PCT, axis=0), 1e-7)


def _gate(e, floor):
    hot = (e > floor * 10 ** (RISE_DB / 10)).sum(1) >= MIN_BANDS
    # 한두 프레임짜리 우연한 튐은 제외
    hot &= np.convolve(hot, np.ones(5), "same") >= 3
    return np.convolve(hot, np.ones(PRE + POST + 1))[PRE:PRE + len(hot)] > 0, hot


def split(x, floor):
    """x: (2, n) -> (이벤트, 배경). 둘을 더하면 x."""
    n = x.shape[1]
    p = np.pad(x, ((0, 0), (WIN, WIN + -n % HOP)))
    e = _energy(p)
    gate, _ = _gate(e, floor)
    g = np.clip(1 - OVERSUB * floor / np.maximum(e, 1e-12), 0, 1) * gate[:, None]
    spec = stft(p) * (g @ BAND_MATRIX.T)[:, None, :]
    frames = np.fft.irfft(spec, n=WIN, axis=-1) * WINDOW * OLA_GAIN
    out = np.zeros_like(p, dtype=np.float64)
    for k in range(4):  # 75% 겹침: 4개씩 건너뛰면 서로 겹치지 않는다
        part = frames[k::4].transpose(1, 0, 2).reshape(2, -1)
        out[:, k * HOP:k * HOP + part.shape[1]] += part
    event = out[:, WIN:WIN + n]
    return event, x - event


@dataclass(frozen=True)
class Recording:
    frames: int
    floors: tuple        # 블록별 배경 크기
    onsets: np.ndarray   # 이벤트 시작 위치(샘플)
    active: float        # 이벤트가 차지하는 시간 비율


@lru_cache(maxsize=256)
def analyze(path):
    import soundfile as sf
    floors, onsets, active, total = [], [], 0, 0
    with sf.SoundFile(path) as f:
        if f.samplerate != SR:
            raise ValueError(f"{path}: {SR} Hz로 녹음된 파일만 지원합니다.")
        if len(f) < SR:
            raise ValueError(f"{path}: 1초보다 짧습니다.")
        n = len(f)
        blocks = max(1, round(n / BLOCK))
        edges = np.linspace(0, n, blocks + 1).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            f.seek(int(a))
            x = f.read(int(b - a), dtype="float32", always_2d=True).T[:2]
            floor = noise_floor(x)
            gate, hot = _gate(_energy(x), floor)
            starts = np.flatnonzero(np.diff(gate.astype(int), prepend=0) == 1)
            onsets.append(a + starts * HOP)
            active += gate.sum()
            total += len(gate)
            floors.append(floor)
    return Recording(n, tuple(floors), np.concatenate(onsets), active / total)


def floor_at(rec, sample):
    return rec.floors[min(len(rec.floors) - 1, sample * len(rec.floors) // rec.frames)]
