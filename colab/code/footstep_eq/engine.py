"""스트리밍 처리 엔진: 128샘플(2.7 ms)을 넣으면 128샘플이 나온다."""
from dataclasses import dataclass

import numpy as np

from .dsp import BAND_MATRIX, BANDS, HOP, OLA_GAIN, SR, WIN, WINDOW, band_energy, log_energy, side_ratio

LATENCY_SAMPLES = WIN  # STFT 384 + 리미터 lookahead 128


@dataclass
class Settings:
    footstep_db: float = 12.0   # 발소리 증폭량
    loud_db: float = -24.0      # 총성·폭발음 감쇠량
    other_db: float = 0.0       # 그 외
    ceiling_db: float = -9.0    # 최종 출력 상한. 모델이 놓쳐도 이 값은 넘지 않는다.
    bypass: bool = False
    volume_db: float = 0.0      # 총성을 줄인 뒤 전체를 키우는 양. 출력 상한은 그대로 지킨다.
    own_db: float = 0.0         # 본인 발소리(구분하는 모델에서만). 0이면 원래 크기로 둔다.
    own_caution: float = 2.0    # 클수록 확실할 때만 본인으로 본다. 애매하면 남의 발소리로 키운다.
    own_memory_ms: float = 0.0  # 0보다 크면 최근 걸음들의 단서를 모아 본인 여부를 정한다. 0이면 순간마다 정한다.

    def __post_init__(self):
        limits = {"footstep_db": (0, 24), "loud_db": (-60, 0),
                  "other_db": (-24, 6), "ceiling_db": (-40, 0),
                  "volume_db": (0, 24), "own_db": (-24, 24), "own_caution": (0, 10),
                  "own_memory_ms": (0, 5000)}
        for k, (lo, hi) in limits.items():
            if not lo <= getattr(self, k) <= hi:
                raise ValueError(f"{k}는 {lo}~{hi} 범위여야 합니다.")


class Limiter:
    """1 hop lookahead 피크 리미터. 좌우 동일 게인이라 방향감이 유지된다."""

    def __init__(self, channels=2, release_ms=80):
        self.held = np.zeros((channels, HOP), np.float32)
        self.held_req = 1.0
        self.gain = 1.0
        self.rel = 1 - np.exp(-HOP / SR * 1000 / release_ms)

    def process(self, x, ceiling):
        peak = float(np.abs(x).max())
        req = min(1.0, ceiling / peak) if peak > 0 else 1.0
        end = min(self.held_req, req, self.gain + (1 - self.gain) * self.rel)
        start = min(self.gain, self.held_req)
        out = self.held * np.linspace(start, end, HOP, endpoint=False, dtype=np.float32)
        self.held, self.held_req, self.gain = x, req, end
        return np.clip(out, -ceiling, ceiling)


class Engine:
    def __init__(self, model, settings=None, channels=2):
        self.model = model
        self.settings = settings or Settings()
        self.channels = channels
        self.inbuf = np.zeros((channels, WIN), np.float32)
        self.outbuf = np.zeros((channels, WIN), np.float32)
        self.gain_db = np.zeros(BANDS, np.float32)
        self.limiter = Limiter(channels)
        self.probs = np.zeros((3, BANDS), np.float32)
        self.own_sum = self.own_weight = 0.0   # 최근 걸음에서 모은 본인 단서
        self.meter = None   # 리스트를 넣으면 hop별 에너지 수치를 기록(소리는 저장하지 않음)
        # 올라갈 때는 4 ms, 내려갈 때는 즉시. 더 느리면 짧은 발소리의 앞부분을 놓친다.
        self.up = 1 - np.exp(-HOP / SR * 1000 / 4)

    def _shares(self, bands):
        """발소리(본인 포함)·큰소리·기타 순의 판정 에너지."""
        p = self.probs @ bands
        return (p[0] + p[3], p[1], p[2]) if len(p) == 4 else p

    def process(self, x):
        """x: (channels, HOP) float32 -> 같은 모양. 지연은 LATENCY_SAMPLES."""
        if x.shape != (self.channels, HOP):
            raise ValueError(f"입력 모양은 ({self.channels}, {HOP})이어야 합니다: {x.shape}")
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        self.inbuf = np.concatenate([self.inbuf[:, HOP:], x], axis=1)
        spec = np.fft.rfft(self.inbuf * WINDOW, axis=1)
        bands = band_energy(spec)
        feats = [log_energy(bands).astype(np.float32)]
        if getattr(self.model, "has_own", False):
            feats.append(side_ratio(spec).astype(np.float32))
        s = self.settings
        self.probs = self.model.step(*feats)
        if len(self.probs) == 4:
            # 발소리인지는 합으로 정하고, 그중 본인 몫은 확실할 때만 인정한다.
            foot = self.probs[0] + self.probs[3]
            odds = np.log((self.probs[3] + 1e-9) / (self.probs[0] + 1e-9))
            if s.own_memory_ms:
                w = foot * np.sqrt(bands)
                keep = np.exp(-HOP / SR * 1000 / s.own_memory_ms)
                self.own_sum = self.own_sum * keep + float(w @ np.clip(odds, -8, 8))
                self.own_weight = self.own_weight * keep + float(w.sum())
                odds = self.own_sum / max(self.own_weight, 1e-12)
            own = foot / (1 + np.exp(np.clip(s.own_caution - odds, -50, 50)))
            self.probs = np.stack([foot - own, self.probs[1], self.probs[2], own])

        if s.bypass:
            target = np.zeros(BANDS, np.float32)
        else:
            target = (self.probs[0] * s.footstep_db + self.probs[1] * s.loud_db
                      + self.probs[2] * s.other_db)
            if len(self.probs) == 4:
                target = target + self.probs[3] * s.own_db
        rising = target > self.gain_db
        self.gain_db = np.where(rising, self.gain_db + (target - self.gain_db) * self.up, target)
        self.bin_gain = 10 ** ((BAND_MATRIX @ self.gain_db) / 20)
        if self.meter is not None:
            power = (spec.real ** 2 + spec.imag ** 2).sum(axis=0)
            self.meter.append((power.sum(), (power * self.bin_gain ** 2).sum(),
                               *self._shares(bands)))

        frame = np.fft.irfft(spec * self.bin_gain, n=WIN, axis=1) * WINDOW * OLA_GAIN
        self.outbuf += frame.astype(np.float32)
        out = self.outbuf[:, :HOP].copy()
        if not s.bypass and s.volume_db:
            out *= 10 ** (s.volume_db / 20)
        self.outbuf = np.concatenate(
            [self.outbuf[:, HOP:], np.zeros((self.channels, HOP), np.float32)], axis=1)
        return self.limiter.process(out, 1.0 if s.bypass else 10 ** (s.ceiling_db / 20))
