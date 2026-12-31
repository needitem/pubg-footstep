"""큰 소리만 누른다. 모든 대역에 같은 배율을 곱하므로 저음과 고음의 균형(음색)과 좌우 방향이 그대로 남는다."""
import numpy as np

from .dsp import BANDS, HOP, SR, WIN
from .engine import Engine, Settings

WEIGHT = np.r_[np.zeros(1), np.ones(BANDS - 1)]   # 맨 아래 대역(수십 Hz 울림)은 크기 판단에서 뺀다


class _NoModel:
    has_own = False

    def step(self, _e, _side=None):
        p = np.zeros((3, BANDS), np.float32)
        p[2] = 1
        return p

    def reset(self):
        pass


class WideEngine(Engine):
    """threshold(dB, 창 평균 크기)를 넘는 만큼 ratio로 줄인다. knee: 문턱 주변을 완만하게 하는 폭."""

    def __init__(self, settings=None, channels=2, threshold=-36.0, ratio=3.0, knee=8.0, max_down=18.0, release_ms=180.0):
        super().__init__(_NoModel(), settings or Settings(), channels)
        self.threshold, self.slope, self.knee, self.max_down = threshold, 1 - 1 / ratio, knee, max_down
        self.keep = float(np.exp(-HOP / SR * 1000 / release_ms))
        self.down = 0.0   # 지금 줄이는 양(dB, 0 이상)

    def process(self, x):
        if x.shape != (self.channels, HOP):
            raise ValueError(f"입력 모양은 ({self.channels}, {HOP})이어야 합니다: {x.shape}")
        from .dsp import OLA_GAIN, WINDOW, band_energy
        s = self.settings
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        self.inbuf = np.concatenate([self.inbuf[:, HOP:], x], axis=1)
        spec = np.fft.rfft(self.inbuf * WINDOW, axis=1)
        bands = band_energy(spec)
        self.probs = self.model.step(None)
        # 한 채널 RMS(dBFS)에 가깝게 환산: 창 제곱합 WIN/2, 한쪽 스펙트럼 2배, 채널 2개
        level = 10 * np.log10((bands * WEIGHT).sum() * 2 / (WIN * WIN / 2) / self.channels + 1e-12)
        over, k = level - self.threshold, self.knee
        over = 0.0 if over <= -k / 2 else over if over >= k / 2 else (over + k / 2) ** 2 / (2 * k)
        want = min(over * self.slope, self.max_down)
        self.down = max(want, self.down * self.keep)   # 커질 때는 즉시, 풀릴 때는 천천히
        gain = 1.0 if s.bypass else 10 ** (-self.down / 20)
        self.gain_db = np.full(BANDS, 0.0 if s.bypass else -self.down)
        frame = np.fft.irfft(spec * gain, n=WIN, axis=1) * WINDOW * OLA_GAIN
        self.outbuf += frame.astype(np.float32)
        out = self.outbuf[:, :HOP].copy()
        if not s.bypass:
            out *= 10 ** (s.volume_db / 20)
        self.outbuf = np.concatenate([self.outbuf[:, HOP:], np.zeros((self.channels, HOP), np.float32)], axis=1)
        return self.limiter.process(out, 1.0 if s.bypass else 10 ** (s.ceiling_db / 20))
