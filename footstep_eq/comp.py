"""대역별 압축: 큰 대역은 누르고 작은 대역은 키운다. 모델은 발소리로 볼 때 더 키우기만 하고 줄이지 않는다."""
import numpy as np

from .dsp import BANDS, BINS, HOP, SR, WIN, WINDOW, BAND_MATRIX, OLA_GAIN, band_energy, log_energy
from .engine import Engine, Settings
from .model import load_model

_HZ = np.arange(BINS) * SR / WIN
CORE, HIGH = (_HZ >= 750) & (_HZ <= 3000), _HZ > 3000   # 발소리 중심, 따가운 고음
SLOPE = np.clip((_HZ - 3000) / 5000, 0, 1)[HIGH]        # 3 kHz에서 0, 8 kHz부터 1


def _follow(now, last, up, down):
    """직전 값에서 새 값으로 up(커질 때)·down(작아질 때) 비율만큼만 다가간다."""
    return now if last is None else last + (now - last) * np.where(now > last, up, down)


class Tune:
    """추출 모델을 켰을 때의 세기. 기본값은 이름을 가린 청취(2026-12-31)에서 고른 값."""

    def __init__(self, mix=0.15, up_ms=3.0, down_ms=50.0, blur=3, ratio=0.4, max_up=9.0, loud_ms=150.0):
        per = HOP / SR * 1000
        self.mix, self.blur, self.ratio, self.max_up = mix, blur, ratio, max_up
        self.up, self.down = 1 - np.exp(-per / up_ms), 1 - np.exp(-per / down_ms)
        self.kernel = np.hanning(2 * blur + 3)[1:-1] / np.hanning(2 * blur + 3)[1:-1].sum()
        self.loud_fall = 10 * np.log10(np.e) * per / loud_ms   # dB/hop


class CompEngine(Engine):
    """target: 이 크기(대역 에너지 dB)로 모은다. ratio: 0이면 그대로, 1이면 모두 같은 크기.
    floor: 대역별 배경 크기. 배경보다 조금 큰 소리까지는 키우지 않는다."""

    def __init__(self, model, settings=None, channels=2, target=-20.0, ratio=0.6, max_up=20.0,
                 max_down=30.0, release_ms=40.0, floor=None, assist_db=6.0):
        super().__init__(model, settings, channels)
        self.target, self.ratio, self.max_up, self.max_down = target, ratio, max_up, max_down
        self.fall = 10 * np.log10(np.e) * HOP / SR * 1000 / release_ms   # dB/hop
        self.floor = np.full(BANDS, -200.0) if floor is None else np.asarray(floor, float)
        self.assist_db = assist_db
        self.level = np.full(BANDS, -120.0)
        self.extract = None   # 추출 모델(Extractor). 압축하기 전에 발소리가 아닌 소리를 줄인다
        self.loud_db, self.loud_slope = None, 0.65   # 750 Hz~8 kHz 크기가 loud_db를 넘으면(총소리 등) 넘은 dB의 loud_slope배만큼 더 줄인다
        self.loud = -120.0
        self.tune = None   # 추출 모델을 켰을 때만 쓰는 세기(Tune). None이면 예전 방식 그대로
        self.treble_cut = None   # 숫자면 3 kHz 위를 발소리 중심(750~3000 Hz)보다 더 키우지 않고, 8 kHz까지 이만큼(dB) 더 낮춘다. 추출 모델과 함께 켜고 끈다
        self.mask_db = self.comp_db = None   # 천천히 바꾸기 위한 직전 배율(dB)

    def process(self, x):
        if x.shape != (self.channels, HOP):
            raise ValueError(f"입력 모양은 ({self.channels}, {HOP})이어야 합니다: {x.shape}")
        s = self.settings
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        self.inbuf = np.concatenate([self.inbuf[:, HOP:], x], axis=1)
        spec = np.fft.rfft(self.inbuf * WINDOW, axis=1)
        raw = spec
        tune = self.tune if self.extract is not None else None
        if self.extract is not None:   # 꺼 둔 동안에도 돌려야 다시 켤 때 바로 맞는다
            mask = self.extract.step(spec)
            if tune is not None:   # 주파수 방향으로 고르게, 원본을 조금 섞고, 배율을 천천히 바꾼다
                mask = np.convolve(np.pad(mask, tune.blur, "edge"), tune.kernel, "valid")
                self.mask_db = _follow(20 * np.log10(tune.mix + (1 - tune.mix) * mask), self.mask_db, tune.up, tune.down)
                mask = 10 ** (self.mask_db / 20)
            if self.extract.on:
                spec = spec * mask
            else:
                tune = self.comp_db = None
        bands = band_energy(spec)
        self.probs = self.model.step(log_energy(bands).astype(np.float32))
        now = 10 * np.log10(bands + 1e-12)
        self.level = np.maximum(now, self.level - self.fall)   # 커질 때는 즉시, 작아질 때는 서서히
        if s.bypass:
            self.gain_db = np.zeros(BANDS)
        else:
            ratio, max_up = (tune.ratio, tune.max_up) if tune else (self.ratio, self.max_up)
            g = np.clip((self.target - self.level) * ratio, -self.max_down, max_up)
            sure = np.clip((self.level - self.floor - 3) / 6, 0, 1)   # 배경 +3 dB부터 키우기 시작, +9 dB면 전부
            self.gain_db = np.where(g > 0, g * sure, g) + self.probs[0] * self.assist_db * sure
        gain = BAND_MATRIX @ self.gain_db
        if tune and not s.bypass:   # 커질 때만 천천히, 누를 때는 즉시
            gain = self.comp_db = _follow(gain, self.comp_db, tune.up, 1.0)
        if self.treble_cut is not None and not s.bypass and self.extract is not None and self.extract.on:
            gain = gain.copy()
            gain[HIGH] = np.minimum(gain[HIGH], gain[CORE].mean() - self.treble_cut * SLOPE)
        self.bin_gain = 10 ** (gain / 20)
        if self.loud_db is not None:   # 추출 모델과 함께 켜고 끈다
            now = 10 * np.log10((np.abs(raw[:, 8:86]) ** 2).sum() + 1e-12)
            self.loud = max(now, self.loud - (tune.loud_fall if tune else self.fall / 2))   # 즉시 누르고 약 80 ms(Tune은 150 ms)로 푼다
            if not s.bypass and (self.extract is None or self.extract.on):
                self.bin_gain = self.bin_gain * 10 ** (-max(0.0, self.loud - self.loud_db) * self.loud_slope / 20)
        frame = np.fft.irfft((raw if s.bypass else spec) * self.bin_gain, n=WIN, axis=1) * WINDOW * OLA_GAIN
        self.outbuf += frame.astype(np.float32)
        out = self.outbuf[:, :HOP].copy()
        if not s.bypass:
            out *= 10 ** (s.volume_db / 20)
        self.outbuf = np.concatenate([self.outbuf[:, HOP:], np.zeros((self.channels, HOP), np.float32)], axis=1)
        return self.limiter.process(out, 1.0 if s.bypass else 10 ** (s.ceiling_db / 20))


def load_comp(path, settings=None, assist_db=8.0):
    """모델과 배경 크기(floor)를 함께 담은 파일로 압축 엔진을 만든다. 세기는 녹음으로 고른 값."""
    with np.load(path) as z:
        if "floor" not in z.files:
            raise ValueError(f"{path}에 floor가 없습니다.")
        floor = z["floor"].astype(float)
    if floor.shape != (BANDS,) or not np.isfinite(floor).all():
        raise ValueError("floor는 대역 수만큼의 유한한 값이어야 합니다.")
    return CompEngine(load_model(path), settings or Settings(), ratio=0.7, assist_db=assist_db, floor=floor)
