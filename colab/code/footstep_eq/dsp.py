"""학습과 실시간 처리가 공유하는 STFT/밴드 정의."""
import numpy as np

SR = 48000
WIN = 512          # 10.7 ms
HOP = 128          # 2.7 ms
BINS = WIN // 2 + 1
BANDS = 32
CLASSES = ("footstep", "loud", "other")

# 분석·합성에 모두 쓰는 sqrt-Hann (75% 겹침에서 제곱합 = 2)
WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)
OLA_GAIN = 0.5


def _band_matrix():
    """(BINS, BANDS) 삼각 필터. 각 bin의 가중치 합은 1."""
    def erb(f):
        return 21.4 * np.log10(1 + 0.00437 * f)

    freqs = np.arange(BINS) * SR / WIN
    grid = np.linspace(erb(40), erb(20000), 2000)
    centers = np.interp(grid, grid, (10 ** (grid / 21.4) - 1) / 0.00437)
    # 저역에서 밴드 폭이 bin 폭(93.75 Hz)보다 좁아지지 않게 한다.
    pos = np.cumsum(np.gradient(centers) / np.maximum(np.gradient(centers) * 0 + SR / WIN,
                                                      centers * 0.17))
    pos = (pos - pos[0]) / (pos[-1] - pos[0]) * (BANDS - 1)
    band_pos = np.interp(freqs, centers, pos)
    lo = np.clip(np.floor(band_pos).astype(int), 0, BANDS - 1)
    hi = np.minimum(lo + 1, BANDS - 1)
    frac = band_pos - lo
    m = np.zeros((BINS, BANDS), np.float32)
    np.add.at(m, (np.arange(BINS), lo), 1 - frac)
    np.add.at(m, (np.arange(BINS), hi), frac)
    return m


BAND_MATRIX = _band_matrix()


def band_energy(spec):
    """spec: (..., channels, BINS) 복소수 -> 채널 합산 밴드 에너지 (..., BANDS)."""
    power = (spec.real ** 2 + spec.imag ** 2).sum(axis=-2)
    return power @ BAND_MATRIX


def log_energy(e):
    return np.log10(e + 1e-7) / 4.0


def side_ratio(spec):
    """밴드별 좌우 차이 성분의 비율(로그). 좌우가 같으면 -2 근처, 완전히 다르면 0에 가깝다.

    본인 발소리는 거의 정중앙이라 값이 매우 작다. 조용한 밴드는 차이를 알 수 없으므로 0에 가깝게 둔다.
    """
    d = spec[..., 0, :] - spec[..., 1, :]
    side = ((d.real ** 2 + d.imag ** 2) / 2) @ BAND_MATRIX
    return np.log10((side + 1e-7) / (band_energy(spec) + 2e-7)) / 3.0


def stft(x):
    """x: (channels, samples) -> (frames, channels, BINS). 오프라인 학습용."""
    n = (x.shape[1] - WIN) // HOP + 1
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(x[:, idx] * WINDOW, axis=-1).transpose(1, 0, 2).astype(np.complex64)
