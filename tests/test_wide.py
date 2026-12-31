import numpy as np

from footstep_eq.dsp import HOP, SR
from footstep_eq.engine import LATENCY_SAMPLES as L, Settings
from footstep_eq.wide import WideEngine


def run(x, **k):
    e = WideEngine(Settings(volume_db=k.pop("volume", 0), ceiling_db=-3, bypass=k.pop("bypass", False)), **k)
    return np.concatenate([e.process(x[:, i:i + HOP]).copy() for i in range(0, x.shape[1], HOP)], 1)


def noise(db, n=375 * HOP):
    r = np.random.default_rng(0).normal(size=(2, n)) * 10 ** (db / 20)
    return (r * [[1.], [.5]]).astype(np.float32)


def change(x, y):
    return 10 * np.log10((y[:, SR // 2:] ** 2).mean(1) / (x[:, SR // 2:] ** 2).mean(1))


def test_quiet_passes_and_loud_is_reduced_equally_in_all_bands():
    q, l = noise(-55), noise(-18)
    assert np.abs(change(q, run(q))).max() < .3
    y = run(l)
    c = change(l, y)
    assert c.max() < -6 and abs(c[0] - c[1]) < .1   # 좌우 같은 만큼
    A, B = (np.abs(np.fft.rfft(v[0, SR // 2:])) ** 2 for v in (l, y))
    d = [10 * np.log10(s.sum() / t.sum()) for s, t in zip(np.array_split(B, 6), np.array_split(A, 6))]
    assert max(d) - min(d) < .5


def test_bypass_is_transparent():
    x = noise(-30)
    y = run(x, bypass=True, volume=12)
    assert np.abs(y[:, L:] - x[:, :-L]).max() < 1e-4
