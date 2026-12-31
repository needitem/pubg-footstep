import numpy as np
import pytest

from footstep_eq import start
from footstep_eq.comp import CompEngine, load_comp
from footstep_eq.dsp import BANDS, HOP, SR
from footstep_eq.engine import LATENCY_SAMPLES, Settings


class Fixed:
    def __init__(self, p): self.p = p
    def step(self, f): return np.stack([np.full(BANDS, self.p), np.full(BANDS, 1 - self.p), np.zeros(BANDS)]).astype(np.float32)


def run(e, x):
    return np.concatenate([e.process(x[:, i:i + HOP]) for i in range(0, x.shape[1] // HOP * HOP, HOP)], 1)


def noise(db, sec=1.0, seed=0):
    return (np.random.default_rng(seed).normal(0, 10 ** (db / 20), (2, int(sec * SR)))).astype(np.float32)


rms = lambda x: 20 * np.log10(np.sqrt((x[:, SR // 2:] ** 2).mean()) + 1e-12)


def test_loud_and_quiet_get_closer_but_keep_order():
    a, b = (rms(run(CompEngine(Fixed(0.), ratio=.7), noise(d))) for d in (-20, -45))
    assert 0 < a - b < 15


def test_background_is_not_boosted():
    x = noise(-60); e = CompEngine(Fixed(1.), ratio=.7, assist_db=8, floor=np.full(BANDS, 0.)); assert abs(rms(run(e, x)) - rms(x)) < 1


def test_model_only_adds_gain():
    """모델이 발소리가 아니라고 해도 압축만 한 것보다 작아지지 않는다."""
    x = noise(-45); y = [rms(run(CompEngine(Fixed(p), ratio=.7, assist_db=8), x)) for p in (0., 1.)]; base = rms(run(CompEngine(Fixed(0.), ratio=.7, assist_db=0), x))
    assert y[0] == pytest.approx(base) and y[1] > y[0] + 5


def test_left_right_difference_is_kept():
    x = noise(-40); x[1] *= .5; y = run(CompEngine(Fixed(.5), ratio=.7), x)[:, SR // 2:]; d = 10 * np.log10((y[0] ** 2).mean() / (y[1] ** 2).mean()); assert abs(d - 6) < .5


def test_ceiling_silence_and_bad_input():
    e = CompEngine(Fixed(1.), Settings(ceiling_db=-9), ratio=.7, assist_db=8); assert np.abs(run(e, noise(0))).max() <= 10 ** (-9 / 20) + 1e-6
    x = noise(-30); x[0, 100] = np.nan; x[1, 5000] = np.inf; assert np.isfinite(run(e, x)).all()
    assert np.abs(run(CompEngine(Fixed(1.)), np.zeros((2, SR), np.float32))).max() == 0


def test_bypass_returns_the_original():
    x = noise(-30); y = run(CompEngine(Fixed(1.), Settings(bypass=True)), x); n = y.shape[1] - LATENCY_SAMPLES; assert np.allclose(y[:, LATENCY_SAMPLES + 512:], x[:, 512:n], atol=1e-3)


def test_shipped_model_loads_and_is_fast():
    e = load_comp(start.COMP); assert e.ratio == .7 and e.assist_db == 8 and np.isfinite(run(e, noise(-30))).all()
    assert start.check(dict(start.DEFAULTS), seconds=1, comp=True) < HOP / SR * 1000


def test_file_without_floor_is_rejected(tmp_path):
    np.savez(tmp_path / "x.npz", a=1)
    with pytest.raises(ValueError): load_comp(tmp_path / "x.npz")


def test_modes_are_exclusive():
    with pytest.raises(SystemExit): start.main(["--comp", "--gate"])


def test_launcher_starts_comp_mode(monkeypatch, tmp_path):
    import sys, types
    dev = [{"name": "CABLE Output", "max_input_channels": 2, "max_output_channels": 0, "hostapi": 0}, {"name": "HP", "max_input_channels": 0, "max_output_channels": 2, "hostapi": 0}]
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(query_devices=lambda: dev, query_hostapis=lambda: [{"name": "Windows WASAPI"}]))
    monkeypatch.setattr(start, "load_config", lambda: dict(start.DEFAULTS, output="HP")); got = []
    monkeypatch.setattr(start.live, "main", got.append); start.main(["--comp"])
    assert len(got) == 1 and got[0][got[0].index("--comp") + 1] == str(start.COMP) and "--collect" not in got[0] and "--owner-model" not in got[0]
