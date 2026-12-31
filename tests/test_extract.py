import sys
from pathlib import Path

import numpy as np
import pytest

from footstep_eq import start
from footstep_eq.comp import CORE, HIGH, Tune, load_comp
from footstep_eq.dsp import BINS, HOP
from footstep_eq.engine import LATENCY_SAMPLES as L, Settings
from footstep_eq.extract import Extractor, attach


def run(e, x):
    return np.concatenate([e.process(x[:, i:i + HOP]).copy() for i in range(0, x.shape[1], HOP)], 1)


def noise(db=-35, n=400):
    return (np.random.default_rng(1).normal(size=(2, n * HOP)) * 10 ** (db / 20)).astype(np.float32)


def engine(**k):
    e = load_comp(start.COMP, Settings(**k)); attach(e, start.EXTRACT); return e


def test_mask_range_and_floor():
    r = np.random.default_rng(0); m = Extractor(start.EXTRACT, floor=.1)
    for s in (0, 1e-4, 1, 1e3):
        g = m.step((r.normal(size=(2, BINS)) + 1j * r.normal(size=(2, BINS))) * s); assert g.shape == (BINS,) and np.isfinite(g).all() and g.min() >= .1 and g.max() <= 1


def test_off_is_exactly_the_old_filter():
    x = noise(); e = engine(volume_db=12); e.extract.on = False
    assert np.array_equal(run(e, x), run(load_comp(start.COMP, Settings(volume_db=12)), x))
    assert not np.array_equal(run(engine(volume_db=12), x), run(e, x))


def test_bypass_is_original_sound():
    x = noise(); y = run(engine(volume_db=12, bypass=True), x); assert np.abs(y[:, L:] - x[:, :-L]).max() < 1e-4


def test_keeps_left_right_ratio():
    x = noise(); x[1] = x[0] * .5; y = run(engine(volume_db=0), x)[:, L:]; assert np.allclose(y[1], y[0] * .5, atol=1e-5)


def test_loud_sound_is_pushed_down_and_recovers():
    x = noise(-45, 1200); x[:, 400 * HOP:440 * HOP] += noise(-8, 40); a, b = engine(volume_db=0), engine(volume_db=0); b.loud_db = None
    y, z = run(a, x), run(b, x); r = lambda v, i, j: 20 * np.log10(np.sqrt((v[:, i * HOP:j * HOP] ** 2).mean()))
    assert r(y, 408, 438) < r(z, 408, 438) - 6                      # 큰 소리는 더 줄고
    assert np.array_equal(y[:, :395 * HOP], z[:, :395 * HOP])       # 작은 소리만 있을 때는 그대로
    assert abs(r(y, 740, 780) - r(z, 740, 780)) < 1                 # 27 dB쯤 넘는 큰 소리가 그친 뒤 0.8초면 거의 돌아오고
    assert abs(r(y, 900, 1200) - r(z, 900, 1200)) < .1              # 끝까지 되돌아온다


def test_gain_moves_slower_than_before():
    x = noise(-40, 600); x[:, ::7] *= 3; r = []
    for tune in (True, False):
        e = engine(volume_db=0); e.tune = Tune() if tune else None; g = []
        for i in range(0, x.shape[1], HOP): e.process(x[:, i:i + HOP]); g.append(20 * np.log10(e.bin_gain[8:86] + 1e-9) + (e.mask_db[8:86] if tune else 0))
        r.append(np.abs(np.diff(g[50:], axis=0)).mean())
    assert r[0] < r[1]


def test_switching_off_midway_becomes_the_old_filter():
    x = noise(-30, 800); e = engine(volume_db=12); run(e, x[:, :400 * HOP]); e.extract.on = False
    y = run(e, x[:, 400 * HOP:]); z = run(load_comp(start.COMP, Settings(volume_db=12)), x)[:, 400 * HOP:]
    assert np.abs(y[:, 200 * HOP:] - z[:, 200 * HOP:]).max() < 1e-3
    e.extract.on = True; assert np.isfinite(run(e, x)).all()


def gains(e, x):
    g = []
    for i in range(0, x.shape[1], HOP): e.process(x[:, i:i + HOP]); g.append(20 * np.log10(e.bin_gain))
    return np.array(g)


def test_treble_limit_only_lowers_high_sounds():
    x = noise(-45, 600); x[:, ::7] *= 3; a, b = engine(volume_db=12), engine(volume_db=12); b.treble_cut = None; p, q = gains(a, x), gains(b, x)
    assert np.array_equal(p[:, ~HIGH], q[:, ~HIGH]) and (p <= q + 1e-9).all()      # 3 kHz까지는 그대로, 위는 커지지 않는다
    assert (p[:, HIGH] <= p[:, CORE].mean(1, keepdims=True) + 1e-9).all() and (q - p)[50:, HIGH].mean() > 1


def test_treble_limit_off_and_bypass():
    x = noise(); e = engine(volume_db=12); e.extract.on = False; e2 = engine(volume_db=12); e2.extract.on = False; e2.treble_cut = None
    assert np.array_equal(run(e, x), run(e2, x))
    y = run(engine(volume_db=12, bypass=True), x); assert np.abs(y[:, L:] - x[:, :-L]).max() < 1e-4


def test_wrong_file_is_refused():
    with pytest.raises(ValueError): Extractor(start.COMP)


def test_matches_training_code():
    p = Path(__file__).resolve().parents[3] / "analysis/extract"
    if not (p / "extract.py").exists(): pytest.skip("학습 코드 없음")
    pytest.importorskip("torch"); sys.path.insert(0, str(p))
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_extract", p / "extract.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    a, b, r = t.Stream(start.EXTRACT), Extractor(start.EXTRACT, floor=0), np.random.default_rng(2)
    for _ in range(200):
        X = (r.normal(size=(2, BINS)) + 1j * r.normal(size=(2, BINS))) * 10 ** r.uniform(-2, 1); assert np.abs(a.step(X) - b.step(X)).max() < 2e-3
