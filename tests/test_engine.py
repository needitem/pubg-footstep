import numpy as np
import pytest

from footstep_eq.dsp import BAND_MATRIX, BANDS, HOP
from footstep_eq.engine import LATENCY_SAMPLES, Engine, Settings
from footstep_eq.live import JitterBuffer
from footstep_eq.model import NumpyModel
from footstep_eq.process_file import run


class Fixed:
    """모든 밴드를 한 종류로 판정하는 가짜 모델."""
    def __init__(self, cls):
        self.y = np.zeros((3, BANDS), np.float32)
        self.y[cls] = 1

    def step(self, _):
        return self.y


def noise(level, n=HOP * 200, seed=0):
    return np.random.default_rng(seed).normal(0, level, (2, n)).astype(np.float32)


def rms_db(x):
    return 20 * np.log10(np.sqrt((x ** 2).mean()))


def test_band_weights_sum_to_one():
    np.testing.assert_allclose(BAND_MATRIX.sum(1), 1, atol=1e-6)


def test_bypass_is_transparent_and_latency_is_exact():
    x = noise(.05)
    y = run(Engine(Fixed(0), Settings(bypass=True)), x)
    np.testing.assert_allclose(y[:, LATENCY_SAMPLES:-512], x[:, LATENCY_SAMPLES:-512], atol=1e-5)


@pytest.mark.parametrize("cls,expected", [(0, 12), (1, -24), (2, 0)])
def test_each_class_gets_its_gain(cls, expected):
    x = noise(.003)
    y = run(Engine(Fixed(cls)), x)
    assert rms_db(y[:, 9600:-1024]) - rms_db(x[:, 9600:-1024]) == pytest.approx(expected, abs=.2)


def test_ceiling_holds_even_when_model_is_wrong():
    x = noise(.002)
    x[:, 9000:12000] = np.random.default_rng(1).uniform(-1, 1, (2, 3000))  # 갑작스러운 폭발
    y = run(Engine(Fixed(0)), x)
    assert np.abs(y).max() <= 10 ** (-9 / 20) + 1e-6


def test_left_right_balance_is_preserved():
    m = noise(.003)[:1]
    y = run(Engine(Fixed(0)), np.concatenate([m, m * .3]))
    np.testing.assert_allclose(y[1], y[0] * .3, atol=1e-6)


def test_bad_samples_do_not_poison_output():
    e = Engine(Fixed(2))
    x = np.full((2, HOP), np.nan, np.float32)
    e.process(x)
    assert all(np.isfinite(e.process(noise(.01, HOP))).all() for _ in range(10))


def test_invalid_input_rejected(tmp_path):
    with pytest.raises(ValueError):
        Engine(Fixed(0)).process(np.zeros((2, 64), np.float32))
    with pytest.raises(ValueError):
        Settings(footstep_db=60)
    np.savez(tmp_path / "bad.npz", a=np.zeros(1))
    with pytest.raises(ValueError):
        NumpyModel(tmp_path / "bad.npz")


def test_jitter_buffer_bounds_delay_and_recovers():
    jb = JitterBuffer(target_hops=4)
    h = np.ones((2, HOP), np.float32)
    assert not jb.read(HOP).any()          # 채워지기 전에는 무음
    for _ in range(100):
        jb.write(h)
    assert jb.buf.shape[1] <= 2 * jb.target + 2 * HOP and jb.drops > 0
    while jb.read(HOP).all():
        pass
    assert jb.underruns <= 1
    for _ in range(5):
        jb.write(h)
    assert jb.read(HOP).all()


def test_numpy_model_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from footstep_eq.train import build_net, save
    net = build_net()
    save(net, tmp_path / "m.npz")
    e = np.random.default_rng(0).normal(-.5, .3, (50, BANDS)).astype(np.float32)
    want = net(torch.from_numpy(e)[None]).softmax(2)[0].detach().numpy()
    m = NumpyModel(tmp_path / "m.npz")
    np.testing.assert_allclose(np.stack([m.step(r) for r in e]), want, atol=1e-5)


def test_volume_raises_everything_but_never_exceeds_ceiling():
    x = noise(.003)
    y = run(Engine(Fixed(2), Settings(volume_db=12)), x)
    assert rms_db(y[:, 9600:-1024]) - rms_db(x[:, 9600:-1024]) == pytest.approx(12, abs=.2)
    y = run(Engine(Fixed(0), Settings(volume_db=24)), noise(.3))
    assert np.abs(y).max() <= 10 ** (-9 / 20) + 1e-6
    with pytest.raises(ValueError):
        Settings(volume_db=40)


def _write_model(path, own):
    rng = np.random.default_rng(0)
    h, n_in, n_out = 8, (3 if own else 2) * 32, (4 if own else 3) * 32
    shapes = {"in_w": (h, n_in), "in_b": (h,), "out_w": (n_out, h), "out_b": (n_out,)}
    for g in ("g1", "g2"):
        shapes |= {f"{g}_wi": (3 * h, h), f"{g}_bi": (3 * h,),
                   f"{g}_wh": (3 * h, h), f"{g}_bh": (3 * h,)}
    p = {k: rng.normal(0, .1, s).astype(np.float32) for k, s in shapes.items()}
    if own:
        p["out_b"][96:] = 50.0   # 무조건 '본인 발소리'로 판정
    np.savez(path, **p)
    return NumpyModel(path)


def test_own_model_uses_own_gain_and_three_class_models_still_load(tmp_path):
    from footstep_eq.engine import Engine, Settings
    assert not _write_model(tmp_path / "old.npz", False).has_own
    x = np.random.default_rng(1).normal(0, .01, (2, 128 * 200)).astype(np.float32)
    level = {}
    for own_db in (0.0, -12.0):
        eng = Engine(_write_model(tmp_path / "own.npz", True),
                     Settings(footstep_db=24, other_db=-6, own_db=own_db))
        eng.meter = []
        y = np.concatenate([eng.process(x[:, i:i + 128]) for i in range(0, x.shape[1], 128)], 1)
        level[own_db] = 20 * np.log10(y[:, 5000:].std() / x.std())
        assert len(eng.meter[0]) == 5
    assert abs(level[0.0]) < .3 and abs(level[-12.0] + 12) < .5


def test_side_ratio_separates_center_from_off_center():
    from footstep_eq.dsp import side_ratio, stft
    m = np.random.default_rng(2).normal(0, .05, 48000).astype(np.float32)
    center = side_ratio(stft(np.stack([m, m]))).mean()
    slight = side_ratio(stft(np.stack([m, m * 10 ** (-.5 / 20)]))).mean()
    wide = side_ratio(stft(np.stack([m, np.roll(m, 20) * .5]))).mean()
    assert center < slight - .2 < wide - .4


def test_uncertain_own_footstep_is_treated_as_someone_else():
    from footstep_eq.engine import Engine, Settings

    class Half:
        has_own = True

        def step(self, log_e, side):
            p = np.zeros((4, 32), np.float32)
            p[0] = p[3] = .5
            return p

    x = np.zeros((2, 128), np.float32)
    eng = Engine(Half(), Settings(own_caution=4))
    eng.process(x)
    assert eng.probs[3].max() < .03 and np.allclose(eng.probs.sum(0), 1)
    eng = Engine(Half(), Settings(own_caution=0))
    eng.process(x)
    assert np.allclose(eng.probs[3], .5)


def test_owner_model_never_changes_what_counts_as_a_footstep(tmp_path):
    from footstep_eq.model import OwnerModel
    finder, judge = _write_model(tmp_path / "f.npz", False), _write_model(tmp_path / "j.npz", True)
    alone = NumpyModel(tmp_path / "f.npz")
    both = OwnerModel(finder, judge)
    rng = np.random.default_rng(3)
    for _ in range(20):
        e, side = rng.normal(0, 1, (2, 32)).astype(np.float32)
        a, b = alone.step(e), both.step(e, side)
        assert np.allclose(b[0] + b[3], a[0], atol=1e-6) and np.allclose(b[1:3], a[1:], atol=1e-6)
        assert (b[3] > .99 * a[0]).all()   # judge는 무조건 본인이라고 답하는 모델
    with pytest.raises(ValueError):
        OwnerModel(judge, finder)


def test_step_memory_smooths_a_momentary_wrong_owner_call():
    from footstep_eq.engine import Engine, Settings

    class Flicker:
        """계속 본인이라고 하다가 한순간만 남이라고 답한다."""
        has_own = True
        n = 0

        def step(self, log_e, side):
            self.n += 1
            p = np.zeros((4, 32), np.float32)
            mine = .001 if self.n == 100 else .999
            p[3], p[0] = mine, 1 - mine
            return p

    x = np.random.default_rng(4).normal(0, .01, (2, 128)).astype(np.float32)
    own = {}
    for ms in (0, 600):
        eng = Engine(Flicker(), Settings(own_caution=2.5, own_memory_ms=ms))
        for _ in range(100):
            eng.process(x)
        own[ms] = eng.probs[3].mean()
    assert own[0] < .01 and own[600] > .95
