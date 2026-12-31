import numpy as np

from footstep_eq.dsp import BANDS
from footstep_eq.model import LAGS, GateModel, NumpyModel, load_model


def test_gate_model_loads_and_gives_probabilities(tmp_path):
    rng = np.random.default_rng(0); n = (len(LAGS) * BANDS, 8, 6, BANDS)
    p = tmp_path / "g.npz"
    np.savez(p, **{f"gate_w{i}": rng.normal(size=(n[i + 1], n[i])) for i in range(3)}, **{f"gate_b{i}": np.zeros(n[i + 1]) for i in range(3)})
    m = load_model(p); assert isinstance(m, GateModel)
    for _ in range(300):
        q = m.step(rng.normal(size=BANDS).astype(np.float32))
    assert q.shape == (3, BANDS) and np.allclose(q.sum(0), 1) and (q >= 0).all()


def test_gate_model_reads_the_lags_it_was_trained_on(tmp_path):
    w = np.zeros((BANDS, len(LAGS) * BANDS)); w[0, 3 * BANDS] = 1   # LAGS[3]번째 전 프레임의 0번 대역만 본다
    p = tmp_path / "g.npz"; e = np.eye(BANDS)
    np.savez(p, gate_w0=w, gate_w1=e, gate_w2=e, **{f"gate_b{i}": np.zeros(BANDS) for i in range(3)})
    m = GateModel(p); xs = np.linspace(-1, 1, 400)
    for x in xs: q = m.step(np.full(BANDS, x, np.float32))
    assert np.isclose(np.log(q[0, 0] / q[1, 0]), 4 * xs[-1 - LAGS[3]] + 4, atol=1e-3)
