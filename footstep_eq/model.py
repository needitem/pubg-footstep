"""소형 GRU 추론기. 실행 PC에는 numpy만 있으면 된다."""
import numpy as np

from .dsp import BANDS

HIDDEN = 96
PARAMS = ("in_w", "in_b", "g1_wi", "g1_bi", "g1_wh", "g1_bh",
          "g2_wi", "g2_bi", "g2_wh", "g2_bh", "out_w", "out_b")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            missing = [k for k in PARAMS if k not in f]
            if missing:
                raise ValueError(f"모델 파일 형식이 맞지 않습니다: {missing}")
            self.p = {k: f[k].astype(np.float32) for k in PARAMS}
        # 3종 모델(발소리·큰소리·기타)과, 좌우 정보를 받아 본인 발소리를 나누는 4종 모델을 지원한다.
        h = len(self.p["g1_bh"]) // 3
        shapes = (self.p["in_w"].shape, self.p["out_w"].shape)
        if shapes not in (((h, 2 * BANDS), (3 * BANDS, h)), ((h, 3 * BANDS), (4 * BANDS, h))):
            raise ValueError("모델 크기가 코드와 다릅니다. 다시 학습하세요.")
        self.has_own = shapes[1][0] == 4 * BANDS
        self.reset()

    def reset(self):
        self.h1 = np.zeros(len(self.p["g1_bh"]) // 3, np.float32)
        self.h2 = np.zeros(len(self.p["g1_bh"]) // 3, np.float32)
        self.prev = None

    def _gru(self, name, x, h):
        p = self.p
        a = p[name + "_wi"] @ x + p[name + "_bi"]
        b = p[name + "_wh"] @ h + p[name + "_bh"]
        n = len(h)
        r = _sigmoid(a[:n] + b[:n])
        z = _sigmoid(a[n:2 * n] + b[n:2 * n])
        c = np.tanh(a[2 * n:] + r * b[2 * n:])
        return (1 - z) * c + z * h

    def step(self, log_e, side=None):
        """log_e, side: (BANDS,) -> 확률 (3 또는 4, BANDS)  순서: footstep, loud, other(, own)."""
        prev = log_e if self.prev is None else self.prev
        self.prev = log_e
        x = [log_e, 4 * (log_e - prev)] + ([side] if self.has_own else [])
        x = np.concatenate(x)
        x = np.tanh(self.p["in_w"] @ x + self.p["in_b"])
        self.h1 = self._gru("g1", x, self.h1)
        self.h2 = self._gru("g2", self.h1, self.h2)
        y = (self.p["out_w"] @ (self.h1 + self.h2) + self.p["out_b"]).reshape(-1, BANDS)
        y = np.exp(y - y.max(axis=0))
        return y / y.sum(axis=0)


class OwnerModel:
    """두 모델을 하나로 묶는다. finder가 발소리를 찾고, judge는 그 발소리가 본인 것인지만 정한다.

    judge가 틀려도 총성·기타 판정과 발소리 찾기에는 영향이 없다.
    """
    has_own = True

    def __init__(self, finder, judge):
        if finder.has_own or not judge.has_own:
            raise ValueError("발소리를 찾는 모델은 3종, 본인을 구분하는 모델은 4종이어야 합니다.")
        self.finder, self.judge = finder, judge

    def reset(self):
        self.finder.reset()
        self.judge.reset()

    def step(self, log_e, side):
        foot, loud, other = self.finder.step(log_e)
        q = self.judge.step(log_e, side)
        own = (q[3] + 1e-9) / (q[0] + q[3] + 2e-9)
        return np.stack([foot * (1 - own), loud, other, foot * own])


LAGS = (0, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 80, 110)   # 최근 0.3초를 띄엄띄엄 본다(1칸 2.7 ms)


class GateModel:
    """최근 소리 모양만 보는 작은 신경망. 대역마다 발소리 비율을 내고, 나머지는 모두 큰소리(loud)로 둔다."""
    has_own = False

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = [f[f"gate_w{i}"].astype(np.float32) for i in range(3)]
            self.b = [f[f"gate_b{i}"].astype(np.float32) for i in range(3)]
        if self.w[0].shape[1] != len(LAGS) * BANDS or self.w[2].shape[0] != BANDS:
            raise ValueError("모델 크기가 코드와 다릅니다. 다시 학습하세요.")
        self.reset()

    def reset(self):
        self.ring = None
        self.i = 0

    def step(self, log_e, side=None):
        n = LAGS[-1] + 1
        if self.ring is None:
            self.ring = np.tile(log_e, (n, 1))
        self.i = (self.i + 1) % n
        self.ring[self.i] = log_e
        x = 4 * self.ring[(self.i - np.array(LAGS)) % n].ravel() + 4   # 대략 -3~3 범위
        for w, b in zip(self.w[:2], self.b[:2]):
            x = np.maximum(w @ x + b, 0)
        foot = _sigmoid(self.w[2] @ x + self.b[2])
        return np.stack([foot, 1 - foot, np.zeros_like(foot)])


def load_model(path):
    with np.load(path, allow_pickle=False) as f:
        gate = "gate_w0" in f
    return GateModel(path) if gate else NumpyModel(path)
