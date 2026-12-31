"""발소리 추출 모델의 실시간 추론(numpy). 학습은 analysis/extract/extract.py. 주파수별 배율 하나를 좌우에 똑같이 곱해 방향이 남는다."""
import numpy as np

from .dsp import BINS

DILATIONS = (1, 2, 4, 8, 16, 32) * 2
TREBLE_CUT = 10.0   # dB. 고음이 귀를 찌른다는 의견으로 넣음(2026-12-31)


def attach(engine, path):
    """압축 엔진에 추출 모델과 큰 소리 누르기를 붙인다. 귀로 확인한 발소리는 모두 12.4 dB 이하, 플레이의 총소리 등은 20 dB 이상이었다."""
    engine.extract = Extractor(path, floor=0.2)
    engine.loud_db, engine.loud_slope = 13.0, 1.0
    engine.treble_cut = TREBLE_CUT


class Extractor:
    def __init__(self, path, floor=0.1):
        """floor: 가장 많이 줄일 때의 배율. 0.1이면 -20 dB까지만 줄여 주변 소리가 완전히 사라지지 않는다."""
        with np.load(path) as z:
            try:
                g = {k: z[k].astype(np.float32) for k in z.files}
                self.iw, self.ib, self.ow, self.ob = g["i.weight"][:, :, 0], g["i.bias"], g["o.weight"][:, :, 0], g["o.bias"]
                self.layers = [tuple(v) for v in ((g[f"t.{i}.a.weight"][:, 0], g[f"t.{i}.a.bias"], g[f"t.{i}.b.weight"][:, :, 0],
                                                   g[f"t.{i}.b.bias"], g[f"t.{i}.c.weight"][:, :, 0], g[f"t.{i}.c.bias"]) for i in range(len(DILATIONS)))]
            except KeyError as e:
                raise ValueError(f"{path}은 추출 모델이 아닙니다: {e} 없음")
        if self.iw.shape[1] != 2 * BINS or self.ow.shape[0] != BINS or not all(np.isfinite(v).all() for v in g.values()):
            raise ValueError(f"{path}의 크기나 값이 맞지 않습니다.")
        self.floor, self.on = floor, True
        self.past = [np.zeros((2 * d + 1, self.iw.shape[0]), np.float32) for d in DILATIONS]
        self.k = 0

    def step(self, spec):
        """spec: (2, BINS) 스펙트럼 -> (BINS,) 배율"""
        f = (np.log10(spec.real ** 2 + spec.imag ** 2 + 1e-7) / 4 + 1).astype(np.float32).ravel()
        h = np.maximum(self.iw @ f + self.ib, 0)
        for q, d, (a, ab, b, bb, c, cb) in zip(self.past, DILATIONS, self.layers):
            n = len(q)
            i = self.k % n
            q[i] = h
            v = q[(i - 2 * d) % n] * a[:, 0] + q[(i - d) % n] * a[:, 1] + h * a[:, 2] + ab
            h = h + c @ np.maximum(b @ v + bb, 0) + cb
        self.k += 1
        return np.maximum(1 / (1 + np.exp(-np.clip(self.ow @ h + self.ob, -50, 50))), self.floor)
