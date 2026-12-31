"""학습에 쓰지 않은 합성 장면에서 소리 종류별 음량 변화를 잰다.

혼합음으로 정한 게인을 각 stem에 그대로 적용해, 섞인 상태에서 종류별로
얼마나 커지고 작아졌는지 분리해서 측정한다.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .dsp import HOP, WIN, WINDOW
from .engine import Engine, Settings
from .live import DEFAULT_MODEL
from .model import NumpyModel
from .synth import scene


def measure(seed):
    rng = np.random.default_rng((987654, seed))
    s = scene(rng, 4.0, use_real=False)
    eng = Engine(NumpyModel(DEFAULT_MODEL), Settings())
    mix = s.sum(0)
    pre, post = [], []
    for i in range(WIN, mix.shape[1] - HOP, HOP):
        eng.process(mix[:, i:i + HOP])
        if i < WIN * 3:
            continue
        spec = np.fft.rfft(s[:, :, i + HOP - WIN:i + HOP] * WINDOW, axis=-1)
        p = np.abs(spec) ** 2
        # 1.5 kHz 이하만 보면 저역에 치우치므로 전체 대역 합을 쓴다
        pre.append(p.sum((1, 2)))
        post.append((p * eng.bin_gain ** 2).sum((1, 2)))
    pre, post = np.array(pre), np.array(post)
    res = {}
    act = pre > pre.max(0) * 1e-3
    act &= pre.max(0) > 0
    foot, loud = act[:, 0], act[:, 1]

    def change(k, m):
        return 10 * np.log10(post[m, k].sum() / pre[m, k].sum()) if m.sum() > 5 else np.nan
    res["발소리 (총성 없음)"] = change(0, foot & ~loud)
    res["발소리 (총성과 겹침)"] = change(0, foot & loud)
    res["총성·폭발음"] = change(1, loud)
    res["배경음 (둘 다 없음)"] = change(2, ~foot & ~loud)
    return res


def main():
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(measure, range(160), chunksize=5))
    print(f"{'':20s} 중앙값   하위10%  상위10%  장면수 (dB)")
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        v = v[np.isfinite(v)]
        lo, mid, hi = np.percentile(v, [10, 50, 90])
        print(f"{k:20s} {mid:+6.1f}  {lo:+6.1f}  {hi:+6.1f}  {len(v)}")

    eng = Engine(NumpyModel(DEFAULT_MODEL))
    x = np.random.default_rng(0).normal(0, .1, (2, HOP)).astype(np.float32)
    t = []
    for _ in range(8000):
        a = time.perf_counter()
        eng.process(x)
        t.append((time.perf_counter() - a) * 1000)
    print(f"hop당 처리: 중앙값 {np.median(t):.3f} ms, 99.9% {np.percentile(t, 99.9):.3f} ms "
          f"(한도 {HOP / 48:.2f} ms)")


if __name__ == "__main__":
    main()
