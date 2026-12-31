"""C# 필터가 파이썬 필터와 같은 소리를 내는지 비교할 기준. python gui/Tests/make_reference.py <만들 폴더> [실제 녹음.wav 시작초]
입력과 출력은 좌우가 번갈아 놓인 float32. 기준 파일은 저장소에 넣지 않는다."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from footstep_eq import start
from footstep_eq.comp import load_comp
from footstep_eq.dsp import HOP, SR
from footstep_eq.engine import Settings
from footstep_eq.extract import attach

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
if len(sys.argv) > 2:
    import soundfile as sf
    x = sf.read(sys.argv[2], start=int(float(sys.argv[3]) * SR), frames=HOP * 7500, dtype="float32")[0].T
else:   # 작은 잡음, 발소리 같은 짧은 소리, 총소리 같은 큰 소리, 좌우가 다른 소리, 무음
    r = np.random.default_rng(3); n = HOP * 3000; x = r.normal(size=(2, n)) * 3e-4
    for i, at in enumerate(range(9000, n - 9000, 14000)):
        k = r.normal(size=(2, 6000)) * np.exp(-np.arange(6000) / 900) * (0.4 if i % 5 == 4 else 0.01)
        x[:, at:at + 6000] += k * [[1], [r.uniform(.2, 1)]]
    x[:, n // 2:n // 2 + 20000] = 0
    x = x.astype(np.float32)
x.T.tofile(out / "input.f32")
for name, kw, foot, slope, cut in (("default", {}, 8, 1, 10), ("changed", dict(volume_db=5), 3, .5, 15), ("no_treble", {}, 8, 1, None), ("bypass", dict(bypass=True), 8, 1, 10)):
    e = load_comp(start.COMP, Settings(**{"volume_db": 12, **kw}), assist_db=foot); attach(e, start.EXTRACT); e.loud_slope, e.treble_cut = slope, cut
    np.concatenate([e.process(x[:, i:i + HOP]).copy() for i in range(0, x.shape[1], HOP)], 1).T.astype(np.float32).tofile(out / f"{name}.f32")
