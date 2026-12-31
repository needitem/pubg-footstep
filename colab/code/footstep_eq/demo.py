"""합성음 데모 생성: python -m footstep_eq.demo  (0~4초 발소리, 4~8초 총성 추가, 8~12초 발소리)"""
import numpy as np
import soundfile as sf

from .dsp import SR
from .engine import Engine, Settings
from .live import DEFAULT_MODEL
from .model import NumpyModel
from .process_file import run
from .synth import DATA, ambience, footsteps, gunshots, pan


def main():
    rng = np.random.default_rng(20)
    n = 12 * SR
    x = pan(rng, footsteps(rng, n)) * .04 + pan(rng, ambience(rng, n)) * .008
    x[:, 4 * SR:8 * SR] += pan(rng, gunshots(rng, 4 * SR)) * .8
    x = x.astype(np.float32)
    y = run(Engine(NumpyModel(DEFAULT_MODEL), Settings()), x)
    out = DATA.parent / "demo"
    out.mkdir(exist_ok=True)
    for name, z in (("before", x), ("after", y)):
        sf.write(out / f"{name}.wav", z.T, SR)
        print(name, [f"{20 * np.log10(np.abs(z[:, a * SR:(a + 4) * SR]).max()):.1f} dBFS"
                     for a in (0, 4, 8)])


if __name__ == "__main__":
    main()
