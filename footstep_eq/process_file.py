"""녹음 파일로 효과 확인: python -m footstep_eq.process_file 입력.wav 출력.wav"""
import argparse
from pathlib import Path

import numpy as np

from .dsp import HOP, SR
from .engine import LATENCY_SAMPLES, Engine, Settings
from .live import DEFAULT_MODEL
from .model import NumpyModel


def run(engine, x):
    """x: (2, n) -> 지연을 보정한 같은 길이의 출력."""
    n = x.shape[1]
    padded = np.pad(x, ((0, 0), (0, LATENCY_SAMPLES + -n % HOP))).astype(np.float32)
    out = [engine.process(padded[:, i:i + HOP]) for i in range(0, padded.shape[1], HOP)]
    return np.concatenate(out, axis=1)[:, LATENCY_SAMPLES:LATENCY_SAMPLES + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args()
    if a.src.resolve() == a.dst.resolve():
        ap.error("입력과 출력 파일이 같습니다.")
    import soundfile as sf
    x, sr = sf.read(a.src, dtype="float32", always_2d=True)
    if sr != SR:
        ap.error(f"{SR} Hz 파일만 지원합니다 (현재 {sr} Hz).")
    x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
    sf.write(a.dst, run(Engine(NumpyModel(a.model), Settings()), x.T).T, SR)


if __name__ == "__main__":
    main()
