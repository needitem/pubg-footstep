"""학습용 녹음: python -m footstep_eq.record --input "CABLE Output" --label footstep --seconds 60"""
import argparse
import time

import numpy as np

from .dsp import CLASSES, SR
from .live import find_device
from .synth import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--label", required=True, choices=CLASSES)
    ap.add_argument("--seconds", type=int, default=60)
    a = ap.parse_args()
    if not 3 <= a.seconds <= 600:
        ap.error("--seconds는 3~600이어야 합니다.")

    import sounddevice as sd
    import soundfile as sf
    dev = find_device(sd, a.input, "input")
    print(f"{a.seconds}초 녹음합니다. '{a.label}' 소리만 나게 하세요.")
    x = sd.rec(a.seconds * SR, samplerate=SR, channels=2, device=dev, dtype="float32")
    sd.wait()
    peak = float(np.abs(x).max())
    if peak < 1e-4:
        raise SystemExit("무음입니다. 입력 장치와 게임 출력 장치를 확인하세요.")
    path = DATA / a.label / f"{time.strftime('%Y%m%d_%H%M%S')}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, SR, subtype="PCM_24")
    print(f"저장: {path} (최대 {20 * np.log10(peak):.1f} dBFS)")


if __name__ == "__main__":
    main()
