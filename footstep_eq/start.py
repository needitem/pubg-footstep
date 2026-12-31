"""Windows용 간편 실행기. 헤드폰을 한 번 고르면 기억하고 권장 설정으로 필터를 켠다.

python -m footstep_eq.start            실행
python -m footstep_eq.start --setup    헤드폰 다시 고르기
python -m footstep_eq.start --check    소리 장치 없이 모델과 처리 속도만 점검
python -m footstep_eq.start --record   필터를 끄고 원래 소리를 들으며 플레이 소리를 녹음(학습 자료 모으기)
python -m footstep_eq.start --comp --record   압축 모드로 들으면서 필터 전 원래 소리를 녹음
python -m footstep_eq.start --new      시험: 새 발소리 추출 모델 + 압축 모드로 들으면서 원래 소리를 녹음
python -m footstep_eq.start --delta    델타포스: PUBG로 배운 모델 없이 압축만 하고, data/delta에 따로 녹음
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):   # 게임이 쓸 CPU를 뺏지 않는다
    os.environ.setdefault(_k, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import live
from .dsp import HOP, SR
from .comp import load_comp
from .engine import Engine, Settings
from .extract import attach
from .model import NumpyModel, OwnerModel

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "settings.json"
FINDER, JUDGE = ROOT / "models" / "finder.npz", ROOT / "models" / "judge.npz"
GATE = ROOT / "models" / "gate.npz"   # 시험용 발소리 통과 모델
COMP = ROOT / "models" / "comp.npz"   # 압축 + 발소리 강조
EXTRACT = ROOT / "models" / "extract.npz"   # 시험 중인 발소리 추출 모델
COMP_VOLUME_DB = 12   # 압축 모드 전체 음량. 사용자가 게임에서 듣고 고른 값(2026-12-29)
RECORD_GB = 50   # 녹음 최대 용량. 1시간에 약 1 GB
DEFAULTS = {"output": None, "footstep_db": 24, "loud_db": -60, "other_db": -6, "own_db": -24,
            "own_caution": 2.5, "own_memory_ms": 1500, "volume_db": 6, "buffer": 4}


def load_config(path=CONFIG):
    cfg = dict(DEFAULTS)
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8-sig"))
            unknown = set(saved) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"모르는 항목 {sorted(unknown)}")
            cfg.update(saved)
            make_settings(cfg)
        except (ValueError, TypeError, AttributeError) as e:
            raise SystemExit(f"{path.name} 내용이 잘못됐습니다: {e}\n파일을 지우고 다시 실행하면 기본값으로 돌아갑니다.")
    return cfg


def make_settings(cfg):
    return Settings(**{k: float(v) for k, v in cfg.items() if k not in ("output", "buffer")})


def outputs(devices, apis, windows):
    """고를 수 있는 헤드폰·스피커. 가상 케이블로 되돌리면 소리가 맴돌아서 뺀다."""
    return [d["name"] for d in devices
            if d["max_output_channels"] >= 2 and "cable" not in d["name"].lower()
            and (not windows or "WASAPI" in apis[d["hostapi"]]["name"])]


def choose(names, ask=input):
    print("\n소리를 들을 헤드폰(또는 스피커)을 고르세요.")
    for i, n in enumerate(names, 1):
        print(f"  {i}. {n}")
    while True:
        s = ask("번호: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(names):
            return names[int(s) - 1]
        print(f"1~{len(names)} 사이의 번호를 입력하세요.")


def check(cfg, seconds=3, comp=False, new=False):
    """1회 처리 시간이 2.67 ms보다 충분히 짧아야 끊기지 않는다."""
    eng = load_comp(COMP) if comp else Engine(OwnerModel(NumpyModel(FINDER), NumpyModel(JUDGE)), make_settings(cfg))
    if new:
        attach(eng, EXTRACT)
    x = np.random.default_rng(0).normal(0, .01, (2, HOP * int(seconds * SR / HOP))).astype(np.float32)
    ms = []
    for i in range(0, x.shape[1], HOP):
        t = time.perf_counter()
        y = eng.process(x[:, i:i + HOP])
        ms.append((time.perf_counter() - t) * 1000)
        if not np.isfinite(y).all():
            raise SystemExit("모델 점검 실패: 출력이 정상이 아닙니다.")
    mean, p99, budget = float(np.mean(ms)), float(np.percentile(ms, 99)), HOP / SR * 1000
    print(f"모델 정상. 처리 시간 평균 {mean:.2f} ms, 상위 1% {p99:.2f} ms (한도 {budget:.2f} ms)")
    if p99 > budget * .6:
        print("이 PC에서는 여유가 적습니다. 소리가 끊기면 settings.json의 buffer를 8로 올리세요.")
    return p99


def main(argv=None):
    ap = argparse.ArgumentParser(description="PUBG 발소리 필터 간편 실행")
    ap.add_argument("--setup", action="store_true", help="헤드폰 다시 고르기")
    ap.add_argument("--check", action="store_true", help="소리 장치 없이 점검만")
    ap.add_argument("--gate", action="store_true", help="시험: 발소리만 통과시키고 나머지는 막는다(원본도 녹음)")
    ap.add_argument("--record", action="store_true", help="필터를 끄고 플레이 소리를 data/play에 녹음")
    ap.add_argument("--comp", action="store_true", help="큰 소리는 누르고 작은 소리는 키운다")
    ap.add_argument("--delta", action="store_true", help="델타포스용 압축 모드(PUBG 모델을 쓰지 않음). data/delta에 녹음")
    ap.add_argument("--new", action="store_true", help="시험: 새 발소리 추출 모델을 압축 앞에 붙인다(원본도 녹음)")
    a = ap.parse_args(argv)
    if a.new:
        if a.gate or a.record or a.comp or a.delta:
            ap.error("--new는 --gate, --record, --comp, --delta와 함께 쓸 수 없습니다.")
        a.comp = a.record = True
    if a.delta:
        if a.gate or a.record or a.comp:
            ap.error("--delta는 --gate, --record, --comp와 함께 쓸 수 없습니다.")
        a.comp = a.record = True
    if a.gate + a.record + a.comp > 1 and not (a.comp and a.record and not a.gate):
        ap.error("--gate, --record, --comp는 하나만 고르세요(--comp --record만 함께 쓸 수 있음).")
    cfg = load_config()
    check(cfg, comp=a.comp, new=a.new)
    if a.check:
        return
    import sounddevice as sd
    devices, apis = list(sd.query_devices()), sd.query_hostapis()
    if not any("cable output" in d["name"].lower() and d["max_input_channels"] >= 2 for d in devices):
        raise SystemExit("가상 케이블(CABLE Output)이 없습니다. VB-CABLE을 설치하고 PC를 다시 켠 뒤 실행하세요.")
    names = outputs(devices, apis, sys.platform == "win32")
    if not names:
        raise SystemExit("소리를 낼 헤드폰이나 스피커를 찾지 못했습니다.")
    if a.setup or cfg["output"] not in names:
        cfg["output"] = choose(names)
        CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.record:
        print(f"\n[녹음 모드] {'압축 모드로 들리고, 필터 전' if a.comp else '필터는 꺼져 있고'} 원래 소리를 {live.DATA_DELTA if a.delta else live.DATA_PLAY}에 10분 단위로 저장합니다.\n"
              "게임 내 음성 채팅도 녹음되니 녹음 파일은 공유하지 마세요. 끝낼 때는 q.")
    game = "델타포스" if a.delta else "PUBG"
    print(f"\n듣는 장치: {cfg['output']}\n"
          f"볼륨 믹서에서 {game}의 출력 장치가 'CABLE Input'인지 확인하세요. 헤드폰 볼륨은 낮게 시작하세요.")
    if a.gate:
        print("[시험 모드] 발소리만 통과시킵니다. b를 누르면 원래 소리와 번갈아 들을 수 있습니다.")
        return live.main(["--input", "CABLE Output", "--output", cfg["output"], "--model", str(GATE), "--buffer", str(cfg["buffer"]),
                          "--footstep-db=18", "--loud-db=-60", "--other-db=-24", "--volume-db=6", "--collect", f"--collect-gb={RECORD_GB}"])
    if a.new:
        print("[새 모델 시험] n을 누르면 새 모델과 지금까지 쓰던 필터가 번갈아 바뀝니다.\n"
              "[고음 줄이기] 켜져 있습니다. t를 누르면 끄고 켤 수 있습니다.")
    if a.comp:
        print("[압축 모드] 총소리는 누르고 작은 소리는 키웁니다. b로 원래 소리와 비교, v 숫자로 전체 음량을 바꿉니다.")
        return live.main(["--input", "CABLE Output", "--output", cfg["output"], "--comp", str(COMP), "--buffer", str(cfg["buffer"]), f"--volume-db={COMP_VOLUME_DB}",
                          *(["--collect", f"--collect-gb={RECORD_GB}"] if a.record else []),
                          *(["--extract", str(EXTRACT)] if a.new else []),
                          *(["--delta", "--assist-db=0"] if a.delta else [])])
    live.main(["--input", "CABLE Output", "--output", cfg["output"], "--model", str(FINDER),
               "--owner-model", str(JUDGE), "--buffer", str(cfg["buffer"]),
               *(f"--{k.replace('_', '-')}={cfg[k]}" for k in DEFAULTS if k not in ("output", "buffer")),
               *(["--bypass", "--collect", f"--collect-gb={RECORD_GB}"] if a.record else [])])


if __name__ == "__main__":
    main()
