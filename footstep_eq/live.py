"""실시간 실행: 가상 케이블에서 받아 처리한 뒤 헤드폰으로 내보낸다.

python -m footstep_eq.live --list
python -m footstep_eq.live --input "CABLE Output" --output "헤드폰 이름"

게임 프로세스·파일·메모리·네트워크에는 접근하지 않으며, 전역 키보드 후킹도 쓰지 않는다.
"""
import argparse
import csv
import queue
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .comp import load_comp
from .extract import TREBLE_CUT, attach
from .dsp import HOP, SR
from .engine import LATENCY_SAMPLES, Engine, Settings
from .model import NumpyModel, OwnerModel, load_model

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "footstep.npz"
DATA_PLAY = ROOT / "data" / "play"
MEASURES = ROOT / "measurements.csv"
LOGS = ROOT / "data" / "logs"
DATA_DELTA = ROOT / "data" / "delta"   # 델타포스 녹음. PUBG 자료와 섞지 않는다


class JitterBuffer:
    """입력·출력 장치의 클럭 차이를 흡수한다. 밀리면 1 hop을 교차 페이드로 버린다."""

    def __init__(self, channels=2, target_hops=4):
        self.target = target_hops * HOP
        self.buf = np.zeros((channels, 0), np.float32)
        self.lock = threading.Lock()
        self.primed = False
        self.underruns = self.drops = 0

    def write(self, x):
        with self.lock:
            self.buf = np.concatenate([self.buf, x], axis=1)
            if self.buf.shape[1] > 2 * self.target + 2 * HOP:
                fade = np.linspace(0, 1, HOP, dtype=np.float32)
                while self.buf.shape[1] > self.target + 2 * HOP:
                    head = self.buf[:, :HOP] * (1 - fade) + self.buf[:, HOP:2 * HOP] * fade
                    self.buf = np.concatenate([head, self.buf[:, 2 * HOP:]], axis=1)
                    self.drops += 1

    def read(self, n):
        with self.lock:
            if not self.primed and self.buf.shape[1] >= self.target:
                self.primed = True
            out = np.zeros((self.buf.shape[0], n), np.float32)
            if self.primed:
                k = min(n, self.buf.shape[1])
                out[:, :k] = self.buf[:, :k]
                self.buf = self.buf[:, k:]
                if k < n:  # 바닥나면 다시 채워질 때까지 무음
                    self.underruns += 1
                    self.primed = False
            return out


class Collector:
    """필터를 거치기 전 원본을 파일로 남긴다. 디스크 쓰기는 별도 스레드에서 한다."""

    def __init__(self, folder, max_gb=10.0, min_free_gb=5.0, part_minutes=10):
        self.folder, self.max_bytes = Path(folder), max_gb * 1e9
        self.min_free, self.part = min_free_gb * 1e9, part_minutes * 60 * SR
        self.folder.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=2000)   # 약 5초
        self.lost, self.stopped, self.samples = 0, None, 0
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def push(self, x):
        """오디오 콜백에서 호출. 절대 기다리지 않는다."""
        if self.stopped is None:
            try:
                self.q.put_nowait(x.copy())
                self.samples += x.shape[1]
            except queue.Full:
                self.lost += 1

    def _room(self):
        used = sum(p.stat().st_size for p in self.folder.glob("*.wav"))
        if used >= self.max_bytes:
            return f"수집 용량 한도({self.max_bytes / 1e9:.0f} GB) 도달"
        if shutil.disk_usage(self.folder).free < self.min_free:
            return "디스크 여유 공간 부족"
        return None

    def _run(self):
        import soundfile as sf
        f, count, part = None, 0, 0
        try:
            while True:
                x = self.q.get()
                if x is None:
                    return
                if f is None or count >= self.part:
                    if f:
                        f.close()
                        f = None
                    self.stopped = self._room()
                    if self.stopped:
                        return
                    f = sf.SoundFile(self.folder / f"{self.stamp}_{part:03d}.wav", "x", SR, 2, "PCM_24")
                    count, part = 0, part + 1
                f.write(x.T)
                count += x.shape[1]
        except Exception as e:   # 수집이 실패해도 소리는 계속 나와야 한다
            self.stopped = f"수집 오류: {e}"
        finally:
            if f:
                f.close()

    def close(self):
        if self.thread.is_alive():
            self.q.put(None)
            self.thread.join(timeout=10)


class SessionLog:
    """설정을 바꾼 시각·값과 끊김 횟수를 data/logs/<녹음과 같은 이름>.csv에 남긴다.
    한 줄마다 바로 저장해 창을 그냥 닫아도 남는다. 기록이 실패해도 소리는 계속 나온다."""

    HEAD = ["시각", "녹음 초", "일", "값", "전체 음량 dB", "필터", "끊김", "보정", "장치경고", "녹음 누락"]

    def __init__(self, folder, stamp, read, every=1.0):
        """read(): (녹음 초, 전체 음량, 필터 켜짐, (끊김, 보정, 장치경고, 녹음 누락))"""
        self.path, self.read, self.every = Path(folder) / f"{stamp}.csv", read, every
        self.lock, self.done, self.error = threading.Lock(), threading.Event(), None
        self.last = (0, 0, 0, 0)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "x", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow(self.HEAD)
        except OSError as e:
            self._fail(e)
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _fail(self, e):
        self.error = e
        print(f"기록을 저장하지 못합니다(소리는 계속 나옵니다): {e}")

    def write(self, event, value="", only_if_changed=False):
        with self.lock:
            sec, volume, on, counts = self.read()
            if self.error or (only_if_changed and counts == self.last):
                return
            self.last = counts
            try:
                with open(self.path, "a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"{sec:.1f}", event, value,
                                            f"{volume:g}", "켜짐" if on else "꺼짐", *counts])
            except OSError as e:
                self._fail(e)

    def _watch(self):
        while not self.done.wait(self.every):
            self.write("끊김 변화", only_if_changed=True)

    def close(self):
        self.done.set()
        self.thread.join(timeout=5)
        self.write("종료")


MARKS = {"1": "발소리", "2": "총성·폭발", "3": "기타"}


def summarize(rows):
    """측정 구간에서 소리가 두드러진 순간(상위 25%)의 음량 변화와 판정 비율."""
    a = np.array(rows, dtype=np.float64)
    if len(a) < SR // HOP // 2 or a[:, 0].max() < 1e-4:
        return None
    a = a[a[:, 0] >= np.percentile(a[:, 0], 75)]
    share = a[:, 2:].sum(0) / a[:, 2:].sum()
    change = 10 * np.log10(a[:, 1].sum() / a[:, 0].sum())
    return round(change, 1) + 0.0, share   # -0.0 표시 방지


def save_measure(path, model, label, seconds, change, share):
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["시각", "모델", "들은 소리", "초", "음량 변화 dB", "발소리", "큰소리", "기타"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), model, label, f"{seconds:.1f}",
                    f"{change:.1f}", *(f"{v:.2f}" for v in share)])


def find_device(sd, name, kind):
    """번호 또는 이름 일부로 장치를 찾는다. Windows에서는 WASAPI만 사용."""
    key = f"max_{kind}_channels"
    apis = sd.query_hostapis()
    hits = [(i, d) for i, d in enumerate(sd.query_devices())
            if d[key] >= 2 and (str(i) == name or name.lower() in d["name"].lower())]
    wasapi = [h for h in hits if "WASAPI" in apis[h[1]["hostapi"]]["name"]]
    if sys.platform == "win32" and not name.isdigit():
        hits = wasapi
    if len(hits) != 1:
        found = ", ".join(f"[{i}] {d['name']}" for i, d in hits) or "없음"
        raise SystemExit(f"{kind} 장치 '{name}'을 하나로 특정할 수 없습니다: {found}\n"
                         "--list로 확인한 번호를 지정하세요.")
    return hits[0][0]


KNOBS = {"f": "footstep_db", "l": "loud_db", "o": "other_db", "v": "volume_db",
         "w": "own_db", "c": "own_caution"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="발소리 증폭 / 총성 감쇠 실시간 필터")
    ap.add_argument("--list", action="store_true", help="오디오 장치 목록")
    ap.add_argument("--input", help="게임 소리가 들어오는 장치 (예: CABLE Output)")
    ap.add_argument("--output", help="실제로 듣는 장치")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--footstep-db", type=float, default=Settings.footstep_db)
    ap.add_argument("--loud-db", type=float, default=Settings.loud_db)
    ap.add_argument("--other-db", type=float, default=Settings.other_db)
    ap.add_argument("--ceiling-db", type=float, default=Settings.ceiling_db)
    ap.add_argument("--volume-db", type=float, default=Settings.volume_db,
                    help="총성을 줄인 뒤 전체 음량을 키우는 양(출력 상한은 유지)")
    ap.add_argument("--owner-model", type=Path,
                    help="발소리가 본인 것인지 구분하는 모델. 발소리 찾기는 --model이 맡는다")
    ap.add_argument("--own-db", type=float, default=Settings.own_db,
                    help="본인 발소리 dB(본인을 구분할 때만). 0이면 원래 크기")
    ap.add_argument("--own-caution", type=float, default=Settings.own_caution,
                    help="클수록 확실할 때만 본인으로 본다(0~10)")
    ap.add_argument("--own-memory-ms", type=float, default=Settings.own_memory_ms,
                    help="0보다 크면 최근 걸음들의 단서를 모아 본인 여부를 정한다")
    ap.add_argument("--buffer", type=int, default=4, help="버퍼 hop 수(1 hop=2.7ms). 끊기면 늘린다")
    ap.add_argument("--collect", action="store_true",
                    help="플레이 소리를 data/play에 저장(이 PC에만 저장)")
    ap.add_argument("--collect-gb", type=float, default=10.0, help="수집 최대 용량(GB)")
    ap.add_argument("--comp", type=Path, help="압축 모드 모델. 큰 소리는 누르고 작은 소리는 키운다(발소리·총성 dB 설정은 쓰지 않음)")
    ap.add_argument("--assist-db", type=float, default=8.0, help="압축 모드에서 발소리로 볼 때 더 키우는 양. 0이면 모델을 쓰지 않는 것과 같다")
    ap.add_argument("--extract", type=Path, help="압축 모드 앞에 붙일 발소리 추출 모델. n으로 켜고 끈다")
    ap.add_argument("--delta", action="store_true", help="녹음과 로그를 data/delta에 따로 저장")
    ap.add_argument("--bypass", action="store_true", help="필터를 끈 채 시작(원래 소리 그대로). b로 다시 켠다")
    a = ap.parse_args(argv)

    import sounddevice as sd
    if a.list:
        print(sd.query_devices())
        return
    if not a.input or not a.output:
        ap.error("--input과 --output이 필요합니다. --list로 장치를 확인하세요.")
    if not 2 <= a.buffer <= 64:
        ap.error("--buffer는 2~64여야 합니다.")
    settings = Settings(a.footstep_db, a.loud_db, a.other_db, a.ceiling_db,
                        volume_db=a.volume_db, own_db=a.own_db, own_caution=a.own_caution,
                        own_memory_ms=a.own_memory_ms, bypass=a.bypass)
    model = None if a.comp else load_model(a.model)
    if a.comp and a.owner_model:
        ap.error("--comp와 --owner-model은 함께 쓸 수 없습니다.")
    if a.owner_model:
        try:
            model = OwnerModel(model, NumpyModel(a.owner_model))
        except ValueError as e:
            ap.error(str(e))
    engine = load_comp(a.comp, settings, a.assist_db) if a.comp else Engine(model, settings)
    if a.extract:
        if not a.comp:
            ap.error("--extract는 --comp와 함께 써야 합니다.")
        try:
            attach(engine, a.extract)
        except (OSError, ValueError) as e:
            ap.error(str(e))
    dev_in, dev_out = find_device(sd, a.input, "input"), find_device(sd, a.output, "output")
    jb = JitterBuffer(target_hops=a.buffer)
    state = {"xrun": 0, "error": None}
    stop = threading.Event()
    collector = Collector(DATA_DELTA if a.delta else DATA_PLAY, a.collect_gb) if a.collect else None

    began = time.monotonic()

    def snapshot():
        sec = collector.samples / SR if collector else time.monotonic() - began
        return (sec, engine.settings.volume_db, not engine.settings.bypass,
                (jb.underruns, jb.drops, state["xrun"], collector.lost if collector else 0))

    def on_input(data, frames, _t, status):
        state["xrun"] += bool(status)
        try:
            x = data.T.astype(np.float32)
            if collector:
                collector.push(x)
            jb.write(engine.process(x))
        except Exception as e:
            state["error"] = e
            stop.set()
            raise sd.CallbackAbort from e

    def on_output(data, frames, _t, status):
        state["xrun"] += bool(status)
        data[:] = jb.read(frames).T

    common = dict(samplerate=SR, blocksize=HOP, channels=2, dtype="float32", latency="low")
    if sys.platform == "win32":   # 장치가 48 kHz로 설정돼 있지 않아도 Windows가 변환하게 한다
        common["extra_settings"] = sd.WasapiSettings(auto_convert=True)
    with sd.InputStream(device=dev_in, callback=on_input, **common) as i, \
            sd.OutputStream(device=dev_out, callback=on_output, **common) as o:
        log = SessionLog(DATA_DELTA if a.delta else LOGS, collector.stamp if collector else time.strftime("%Y%m%d_%H%M%S"), snapshot)
        log.write("시작", f"{(a.comp or a.model).name}{'+' + a.extract.name if a.extract else ''} 버퍼 {a.buffer}")
        ms = (LATENCY_SAMPLES + jb.target) / SR * 1000 + (i.latency + o.latency) * 1000
        print(f"동작 중. 예상 지연 약 {ms:.0f} ms\n"
              + ("플레이 소리를 수집합니다. 음성 채팅도 녹음되니 끄거나 다른 장치로 분리하세요.\n"
                 if collector else "") +
              "명령: b=켜기/끄기, f 숫자=발소리 dB, l 숫자=총성 dB, o 숫자=그 외 dB, v 숫자=전체 음량 dB,\n"
              "      w 숫자=본인 발소리 dB, c 숫자=본인 판정 신중함(클수록 덜 줄임), s=상태, q=종료\n"
              "측정: m 1=발소리, m 2=총성·폭발, m 3=기타 시작 → m=끝 (수치만 저장)")
        marking = None
        while not stop.is_set():
            try:
                cmd = input("> ").split()
            except (EOFError, KeyboardInterrupt):
                break
            if not cmd:
                continue
            if cmd[0] == "q":
                break
            if cmd[0] == "b":
                engine.settings.bypass = not engine.settings.bypass
                print("필터", "꺼짐" if engine.settings.bypass else "켜짐")
                log.write("b", "꺼짐" if engine.settings.bypass else "켜짐")
            elif cmd[0] == "n" and a.extract:
                engine.extract.on = not engine.extract.on
                print("새 모델", "켜짐" if engine.extract.on else "꺼짐(지금까지 쓰던 필터)")
                log.write("n", "켜짐" if engine.extract.on else "꺼짐")
            elif cmd[0] == "t" and a.extract:
                engine.treble_cut = TREBLE_CUT if engine.treble_cut is None else None
                print("고음 줄이기", "꺼짐" if engine.treble_cut is None else "켜짐")
                log.write("t", "꺼짐" if engine.treble_cut is None else "켜짐")
            elif cmd[0] == "s":
                p = engine.probs.mean(axis=1)
                own = f" 본인 {p[3]:.2f}" if len(p) == 4 else ""
                print(f"발소리 {p[0]:.2f}{own} 큰소리 {p[1]:.2f} | 끊김 {jb.underruns} "
                      f"보정 {jb.drops} 장치경고 {state['xrun']}")
                if collector:
                    print("수집:", collector.stopped or f"진행 중 (누락 {collector.lost})")
            elif cmd[0] == "m" and len(cmd) == 2 and cmd[1] in MARKS:
                marking, engine.meter = MARKS[cmd[1]], []
                print(f"'{marking}' 측정 중. 구간이 끝나면 m")
            elif cmd == ["m"] and marking:
                rows, engine.meter = engine.meter, None
                result = None if engine.settings.bypass else summarize(rows)
                if result is None:
                    print("측정하지 못했습니다(0.5초 미만, 무음 또는 필터 꺼짐).")
                else:
                    save_measure(MEASURES, a.model.name + (f"+{a.owner_model.name}" if a.owner_model else ""), marking, len(rows) * HOP / SR, *result)
                    g, p = result
                    print(f"{marking}: {g:+.1f} dB | 판정 발소리 {p[0]:.0%} "
                          f"큰소리 {p[1]:.0%} 기타 {p[2]:.0%}")
                marking = None
            elif cmd[0] in KNOBS and len(cmd) == 2:
                try:
                    engine.settings = replace(engine.settings, **{KNOBS[cmd[0]]: float(cmd[1])})
                    log.write(cmd[0], f"{float(cmd[1]):g}")
                except ValueError as e:
                    print("잘못된 값:", e)
            else:
                print("알 수 없는 명령")
        log.close()
    if collector:
        collector.close()
    if state["error"]:
        raise SystemExit(f"처리 중 오류로 중단: {state['error']}")


if __name__ == "__main__":
    main()
