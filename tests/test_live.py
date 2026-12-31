"""가짜 sounddevice로 live.main 전체 경로(장치 선택→콜백→명령→종료)를 돌린다."""
import csv
import sys
import time
import types

import numpy as np
import pytest

from footstep_eq import live
from footstep_eq.dsp import HOP, SR


class FakeStream:
    made = []

    def __init__(self, device, callback, blocksize, channels, **_):
        self.cb, self.latency = callback, .01
        assert blocksize == HOP and channels == 2
        FakeStream.made.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def fake_sd():
    dev = [
        {"name": "CABLE Output", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "CABLE Output", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Headphones", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2},
    ]
    return types.SimpleNamespace(
        WasapiSettings=lambda **k: k,
        query_devices=lambda: dev, CallbackAbort=RuntimeError,
        query_hostapis=lambda: [{"name": "MME"}, {"name": "Windows WASAPI"}],
        InputStream=FakeStream, OutputStream=FakeStream)


class FakeModel:
    def step(self, e):
        y = np.zeros((3, len(e)), np.float32)
        y[2] = 1
        return y


def test_live_loop(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(live, "MEASURES", tmp_path / "m.csv")
    monkeypatch.setattr(live, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(live, "DATA_PLAY", tmp_path / "play")
    FakeStream.made.clear()
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd())
    monkeypatch.setattr(live, "sys", types.SimpleNamespace(platform="win32"))   # soundfile은 실제 플랫폼을 봐야 한다
    monkeypatch.setattr(live, "load_model", lambda _p: FakeModel())
    monkeypatch.setattr(sys, "argv", ["live", "--input", "cable output", "--output", "headph", "--collect"])
    script = iter(["m", "m 9", "m 3"] + ["zz"] * 12 + ["m", "m 1", "m", "s", "f 15", "f 99", "f x", "v 12", "v 99", "b", "zzz", "q"])
    played = []

    def pump(_prompt):
        i, o = FakeStream.made
        for _ in range(20):
            i.cb(np.full((HOP, 2), .01, np.float32), HOP, None, None)
            out = np.empty((HOP, 2), np.float32)
            o.cb(out, HOP, None, None)
            played.append(out)
        return next(script)
    monkeypatch.setattr("builtins.input", pump)
    live.main()
    assert np.allclose(played[-1], .01, atol=1e-4)
    text = capsys.readouterr().out
    assert "예상 지연" in text and text.count("잘못된 값") == 3 and "필터 꺼짐" in text
    assert "기타: +0.0 dB" in text and "측정하지 못했습니다" in text
    rows = (tmp_path / "m.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 2 and ",기타," in rows[1]
    log, = (tmp_path / "logs").glob("*.csv")
    wav, = (tmp_path / "play").glob("*.wav")
    assert wav.stem == log.stem + "_000"
    rows = [r for r in csv.DictReader(log.open(encoding="utf-8-sig")) if r["일"] != "끊김 변화"]
    assert [(r["일"], r["값"]) for r in rows[1:]] == [("f", "15"), ("v", "12"), ("b", "꺼짐"), ("종료", "")]
    assert rows[0]["일"] == "시작" and rows[0]["전체 음량 dB"] == "0" and rows[0]["필터"] == "켜짐"
    assert rows[-1]["전체 음량 dB"] == "12" and rows[-1]["필터"] == "꺼짐"
    assert float(rows[-1]["녹음 초"]) == round(len(played) * HOP / SR, 1)


def test_log_records_dropouts_and_survives_failure(tmp_path):
    counts = [0, 0, 0, 0]
    log = live.SessionLog(tmp_path, "s", lambda: (1.0, 16.0, True, tuple(counts)), every=.01)
    log.write("시작")
    counts[0] = 2
    for _ in range(200):
        if "끊김 변화" in log.path.read_text(encoding="utf-8-sig"):
            break
        time.sleep(.01)
    time.sleep(.05)   # 그대로면 더 쓰지 않는다
    log.close()
    rows = list(csv.DictReader(log.path.open(encoding="utf-8-sig")))
    assert [(r["일"], r["끊김"]) for r in rows] == [("시작", "0"), ("끊김 변화", "2"), ("종료", "2")]
    (tmp_path / "file").write_text("")
    bad = live.SessionLog(tmp_path / "file", "s", lambda: (0.0, 0.0, True, (0, 0, 0, 0)))
    bad.write("v", "12")
    bad.close()
    assert bad.error


def test_ambiguous_or_missing_device_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(SystemExit):
        live.find_device(fake_sd(), "CABLE", "input")
    with pytest.raises(SystemExit):
        live.find_device(fake_sd(), "nope", "output")


def test_delta_keeps_recordings_apart(monkeypatch, tmp_path):
    for k in ("LOGS", "DATA_PLAY", "DATA_DELTA"):
        monkeypatch.setattr(live, k, tmp_path / k)
    FakeStream.made.clear()
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd())
    monkeypatch.setattr(live, "sys", types.SimpleNamespace(platform="win32"))
    script = iter(["v 6", "q"])

    def pump(_prompt):
        for _ in range(20):
            FakeStream.made[0].cb(np.full((HOP, 2), .01, np.float32), HOP, None, None)
        return next(script)
    monkeypatch.setattr("builtins.input", pump)
    live.main(["--input", "cable output", "--output", "headph", "--comp", str(live.ROOT / "models/comp.npz"), "--assist-db=0", "--delta", "--collect"])
    assert sorted(p.suffix for p in (tmp_path / "DATA_DELTA").iterdir()) == [".csv", ".wav"]
    assert not (tmp_path / "LOGS").exists() and not (tmp_path / "DATA_PLAY").exists()
