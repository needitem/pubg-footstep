import sys
import types

import numpy as np
import pytest
import soundfile as sf

from footstep_eq import autolabel as al
from footstep_eq import separate, synth
from footstep_eq.dsp import HOP, SR
from footstep_eq.live import Collector


def ambient(rng, n, level):
    return np.stack([synth._filt(rng.standard_normal(n), "lowpass", 3000) for _ in range(2)]) * level


def test_split_is_lossless_and_keeps_background_out():
    rng = np.random.default_rng(0)
    n = SR * 6
    bg = ambient(rng, n, .003)
    x = (synth.pan(rng, synth.footsteps(rng, n)) * .15 + bg).astype(np.float32)
    ev, rest = separate.split(x, separate.noise_floor(x))
    np.testing.assert_allclose(ev + rest, x, atol=1e-5)
    only, _ = separate.split(bg.astype(np.float32), separate.noise_floor(bg))
    assert (only ** 2).sum() < .02 * (bg ** 2).sum()


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(synth, "DATA", tmp_path)
    monkeypatch.setattr(al, "DATA", tmp_path)
    monkeypatch.setattr(al, "PLAY", tmp_path / "play")
    monkeypatch.setattr(al, "GROUPS", tmp_path / "models" / "groups.npz")
    (tmp_path / "play").mkdir()
    return tmp_path


def test_background_of_recording_becomes_other(data):
    rng = np.random.default_rng(1)
    n = SR * 12
    x = np.zeros(n)
    x[:n // 2] = synth.footsteps(rng, n // 2)   # 뒤 절반은 배경만
    (data / "footstep").mkdir()
    sf.write(data / "footstep" / "a.wav", (x * .2 + ambient(rng, n, .003)).T, SR, subtype="PCM_24")
    ev, bg = synth.real_clip(rng, "footstep", SR * 3)
    assert ev.shape == bg.shape == (2, SR * 3)
    assert np.abs(ev).max() == pytest.approx(1) and (bg ** 2).sum() > 0


def test_silent_recording_is_rejected(data):
    (data / "loud").mkdir()
    sf.write(data / "loud" / "a.wav", np.zeros((SR * 3, 2)), SR)
    with pytest.raises(ValueError, match="구분되는 소리"):
        synth.real_clip(np.random.default_rng(0), "loud", SR)


def test_group_review_apply(data, monkeypatch, capsys):
    """발소리·총성만 있는 녹음 → 묶기 → (사람 답변 흉내) → 종류별 파일."""
    rng = np.random.default_rng(2)
    n = SR * 60
    foot, gun = np.zeros(n), np.zeros(n)
    foot[:SR * 28] = synth.footsteps(rng, SR * 28) * .06
    for s in range(30, 58, 4):
        gun[s * SR:(s + 3) * SR] = synth.gunshots(rng, SR * 3) * .8
    sf.write(data / "play" / "p.wav", ((foot + gun) + ambient(rng, n, .0005)).T, SR, subtype="PCM_24")
    al.cmd_group(4)

    heard = []
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(
        play=lambda x, *_a, **_k: heard.append(x), sleep=lambda _ms: None,
        query_hostapis=lambda: [{"name": "x"}],
        query_devices=lambda: [{"name": "hp", "hostapi": 0, "max_output_channels": 2}]))
    g = al.load_groups()
    order = np.argsort(-g["size"])
    # 음량(특징 26번)이 큰 묶음은 총성으로 답한다
    loud = g["centers"][:, 26] > 0
    answers = iter("2" if loud[j] else "1" for j in order)
    monkeypatch.setattr("builtins.input", lambda _p: next(answers))
    monkeypatch.setattr(sys, "platform", "darwin")
    al.cmd_review("hp")
    assert heard and max(np.abs(x).max() for x in heard) <= .26

    keep = data / "footstep"
    keep.mkdir()
    sf.write(keep / "mine.wav", np.zeros((SR, 2)), SR)   # 직접 녹음한 파일은 건드리지 않는다
    al.cmd_apply()
    al.cmd_apply()
    assert (keep / "mine.wav").exists() and (keep / "auto_0000.wav").exists()
    x, _ = sf.read(keep / "auto_0000.wav")
    y, _ = sf.read(data / "loud" / "auto_0000.wav")
    assert np.abs(x).max() < .1 and np.abs(y).max() > .3
    assert "사용하고" in capsys.readouterr().out


def test_collector_writes_and_respects_limits(tmp_path):
    c = Collector(tmp_path, min_free_gb=0)
    x = np.random.default_rng(0).uniform(-.5, .5, (2, HOP)).astype(np.float32)
    for _ in range(100):
        c.push(x)
    c.close()
    y, sr = sf.read(next(tmp_path.glob("*.wav")))
    assert sr == SR and len(y) + c.lost * HOP == 100 * HOP
    np.testing.assert_allclose(y[:HOP].T, x, atol=1e-6)

    full = Collector(tmp_path, max_gb=1e-6, min_free_gb=0)
    full.push(x)
    full.close()
    assert "한도" in full.stopped and len(list(tmp_path.glob("*.wav"))) == 1
