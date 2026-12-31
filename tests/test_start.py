import json

import pytest

from footstep_eq import start


def test_outputs_hide_the_cable_and_non_wasapi_devices():
    apis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
    dev = [("헤드폰", 2, 0), ("헤드폰", 2, 1), ("CABLE Input (VB-Audio)", 2, 1), ("마이크", 0, 1)]
    dev = [dict(name=n, max_output_channels=c, hostapi=h) for n, c, h in dev]
    assert start.outputs(dev, apis, True) == ["헤드폰"]


def test_choose_repeats_until_a_valid_number():
    answers = iter(["", "0", "9", "가", "2"])
    assert start.choose(["a", "b"], lambda _: next(answers)) == "b"


@pytest.mark.parametrize("text", ['{"loud_db": -999}', '{"typo": 1}', "not json", '{"own_db": "x"}', '{"own_db": null}', "[1]"])
def test_bad_settings_file_gives_a_clear_message(tmp_path, text):
    p = tmp_path / "settings.json"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="settings.json"):
        start.load_config(p)


def test_settings_file_overrides_defaults(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"own_db": -6}), encoding="utf-8-sig")   # 메모장이 BOM을 붙여도 읽는다
    cfg = start.load_config(p)
    assert cfg["own_db"] == -6 and cfg["footstep_db"] == start.DEFAULTS["footstep_db"]


def test_launcher_passes_valid_options_to_live(monkeypatch, tmp_path):
    import sounddevice as sd
    seen = []
    dev = [dict(name="CABLE Output (VB-Audio)", max_input_channels=2, max_output_channels=0, hostapi=0),
           dict(name="헤드폰", max_input_channels=0, max_output_channels=2, hostapi=0)]
    monkeypatch.setattr(sd, "query_devices", lambda: dev)
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Windows WASAPI"}])
    monkeypatch.setattr(start, "CONFIG", tmp_path / "settings.json")
    monkeypatch.setattr(start, "load_config", lambda: dict(start.DEFAULTS))
    monkeypatch.setattr(start, "choose", lambda names: names[0])
    monkeypatch.setattr(start.live, "main", seen.extend)
    start.main([])
    assert "--loud-db=-60" in seen and "--own-memory-ms=1500" in seen
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["output"] == "헤드폰"


def test_record_mode_starts_bypassed_and_collecting(monkeypatch, tmp_path):
    import sounddevice as sd
    seen = []
    dev = [dict(name="CABLE Output (VB-Audio)", max_input_channels=2, max_output_channels=0, hostapi=0),
           dict(name="헤드폰", max_input_channels=0, max_output_channels=2, hostapi=0)]
    monkeypatch.setattr(sd, "query_devices", lambda: dev)
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Windows WASAPI"}])
    monkeypatch.setattr(start, "CONFIG", tmp_path / "settings.json")
    monkeypatch.setattr(start, "load_config", lambda: dict(start.DEFAULTS, output="헤드폰"))
    monkeypatch.setattr(start.live, "main", seen.extend)
    start.main(["--record"])
    assert {"--bypass", "--collect", f"--collect-gb={start.RECORD_GB}"} <= set(seen)
    seen.clear(); start.main([])
    assert "--bypass" not in seen and "--collect" not in seen


def test_comp_record_keeps_filter_on_and_collects(monkeypatch, tmp_path):
    import sounddevice as sd
    seen = []
    dev = [dict(name="CABLE Output (VB-Audio)", max_input_channels=2, max_output_channels=0, hostapi=0),
           dict(name="헤드폰", max_input_channels=0, max_output_channels=2, hostapi=0)]
    monkeypatch.setattr(sd, "query_devices", lambda: dev)
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Windows WASAPI"}])
    monkeypatch.setattr(start, "CONFIG", tmp_path / "settings.json")
    monkeypatch.setattr(start, "load_config", lambda: dict(start.DEFAULTS, output="헤드폰"))
    monkeypatch.setattr(start, "check", lambda *a, **k: 0)
    monkeypatch.setattr(start.live, "main", seen.extend)
    start.main(["--comp", "--record"])
    assert "--comp" in seen and "--collect" in seen and "--bypass" not in seen and "--volume-db=12" in seen
    seen.clear(); start.main(["--comp"])
    assert "--comp" in seen and "--collect" not in seen and "--volume-db=12" in seen
    assert "--delta" not in seen
    seen.clear(); start.main(["--delta"])
    assert {"--comp", "--collect", "--delta", "--assist-db=0", "--volume-db=12"} <= set(seen) and "--bypass" not in seen
    with pytest.raises(SystemExit):
        start.main(["--delta", "--comp"])
    with pytest.raises(SystemExit):
        start.main(["--gate", "--record"])
