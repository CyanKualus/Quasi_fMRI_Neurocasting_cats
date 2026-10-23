"""Omitted electrodes disable only that hand's EMG trials and outputs."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest
import pyxdf

from emgcasting import core
import run_emg_cli


@pytest.fixture
def one_hand_xdf(tmp_path, monkeypatch):
    """Exercise the real XDF loader using two channels and synthetic markers."""
    def make(hand, other_markers=True):
        other = "left" if hand == "right" else "right"
        pair = (f"{hand}1", f"{hand}2")
        fs = 500.0
        time = np.arange(0, 60, 1 / fs)
        data = np.random.default_rng(42).normal(scale=1e-6, size=(time.size, 2))
        burst = (time >= 12.2) & (time < 13.2)
        data[burst, 0] += 1.2e-4 * np.sin(2 * np.pi * 70 * time[burst])
        other_condition = f"{other}_microrepeat" if other_markers else "boundary"
        marker_values = ["rest", f"{hand}_microrepeat", other_condition, "rest",
                         f"{hand}_microrepeat", other_condition, "rest", "end"]
        streams = [{
            "info": {"name": ["NVX136_Data"], "nominal_srate": [str(fs)],
                     "desc": [{"channels": [{"channel": [
                         {"label": [label]} for label in pair]}]}]},
            "time_series": data,
            "time_stamps": time + 100,
        }, {
            "info": {"name": ["PsychoPyMarkers"]},
            "time_series": [[value] for value in marker_values],
            "time_stamps": np.array([0, 10, 14, 18, 30, 34, 38, 59]) + 100,
        }]
        monkeypatch.setattr(pyxdf, "load_xdf", lambda *args, **kwargs: (streams, {}))
        (tmp_path / "om1.xdf").touch()
        config = core.ProcessingConfig(
            data_dir=str(tmp_path), recordings=["om1"], participant="D1_TEST",
            left_channels=pair if hand == "left" else (),
            right_channels=pair if hand == "right" else (),
            auto_marker_shift=False, marker_shift_s=0,
            output_root=str(tmp_path / "out"))
        return config, streams
    return make


@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("other_markers", [False, True])
def test_only_designated_hand_is_loaded_scored_and_saved(one_hand_xdf, hand,
                                                        other_markers):
    config, _streams = one_hand_xdf(hand, other_markers)
    batch = core.process_batch(config)
    result, = batch.recordings
    scored, = result.hands
    assert scored.hand == hand
    assert scored.condition == f"{hand}_microrepeat"
    assert scored.n_trials == 2
    np.testing.assert_array_equal(scored.analysis.onsets, [10, 30])
    # Other-hand markers still delimit trials even though they are not analysed.
    assert scored.movement_duration_s == 4
    assert scored.analysis.metrics.high.tolist() == [True, False]

    output = Path(batch.output_dir)
    assert [p.name for p in output.glob("*.png")] == [f"om1_{hand}_hand_tkeo.png"]
    assert [p.name for p in (output / "trials" / "om1").iterdir()] == [hand]
    assert sorted(p.name for p in Path(scored.trial_dir).iterdir()) == [
        "trial_1.png", "trial_2.png", "trial_metrics.csv"]
    with open(batch.summary_csv, newline="", encoding="utf-8") as handle:
        row, = list(csv.DictReader(handle))
    assert row["hand"] == hand
    assert row["condition"] == f"{hand}_microrepeat"
    assert row["trials"] == "2"


def test_designated_missing_channels_still_fail(one_hand_xdf):
    config, _streams = one_hand_xdf("right")
    config.left_channels = ("missing+", "missing-")
    with pytest.raises(ValueError, match="channel 'missing\\+' not found"):
        core.analyze_batch(config)


def test_designated_hand_still_needs_its_trial_markers(one_hand_xdf):
    config, streams = one_hand_xdf("right")
    streams[1]["time_series"] = [["rest"], ["end"]]
    streams[1]["time_stamps"] = np.array([100, 159])
    with pytest.raises(KeyError, match="right_microrepeat.*no events"):
        core.analyze_batch(config)


@pytest.mark.parametrize("hand", ["left", "right"])
def test_mixed_trial_types_are_selected_per_recording(one_hand_xdf, hand, monkeypatch):
    config, one_hand_streams = one_hand_xdf(hand, other_markers=False)
    other = "left" if hand == "right" else "right"
    setattr(config, f"{other}_channels", (f"{other}1", f"{other}2"))
    config.recordings = ["om1", "qm1", "om2"]
    for name in config.recordings:
        (Path(config.data_dir) / f"{name}.xdf").touch()

    # The middle file has neither the other hand's channels nor its trials.
    # Both overt files contain both, including the one after the one-hand run.
    import copy
    both_streams = copy.deepcopy(one_hand_streams)
    data = both_streams[0]
    data["time_series"] = np.column_stack((data["time_series"], data["time_series"]))
    data["info"]["desc"][0]["channels"][0]["channel"].extend(
        [{"label": [f"{other}1"]}, {"label": [f"{other}2"]}])
    both_streams[1]["time_series"] = [
        [f"{other}_microrepeat" if row[0] == "boundary" else row[0]]
        for row in both_streams[1]["time_series"]]
    monkeypatch.setattr(pyxdf, "load_xdf", lambda path, **kwargs:
                        (one_hand_streams if Path(path).stem == "qm1" else both_streams, {}))

    messages = []
    batch = core.process_batch(config, messages.append)
    assert [[result.hand for result in recording.hands] for recording in batch.recordings] == [
        ["left", "right"], [hand], ["left", "right"]]
    assert batch.recordings[1].skipped_hands == {other: "no trials in this recording"}
    assert batch.recordings[0].skipped_hands == batch.recordings[2].skipped_hands == {}
    assert any(f"{other} EMG skipped" in message for message in messages)
    assert [side for side, _, _ in config.enabled_hands()] == ["left", "right"]
    with open(batch.summary_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert [(row["recording"], row["hand"]) for row in rows if row["recording"] == "qm1"] == [
        ("qm1", hand)]
    assert sorted(path.name for path in (Path(batch.output_dir) / "trials" / "qm1").iterdir()) == [hand]


def test_missing_rest_is_still_an_error(one_hand_xdf):
    config, streams = one_hand_xdf("right", other_markers=False)
    for row in streams[1]["time_series"]:
        if row[0] == "rest":
            row[0] = "boundary"
    with pytest.raises(KeyError, match="rest.*no events"):
        core.analyze_batch(config)


def test_both_hands_omitted_skips_loading_and_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "load_xdf", lambda *args, **kwargs:
                        pytest.fail("disabled EMG must not load recordings"))
    config = core.ProcessingConfig(
        str(tmp_path), ["absent"], left_channels=(), right_channels=(),
        output_root=str(tmp_path / "out"))
    messages = []
    batch = core.process_batch(config, messages.append)
    assert batch.recordings == []
    assert batch.summary_csv == ""
    assert not (tmp_path / "out").exists()
    assert "EMG skipped" in messages[0]


@pytest.mark.parametrize("hand", ["left", "right"])
def test_cli_can_disable_either_hand(one_hand_xdf, hand, monkeypatch):
    config, _streams = one_hand_xdf(hand, other_markers=False)
    other = "left" if hand == "right" else "right"
    monkeypatch.setattr(sys, "argv", [
        "run_emg_cli.py", "--folder", config.data_dir, "--files", "om1",
        f"--{hand}-emg", f"{hand}1,{hand}2", f"--{other}-emg=",
        "--no-auto-marker-shift", "--marker-shift", "0", "--no-trial-figures",
        "--participant", config.participant, "--out-root", config.output_root])
    assert run_emg_cli.main() == 0
    with open(core.planned_output_dir(config) / "emg_summary.csv",
              newline="", encoding="utf-8") as handle:
        assert [row["hand"] for row in csv.DictReader(handle)] == [hand]


def test_cli_with_both_hands_omitted_is_a_successful_skip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "run_emg_cli.py", "--folder", str(tmp_path), "--files", "absent",
        "--left-emg=", "--right-emg=", "--out-root", str(tmp_path / "out")])
    assert run_emg_cli.main() == 0
    assert "EMG skipped" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
