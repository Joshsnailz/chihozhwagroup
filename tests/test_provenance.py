"""The record of what produced a run, and the data folder setting."""

import json

import pytest

from chihozhwagroup import config, provenance


def test_a_resumed_run_stops_when_a_model_an_input_or_a_setting_has_changed(tmp_path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text("one\n")
    run = tmp_path / "run"

    def record(digest="abc", top_k=5):
        return provenance.record(
            run,
            models={"subject": digest},
            inputs={"questions": questions},
            settings={"top_k": top_k},
        )

    first = record()
    assert first["inputs"]["questions"] == provenance.file_hash(questions)
    assert json.loads((run / "run.json").read_text()) == first
    assert record() == first
    with pytest.raises(SystemExit, match=r"models\.subject"):
        record(digest="def")
    with pytest.raises(SystemExit, match=r"settings\.top_k"):
        record(top_k=10)
    questions.write_text("two\n")
    with pytest.raises(SystemExit, match=r"inputs\.questions"):
        record()


def test_the_commit_is_recorded_and_not_compared(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "commit", lambda: "aaa")
    provenance.record(tmp_path, models={}, inputs={}, settings={})
    monkeypatch.setattr(provenance, "commit", lambda: "bbb")
    again = provenance.record(tmp_path, models={}, inputs={}, settings={})
    assert again["commits"] == ["aaa", "bbb"]


def test_a_data_path_goes_into_the_configured_folder_and_others_are_left_alone(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CHIHOZHWA_DATA_DIR", str(tmp_path / "elsewhere"))
    assert config.data_path("data/runs/x") == tmp_path / "elsewhere" / "runs" / "x"
    assert config.data_path("facts") == config.Path("facts")
    assert config.data_path("/absolute/data/x") == config.Path("/absolute/data/x")
    # With nothing set, in the environment or in a .env file, it is `data` in the repo.
    monkeypatch.delenv("CHIHOZHWA_DATA_DIR")
    assert config.Settings(_env_file=None).data_dir == config.Path("data")


def test_a_data_folder_on_a_drive_that_is_not_mounted_stops_with_a_message(monkeypatch):
    monkeypatch.setenv("CHIHOZHWA_DATA_DIR", "/Volumes/No Such Drive 4471/project")
    with pytest.raises(SystemExit, match="is not mounted"):
        config.data_path("data/kb")


def test_a_folder_with_rows_and_no_record_is_not_claimed(tmp_path):
    made = provenance.record(tmp_path, models={}, inputs={}, settings={}, rows_already=73)
    assert "first 73 rows" in made["not_recorded"]
    again = provenance.record(tmp_path, models={}, inputs={}, settings={}, rows_already=140)
    assert again["not_recorded"] == made["not_recorded"]
    fresh = provenance.record(tmp_path / "new", models={}, inputs={}, settings={})
    assert "not_recorded" not in fresh


def test_the_env_file_is_looked_for_beside_pyproject():
    assert (config.ENV_FILE.parent / "pyproject.toml").exists()


def test_a_setting_added_with_no_value_is_still_a_difference(tmp_path):
    provenance.record(tmp_path, models={}, inputs={}, settings={"top_k": 5})
    with pytest.raises(SystemExit, match="settings.sample"):
        provenance.record(tmp_path, models={}, inputs={}, settings={"top_k": 5, "sample": None})


def test_two_records_can_share_a_folder_under_different_names(tmp_path):
    provenance.record(tmp_path, models={"a": "1"}, inputs={}, settings={})
    provenance.record(tmp_path, models={"b": "2"}, inputs={}, settings={}, name="judge.json")
    assert (tmp_path / "run.json").exists() and (tmp_path / "judge.json").exists()
