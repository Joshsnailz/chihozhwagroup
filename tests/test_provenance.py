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


def test_a_folder_is_hashed_by_the_names_and_contents_of_its_files(tmp_path):
    folder = tmp_path / "facts"
    (folder / "inner").mkdir(parents=True)
    (folder / "a.yaml").write_text("one", encoding="utf-8")
    (folder / "inner" / "b.yaml").write_text("two", encoding="utf-8")
    before = provenance.file_hash(folder)
    assert provenance.file_hash(folder) == before
    (folder / "inner" / "b.yaml").write_text("three", encoding="utf-8")
    changed = provenance.file_hash(folder)
    assert changed != before
    (folder / "inner" / "b.yaml").rename(folder / "inner" / "c.yaml")
    renamed = provenance.file_hash(folder)
    assert renamed not in (before, changed)
    # A hidden file the desktop leaves behind is not a change to the folder.
    (folder / ".DS_Store").write_bytes(b"\x00")
    assert provenance.file_hash(folder) == renamed
    empty = tmp_path / "empty"
    empty.mkdir()
    (tmp_path / "empty-file").write_bytes(b"")
    assert provenance.file_hash(empty) != provenance.file_hash(tmp_path / "empty-file")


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


def test_a_rescored_run_resumes_only_from_the_commit_that_scored_it(tmp_path, monkeypatch):
    assert provenance.mark_rescored(tmp_path) is None
    monkeypatch.setattr(provenance, "commit", lambda: "aaa")
    provenance.record(tmp_path, models={}, inputs={}, settings={})
    monkeypatch.setattr(provenance, "commit", lambda: "bbb")
    assert provenance.mark_rescored(tmp_path)["rescored_at"] == ["bbb"]
    again = provenance.record(tmp_path, models={}, inputs={}, settings={})
    assert again["rescored_at"] == ["bbb"]
    assert again["commits"] == ["aaa", "bbb"]
    assert json.loads((tmp_path / "run.json").read_text())["rescored_at"] == ["bbb"]
    # Rows added from another commit, the one the run was started at included, or from
    # a checkout with changes in it, would be scored by another rule than the rest.
    before = (tmp_path / "run.json").read_text()
    for other in ("aaa", "ccc", "bbb-changed", None):
        monkeypatch.setattr(provenance, "commit", lambda other=other: other)
        with pytest.raises(SystemExit, match="scored again at bbb, and this checkout is at"):
            provenance.record(tmp_path, models={}, inputs={}, settings={})
    assert (tmp_path / "run.json").read_text() == before
    # A record of another name in the folder has no scores of its own to mix.
    provenance.record(tmp_path, models={}, inputs={}, settings={}, name="judge.json")
    # The last entry is always the code the scores now come from, and the only commit
    # the run resumes from.
    monkeypatch.setattr(provenance, "commit", lambda: "ccc")
    provenance.mark_rescored(tmp_path)
    assert provenance.record(tmp_path, models={}, inputs={}, settings={})["rescored_at"] == [
        "bbb",
        "ccc",
    ]
    monkeypatch.setattr(provenance, "commit", lambda: "bbb")
    with pytest.raises(SystemExit, match="scored again at ccc, and this checkout is at bbb"):
        provenance.record(tmp_path, models={}, inputs={}, settings={})
    assert provenance.mark_rescored(tmp_path)["rescored_at"] == ["ccc", "bbb"]
    # A mark made with changes in the checkout is no commit to resume from, even from
    # that same checkout.
    for unknown in ("ddd-changed", None):
        monkeypatch.setattr(provenance, "commit", lambda unknown=unknown: unknown)
        provenance.mark_rescored(tmp_path)
        with pytest.raises(SystemExit, match="scored again at"):
            provenance.record(tmp_path, models={}, inputs={}, settings={})


def test_the_record_holds_what_the_run_ran_on(tmp_path, monkeypatch):
    answers = {
        "/api/tags": {
            "models": [{"name": "subject:8b", "details": {"quantization_level": "Q4_K_M"}}]
        },
        "/api/version": {"version": "0.21.0"},
    }

    class Reply:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    monkeypatch.setattr(
        provenance.httpx, "get", lambda url, timeout: Reply(answers[url.removeprefix("http://x")])
    )
    made = provenance.record(
        tmp_path, models={"subject:8b": "1"}, inputs={}, settings={}, base_url="http://x"
    )
    assert made["environments"][0]["ollama"] == "0.21.0"
    assert made["environments"][0]["quantisation"] == {"subject:8b": "Q4_K_M"}
    assert made["environments"][0]["python"]
    # The versions of what the search, the reranker and the client run on, and of the
    # customer API and the database client the support app's runs go through.
    import importlib.metadata

    assert made["environments"][0]["packages"] == {
        name: importlib.metadata.version(name)
        for name in (
            "httpx",
            "bm25s",
            "numpy",
            "onnxruntime",
            "tokenizers",
            "fastapi",
            "pydantic",
            "sqlalchemy",
            "psycopg",
        )
    }
    # A resume that does not ask Ollama again keeps what was recorded, and one on a
    # different Ollama adds to it.
    quiet = provenance.record(tmp_path, models={"subject:8b": "1"}, inputs={}, settings={})
    assert quiet["environments"] == made["environments"]
    answers["/api/version"] = {"version": "0.22.0"}
    later = provenance.record(
        tmp_path, models={"subject:8b": "1"}, inputs={}, settings={}, base_url="http://x"
    )
    assert [setup["ollama"] for setup in later["environments"]] == ["0.21.0", "0.22.0"]
