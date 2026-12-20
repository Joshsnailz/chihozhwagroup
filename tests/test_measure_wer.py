"""`scripts/measure_wer.py` on tiny made-up speech sets, with ffmpeg and whisper-cli stood in
for. No tool of voice is run and no data set is read."""

import io
import json
import subprocess
import wave
from pathlib import Path

import measure_wer
import numpy as np
import pytest

from chihozhwagroup import voice


def wav_bytes(seconds: float, loudest: int) -> bytes:
    """A mono 16 kHz WAV of a tone whose loudest sample is `loudest`."""
    samples = loudest * np.sin(np.arange(int(seconds * voice.SAMPLE_RATE)) * 0.2)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(voice.SAMPLE_RATE)
        writer.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


class Tools:
    """ffmpeg writes a tone where it is told to (or silence, for a file named `quiet`);
    whisper prints what `said` holds for the clip ffmpeg read last."""

    def __init__(self, said: dict[str, str], fails: set[str] | None = None) -> None:
        self.said, self.fails = said, fails or set()
        self.last = ""
        self.calls: list[str] = []

    def __call__(
        self, arguments: list[str], **options: object
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(arguments[0])
        if arguments[0] == voice.FFMPEG:
            source, to = Path(arguments[arguments.index("-i") + 1]), Path(arguments[-1])
            self.last = source.stem
            if self.last in self.fails:
                return subprocess.CompletedProcess(arguments, 1, b"")
            to.write_bytes(wav_bytes(1.0, loudest=0 if self.last == "quiet" else 8000))
            return subprocess.CompletedProcess(arguments, 0, b"")
        return subprocess.CompletedProcess(arguments, 0, b"")

    # Stands in for the app's speech engine as well.
    def read(self, wav: Path) -> str:
        self.calls.append(voice.WHISPER_SERVER)
        return self.said[self.last]

    def stop(self) -> None:
        self.calls.append("stop")


def common_voice_folder(tmp_path: Path, rows: list[tuple[str, str, str]]) -> Path:
    folder = tmp_path / "en"
    (folder / "clips").mkdir(parents=True)
    lines = ["client_id\tpath\tsentence_id\tsentence\tage\tgender\taccents\tlocale"]
    for name, sentence, accent in rows:
        # One speaker an accent: clips of one accent share a speaker.
        lines.append(f"spk-{accent}\t{name}.mp3\ts\t{sentence}\t\tmale\t{accent}\ten")
        (folder / "clips" / f"{name}.mp3").write_bytes(b"made up")
    (folder / "test.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    return folder


def test_normalise_treats_both_sides_alike() -> None:
    assert measure_wer.normalise("I'm going — to SPAIN, 50 times!") == "im going to spain 50 times"
    assert measure_wer.normalise("I’m") == measure_wer.normalise("im")
    assert measure_wer.normalise("e-mail_me") == "e mail me"
    assert measure_wer.normalise("...") == ""


def test_common_voice_layout_and_a_quote_in_a_sentence(tmp_path: Path) -> None:
    folder = common_voice_folder(tmp_path, [("a", 'She said "hello" there.', "Scottish")])
    clips, listing = measure_wer.common_voice(folder)
    assert listing == folder / "test.tsv"
    assert clips[0].reference == 'She said "hello" there.'
    assert clips[0].audio == folder / "clips" / "a.mp3"
    assert clips[0].accent == "Scottish" and clips[0].age == measure_wer.NOT_GIVEN


def test_common_voice_older_accent_column_and_missing_columns(tmp_path: Path) -> None:
    folder = tmp_path / "en"
    folder.mkdir()
    (folder / "test.tsv").write_text("path\tsentence\taccent\nx.mp3\tHi.\tus\n", "utf-8")
    clips, _ = measure_wer.common_voice(folder)
    assert clips[0].accent == "us"
    (folder / "test.tsv").write_text("path\ttext\nx.mp3\tHi.\n", "utf-8")
    with pytest.raises(SystemExit, match="no column sentence"):
        measure_wer.common_voice(folder)
    with pytest.raises(SystemExit, match="is not there"):
        measure_wer.common_voice(tmp_path / "nowhere")


def test_afrispeech_keeps_general_and_finds_audio_written_from_another_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "audio"
    (root / "test" / "spk").mkdir(parents=True)
    (root / "test" / "spk" / "one.wav").write_bytes(b"x")
    listing = tmp_path / "test.csv"
    listing.write_text(
        "speaker_id,path,audio_id,transcript,age_group,gender,accent,domain\n"
        "s,/AfriSpeech-100/test/spk/one.wav,one,Hello there,26-40,Female,yoruba,general\n"
        "s,/AfriSpeech-100/test/spk/two.wav,two,Take the tablets,26-40,Female,igbo,clinical\n"
        't,test/spk/gone.wav,gone,"Yes, please",19-25,Male,zulu, General \n'
        "u,test/spk/none.wav,none,No domain,19-25,Male,zulu,\n",
        "utf-8",
    )
    clips, _ = measure_wer.afrispeech(listing, root)
    assert [clip.id for clip in clips] == ["one", "gone"]
    assert clips[0].audio == root / "test" / "spk" / "one.wav"
    assert clips[1].audio == root / "test" / "spk" / "gone.wav"
    assert clips[1].reference == "Yes, please" and clips[1].accent == "zulu"
    assert [clip.speaker for clip in clips] == ["s", "t"]
    with pytest.raises(SystemExit, match="is not a folder"):
        measure_wer.afrispeech(listing, tmp_path / "nowhere")


def test_chosen_limit_and_a_sample_that_repeats() -> None:
    clips = [measure_wer.Clip(str(i), "s", Path(f"{i}.mp3"), "a", "x", "y", "z") for i in range(20)]
    assert [c.id for c in measure_wer.chosen(clips, 3, None, 0)] == ["0", "1", "2"]
    once = measure_wer.chosen(clips, None, 5, 7)
    assert once == measure_wer.chosen(clips, None, 5, 7) and len(once) == 5
    assert [c.id for c in once] == sorted((c.id for c in once), key=int)


def test_interval_resamples_speakers_and_is_empty_without_clips() -> None:
    errors, words = np.array([1, 0, 2, 0, 1]), np.array([5, 5, 5, 5, 5])
    low, high = measure_wer.interval(errors, words, ["a", "b", "c", "d", "e"])
    assert low <= 4 / 25 <= high
    # One speaker holds every clip: every resample is that speaker, so no interval is given.
    assert measure_wer.interval(errors, words, ["a"] * 5) == []
    # Two speakers, one always right and one always wrong: only three rates can come out.
    two = measure_wer.interval(np.array([0, 0, 5, 5]), words[:4], ["a", "a", "b", "b"])
    assert set(two) <= {0.0, 0.5, 1.0}
    assert measure_wer.interval(np.array([]), np.array([]), []) == []


def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tools: Tools, *more: str) -> Path:
    folder = common_voice_folder(
        tmp_path,
        [
            ("a", "Is there an outage in Leeds?", "England"),
            ("b", "Hello there.", "Kenyan English"),
            ("quiet", "Nothing at all.", "England"),
            ("broken", "This one fails.", ""),
            ("blank", "...", "England"),
        ],
    )
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    monkeypatch.setattr(measure_wer.provenance, "commit", lambda: "abc123")
    monkeypatch.setattr(voice, "on_path", lambda tool: True)
    monkeypatch.setattr(measure_wer, "first_line", lambda arguments: "made up 1.0")
    monkeypatch.setattr(voice, "engine_version", lambda: "whisper.cpp 1.9.5")
    out = tmp_path / "out"
    measure_wer.main(
        ["common-voice", "--folder", str(folder), "--whisper-model", str(model),
         "--out", str(out), *more],
        run=tools,
        server=tools,
    )  # fmt: skip
    return out


def test_a_run_scores_skips_and_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = Tools(
        {"a": "[BLANK_AUDIO] Is there an outage in Leeds", "b": "Hello the"},
        fails={"broken"},
    )
    out = run(tmp_path, monkeypatch, tools)
    rows = {
        row["id"]: row for row in map(json.loads, (out / "rows.jsonl").read_text().splitlines())
    }
    assert rows["a.mp3"]["substitutions"] + rows["a.mp3"]["deletions"] == 0
    assert rows["b.mp3"]["substitutions"] == 1
    assert rows["quiet.mp3"]["silent"] and rows["quiet.mp3"]["deletions"] == 3
    assert rows["broken.mp3"]["failed"] == "audio_unreadable"
    assert rows["blank.mp3"]["left_out"] == "empty_reference"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["overall"]["clips"] == 3
    assert summary["overall"]["reference_words"] == 6 + 2 + 3
    assert summary["overall"]["word_error_rate"] == round(4 / 11, 4)
    overall = summary["overall"]
    assert (overall["substitutions"], overall["deletions"], overall["insertions"]) == (1, 3, 0)
    assert (
        overall["substitutions"] + overall["deletions"] + overall["insertions"] == overall["errors"]
    )
    without = summary["overall_without_taken_as_silence"]
    assert (without["substitutions"], without["deletions"], without["insertions"]) == (1, 0, 0)
    assert summary["by_accent"]["England"]["clips"] == 2
    assert summary["by_accent"]["England"]["speakers"] == 1
    assert summary["overall"]["speakers"] == 2
    assert summary["summarised_at_commit"] == "abc123"
    assert summary["bootstrap"] == {
        "over": "speakers",
        "resamples": measure_wer.RESAMPLES,
        "seed": measure_wer.BOOTSTRAP_SEED,
    }
    assert rows["a.mp3"]["speaker"] == "spk-England"
    assert summary["failed"] == {"audio_unreadable": 1}
    assert summary["left_out"] == {"empty_reference": 1}
    assert summary["taken_as_silence"] == 1
    assert summary["taken_as_silence_words"] == 3
    assert summary["overall_without_taken_as_silence"]["reference_words"] == 6 + 2
    record = json.loads((out / "run.json").read_text())
    assert record["settings"]["dataset"] == "common-voice"
    assert set(record["inputs"]) == {"list", "whisper_model"}
    assert record["settings"]["folder"].endswith("en")
    assert json.loads((out / "environment.json").read_text())["speech_engine"] == (
        "whisper.cpp 1.9.5"
    )
    # Silence is not sent to whisper; the blank reference is not read at all.
    assert tools.calls.count(voice.WHISPER_SERVER) == 2


def test_a_resume_skips_rows_already_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said = {"a": "x", "b": "y"}
    out = run(tmp_path, monkeypatch, Tools(said, fails={"broken"}))
    lines = (out / "rows.jsonl").read_text().splitlines()
    (out / "rows.jsonl").write_text("\n".join(lines[:2]) + "\n")
    again = Tools(said, fails={"broken"})
    folder = tmp_path / "en"
    model = tmp_path / "model.bin"
    measure_wer.main(
        ["common-voice", "--folder", str(folder), "--whisper-model", str(model), "--out", str(out)],
        run=again,
        server=again,
    )
    assert again.calls.count(voice.FFMPEG) == 2
    assert len((out / "rows.jsonl").read_text().splitlines()) == 5


def test_a_resume_tries_failed_clips_again_and_keeps_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = {"a": "x", "b": "y", "broken": "this one fails"}
    out = run(tmp_path, monkeypatch, Tools(said, fails={"broken"}))
    again = Tools(said, fails={"broken"})
    arguments = ["common-voice", "--folder", str(tmp_path / "en"), "--whisper-model",
                 str(tmp_path / "model.bin"), "--out", str(out)]  # fmt: skip
    measure_wer.main(arguments, run=again, server=again)
    assert again.calls == [voice.FFMPEG, "stop"]
    last = measure_wer.latest(measure_wer.load(out / "rows.jsonl"))
    broken = next(row for row in last if row["id"] == "broken.mp3")
    assert broken["failed"] == "audio_unreadable"
    assert broken["earlier_failures"] == ["audio_unreadable"]
    fixed = Tools(said)
    measure_wer.main(arguments, run=fixed, server=fixed)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["failed"] == {} and summary["overall"]["clips"] == 4
    assert len((out / "rows.jsonl").read_text().splitlines()) == 7


def test_a_half_written_last_line_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said = {"a": "x", "b": "y"}
    out = run(tmp_path, monkeypatch, Tools(said, fails={"broken"}))
    lines = (out / "rows.jsonl").read_text().splitlines()
    (out / "rows.jsonl").write_text("\n".join(lines[:2]) + '\n{"id": "quiet.mp')
    assert len(measure_wer.load(out / "rows.jsonl")) == 2
    assert "half-written" in capsys.readouterr().out
    measure_wer.main(
        ["common-voice", "--folder", str(tmp_path / "en"), "--whisper-model",
         str(tmp_path / "model.bin"), "--out", str(out)],
        run=(half := Tools(said, fails={"broken"})),
        server=half,
    )  # fmt: skip
    assert len(measure_wer.load(out / "rows.jsonl")) == 5
    (out / "rows.jsonl").write_text('{"id": "x\n' + "\n".join(lines))
    with pytest.raises(SystemExit, match="Line 1"):
        measure_wer.load(out / "rows.jsonl")


def test_a_resume_with_another_setting_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = run(tmp_path, monkeypatch, Tools({"a": "x", "b": "y"}, fails={"broken"}))
    with pytest.raises(SystemExit, match="started with something different"):
        measure_wer.main(
            ["common-voice", "--folder", str(tmp_path / "en"), "--whisper-model",
             str(tmp_path / "model.bin"), "--out", str(out), "--limit", "2"],
            run=Tools({}),
        )  # fmt: skip


def test_out_needs_a_clean_commit_and_dry_run_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = common_voice_folder(tmp_path, [("a", "Hi.", "England")])
    (folder / "clips" / "a.mp3").unlink()
    monkeypatch.setattr(measure_wer.provenance, "commit", lambda: "abc123-changed")
    with pytest.raises(SystemExit, match="not at a commit"):
        measure_wer.main(["common-voice", "--folder", str(folder), "--out", str(tmp_path / "o")])
    measure_wer.main(
        ["common-voice", "--folder", str(folder), "--dry-run"],
        run=lambda *a, **k: pytest.fail("ran a tool"),
    )
    assert "1 clips" in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_a_missing_folder_stops_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="is not a folder"):
        measure_wer.main(["common-voice", "--folder", str(tmp_path / "gone"), "--dry-run"])
    with pytest.raises(SystemExit, match="Give --csv"):
        measure_wer.main(["afrispeech", "--dry-run"])


def test_summarise_only_rewrites_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = run(tmp_path, monkeypatch, Tools({"a": "x", "b": "y"}, fails={"broken"}))
    (out / "summary.json").unlink()
    measure_wer.main(
        ["common-voice", "--folder", str(tmp_path / "en"), "--out", str(out), "--summarise-only"],
        run=lambda *a, **k: pytest.fail("ran a tool"),
    )
    assert json.loads((out / "summary.json").read_text())["overall"]["clips"] == 3
    monkeypatch.setattr(measure_wer.provenance, "commit", lambda: "abc123-changed")
    with pytest.raises(SystemExit, match="not at a commit"):
        measure_wer.main(
            ["common-voice", "--folder", str(tmp_path / "en"), "--out", str(out),
             "--summarise-only"]
        )  # fmt: skip


def test_decoding_defaults_are_read_from_the_engines_help(monkeypatch: pytest.MonkeyPatch) -> None:
    help_text = (
        "  -bo N,     --best-of N                 [2      ] number of best candidates\n"
        "  -bs N,     --beam-size N               [-1     ] beam size for beam search\n"
        "  -nf,       --no-fallback               [false  ] do not use temperature fallback\n"
    )
    done = subprocess.CompletedProcess([], 0, stdout=help_text, stderr="")
    monkeypatch.setattr(measure_wer.subprocess, "run", lambda *a, **k: done)
    assert measure_wer.decoding_defaults() == {
        "best-of": "2",
        "beam-size": "-1",
        "no-fallback": "false",
    }


def test_clips_over_the_app_limit_are_counted_and_given_apart() -> None:
    def clip(
        name: str, speaker: str, accent: str, s: int, d: int, i: int, words: int, over: bool
    ) -> dict[str, object]:
        return {
            "id": name, "speaker": speaker, "accent": accent, "gender": "Female",
            "substitutions": s, "deletions": d, "insertions": i, "reference_words": words,
            "silent": False, "over_app_limit": over, "seconds": 0.1,
        }  # fmt: skip

    rows = [
        clip("a", "s1", "yoruba", 1, 0, 0, 10, False),
        clip("b", "s2", "yoruba", 0, 1, 0, 10, False),
        clip("long", "s3", "kanuri", 2, 3, 5, 4, True),
    ]
    summary = measure_wer.summarise(rows, "abc123")
    assert summary["over_app_limit"] == 1
    assert summary["over_app_limit_words"] == 4
    without = summary["overall_without_over_app_limit"]
    assert (without["clips"], without["reference_words"], without["errors"]) == (2, 20, 2)
    assert (without["substitutions"], without["deletions"], without["insertions"]) == (1, 1, 0)
    assert without["word_error_rate"] == 0.1
    assert summary["overall"]["errors"] == 12
    # One speaker in the group: no interval, and the rate is still given.
    assert summary["by_accent"]["kanuri"]["interval_95"] == []
    assert summary["by_accent"]["kanuri"]["word_error_rate"] == 2.5
    # The rate without the long clip rests on two speakers, so it has an interval.
    assert len(without["interval_95"]) == 2
    measure_wer.show(summary)
