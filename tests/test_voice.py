"""Speech to text and text to speech, with ffmpeg, whisper-cli and Piper stood in for.

One test runs the real tools: Piper speaks a sentence and whisper reads it back. It is
marked `voice` and is left out of every run unless asked for with `CHIHOZHWA_VOICE_TESTS=1`
(see `conftest.py`): the models are large, and the machine may be running something whose
timings it would disturb. Asked for, it is skipped where a tool or a model file is missing.
It calls no chat model.

The tests at the end are of `scripts/fetch_voice_models.py`, with the host stood in for,
and of `scripts/measure_voice.py` with no tool of voice run.
"""

import datetime as dt
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from chihozhwagroup import voice
from chihozhwagroup.voice import Failed, NotSetUp, TooLarge, Unreadable, Voice

WEBM = b"\x1a\x45\xdf\xa3" + b"a recording"


def wav_bytes(seconds: float, loudest: int = 8000, rate: int = voice.SAMPLE_RATE) -> bytes:
    """A mono 16-bit WAV of a tone whose loudest sample is `loudest`."""
    samples = loudest * np.sin(np.arange(int(seconds * rate)) * 0.2)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


class Tools:
    """Stands in for ffmpeg and whisper-cli. ffmpeg writes a WAV where it was told to;
    whisper prints `text`. A tool named in `fails` ends with an error and one named in
    `slow` runs out of time, having printed something."""

    def __init__(
        self,
        text: str = "\n Hello there.\n",
        seconds: float = 2.0,
        loudest: int = 8000,
        fails: str | None = None,
        slow: str | None = None,
    ) -> None:
        self.text, self.seconds, self.loudest = text, seconds, loudest
        self.fails, self.slow = fails, slow
        self.calls: list[tuple[list[str], dict]] = []
        self.recordings: list[bytes] = []
        self.folders: list[Path] = []

    def ran(self) -> list[str]:
        return [arguments[0] for arguments, _ in self.calls]

    def __call__(self, arguments: list[str], **options) -> subprocess.CompletedProcess[bytes]:
        self.calls.append((arguments, options))
        tool = arguments[0]
        if tool == voice.FFMPEG:
            source, to = Path(arguments[arguments.index("-i") + 1]), Path(arguments[-1])
            self.folders.append(to.parent)
            self.recordings.append(source.read_bytes())
        if tool == self.slow:
            raise subprocess.TimeoutExpired(arguments, options["timeout"], output=b"secret words")
        if tool == self.fails:
            return subprocess.CompletedProcess(arguments, 1, b"")
        if tool == voice.FFMPEG:
            to.write_bytes(wav_bytes(self.seconds, self.loudest))
            return subprocess.CompletedProcess(arguments, 0, b"")
        return subprocess.CompletedProcess(arguments, 0, self.text.encode())


class Piper:
    """Stands in for a loaded Piper voice: half a second of sound for any text."""

    def __init__(self) -> None:
        self.said: list[str] = []

    def synthesize_wav(self, text: str, writer: wave.Wave_write) -> None:
        self.said.append(text)
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(22050)
        writer.writeframes(b"\x01\x00" * 11025)


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that temporary folders are made in, so a test can see what is left."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


@pytest.fixture
def set_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Both tools, the Piper package and the three model files, all there in name."""
    model, piper_voice = tmp_path / "ggml-small.bin", tmp_path / "alba.onnx"
    for file in (model, piper_voice, tmp_path / "alba.onnx.json"):
        file.write_bytes(b"x")
    monkeypatch.setattr(voice, "on_path", lambda tool: True)
    monkeypatch.setattr(voice, "installed", lambda package: True)
    return model, piper_voice


def test_a_recording_is_converted_then_read_and_the_marks_are_taken_out(set_up, scratch):
    model, piper_voice = set_up
    tools = Tools(text="\n [BLANK_AUDIO] My broadband   is down.\n (music)\n", seconds=2.5)
    heard = Voice(model, piper_voice, run=tools).transcribe(WEBM, "audio/webm;codecs=opus")
    assert heard["text"] == "My broadband is down."
    assert heard["audio_seconds"] == 2.5 and heard["seconds"] >= 0
    (ffmpeg, ffmpeg_options), (whisper, whisper_options) = tools.calls
    folder = tools.folders[0]
    assert ffmpeg == [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-protocol_whitelist", "file", "-f", "matroska", "-i", str(folder / "recording"),
        "-map", "0:a:0", "-t", "31",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", "-y",
        str(folder / "speech.wav"),
    ]  # fmt: skip
    assert whisper == [
        "whisper-cli", "-m", str(model), "-f", str(folder / "speech.wav"), "-l", "en", "-nt", "-np"
    ]  # fmt: skip
    assert tools.recordings == [WEBM]
    # No shell, a time limit, nothing to read from, and what the tools say of errors dropped.
    for options, limit in ((ffmpeg_options, 20), (whisper_options, 90)):
        assert options == {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "timeout": limit,
            "check": False,
        }


@pytest.mark.parametrize(
    ("tools", "error"),
    [
        (Tools(), None),
        (Tools(fails="ffmpeg"), Unreadable),
        (Tools(fails="whisper-cli"), Failed),
        (Tools(slow="ffmpeg"), Failed),
        (Tools(slow="whisper-cli"), Failed),
        (Tools(seconds=31), TooLarge),
    ],
    ids=["success", "ffmpeg error", "whisper error", "ffmpeg timeout", "whisper timeout", "long"],
)
def test_the_temporary_folder_is_gone_however_a_transcription_ends(set_up, scratch, tools, error):
    speech = Voice(*set_up, run=tools)
    if error is None:
        speech.transcribe(WEBM, "audio/webm")
    else:
        with pytest.raises(error):
            speech.transcribe(WEBM, "audio/webm")
    # The recording was in a folder of its own while the tools ran, and nothing is left.
    (folder,) = tools.folders
    assert folder.parent == scratch and folder.name.startswith("voice-")
    assert list(scratch.iterdir()) == []
    # The next recording is not kept waiting by the one that failed.
    assert not speech.listening.locked()


def test_a_timeout_or_an_error_never_carries_what_was_said(set_up, scratch):
    with pytest.raises(Failed) as caught:
        Voice(*set_up, run=Tools(slow="whisper-cli")).transcribe(WEBM, "audio/webm")
    error = caught.value
    assert error.code == "voice_timed_out" and "secret" not in str(error)
    # The timeout itself holds what whisper had printed, so it is not chained to the error.
    assert error.__cause__ is None and error.__suppress_context__


def test_a_recording_over_the_size_limit_is_refused_before_any_tool_runs(set_up, scratch):
    tools = Tools()
    speech = Voice(*set_up, run=tools)
    with pytest.raises(TooLarge) as caught:
        speech.transcribe(WEBM + b"x" * voice.MAX_AUDIO_BYTES, "audio/webm")
    assert caught.value.code == "audio_too_large" and tools.calls == []
    assert voice.MAX_AUDIO_BYTES == 5 * 1024 * 1024
    # One that is exactly at the limit is read.
    at_limit = WEBM + b"x" * (voice.MAX_AUDIO_BYTES - len(WEBM))
    assert speech.transcribe(at_limit, "audio/webm")["text"] == "Hello there."


def test_a_recording_over_thirty_seconds_is_refused_and_whisper_is_not_run(set_up, scratch):
    exactly, over = Tools(seconds=30), Tools(seconds=30.5)
    assert Voice(*set_up, run=exactly).transcribe(WEBM, "audio/webm")["audio_seconds"] == 30
    with pytest.raises(TooLarge) as caught:
        Voice(*set_up, run=over).transcribe(WEBM, "audio/webm")
    assert caught.value.code == "audio_too_long" and over.ran() == ["ffmpeg"]
    assert voice.MAX_AUDIO_SECONDS == 30


@pytest.mark.parametrize(
    ("audio", "content_type", "code"),
    [
        (WEBM, "text/plain", "not_audio"),
        (WEBM, "", "not_audio"),
        (b"", "audio/webm", "audio_unreadable"),
        (b"#EXTM3U\nfile:///etc/hosts\n", "audio/webm", "audio_unreadable"),
    ],
)
def test_what_is_not_a_sound_recording_is_refused_before_any_tool_runs(
    set_up, scratch, audio, content_type, code
):
    tools = Tools()
    with pytest.raises(Unreadable) as caught:
        Voice(*set_up, run=tools).transcribe(audio, content_type)
    assert caught.value.code == code and tools.calls == []


def test_a_recording_ffmpeg_cannot_read_is_unreadable(set_up, scratch):
    tools = Tools(fails="ffmpeg")
    with pytest.raises(Unreadable) as caught:
        Voice(*set_up, run=tools).transcribe(WEBM, "audio/webm")
    assert caught.value.code == "audio_unreadable" and tools.ran() == ["ffmpeg"]


@pytest.mark.parametrize(
    ("first_bytes", "content_type", "reader"),
    [
        (b"\x1a\x45\xdf\xa3....", "audio/webm;codecs=opus", "matroska"),
        (b"\x1a\x45\xdf\xa3....", "video/webm", "matroska"),
        (b"OggS\x00\x02..", "audio/ogg; codecs=opus", "ogg"),
        (b"OggS\x00\x02..", "application/ogg", "ogg"),
        (b"\x00\x00\x00\x1cftypisom", "audio/mp4", "mov"),
        (b"\x00\x00\x00\x1cftypM4A ", "AUDIO/X-M4A", "mov"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav", "wav"),
        # The container is read from the recording, whatever kind of sound it is called.
        (b"OggS\x00\x02..", "audio/webm", "ogg"),
    ],
)
def test_ffmpeg_is_held_to_the_container_the_first_bytes_show(
    set_up, scratch, first_bytes, content_type, reader
):
    tools = Tools()
    Voice(*set_up, run=tools).transcribe(first_bytes, content_type)
    ffmpeg = tools.calls[0][0]
    assert ffmpeg[ffmpeg.index("-f") + 1] == reader
    assert ffmpeg.index("-f") < ffmpeg.index("-i")
    assert ffmpeg[ffmpeg.index("-protocol_whitelist") + 1] == "file"


@pytest.mark.parametrize("loudest", [0, 300])
def test_silence_is_answered_with_no_text_and_whisper_is_not_run(set_up, scratch, loudest):
    tools = Tools(text=" you\n", loudest=loudest)
    heard = Voice(*set_up, run=tools).transcribe(WEBM, "audio/webm")
    assert heard["text"] == "" and heard["audio_seconds"] == 2.0
    assert tools.ran() == ["ffmpeg"]


def test_a_recording_with_nothing_in_it_is_silence(set_up, scratch):
    tools = Tools(seconds=0)
    assert Voice(*set_up, run=tools).transcribe(WEBM, "audio/webm")["text"] == ""


def test_a_quiet_voice_is_still_read(set_up, scratch):
    tools = Tools(loudest=400)
    assert Voice(*set_up, run=tools).transcribe(WEBM, "audio/webm")["text"] == "Hello there."


@pytest.mark.parametrize(
    ("printed", "text"),
    [
        ("\n [BLANK_AUDIO]\n", ""),
        (" (music)\n [ Silence ]\n", ""),
        (" ♪ La la ♪\n", "La la"),
        (
            " [MUSIC PLAYING] Is there an outage (coughs) in Leeds?\n",
            "Is there an outage in Leeds?",
        ),
        ("\n  Two\n lines.  \n", "Two lines."),
        ("", ""),
    ],
)
def test_marks_for_what_is_not_speech_are_removed_and_spaces_tidied(printed, text):
    assert voice.clean(printed) == text


def test_one_recording_is_transcribed_at_a_time(set_up, scratch):
    running, most = 0, 0
    count = threading.Lock()
    tools = Tools()

    def slow(arguments: list[str], **options) -> subprocess.CompletedProcess[bytes]:
        nonlocal running, most
        with count:
            running += 1
            most = max(most, running)
        time.sleep(0.02)
        with count:
            running -= 1
        return tools(arguments, **options)

    speech = Voice(*set_up, run=slow)
    threads = [
        threading.Thread(target=speech.transcribe, args=(WEBM, "audio/webm")) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == 1 and len(tools.calls) == 8


def test_a_recording_that_waits_too_long_for_its_turn_is_refused(set_up, scratch, monkeypatch):
    monkeypatch.setattr(voice, "WAIT_S", 0.01)
    tools = Tools()
    speech = Voice(*set_up, run=tools)
    with speech.listening, pytest.raises(Failed) as caught:
        speech.transcribe(WEBM, "audio/webm")
    assert caught.value.code == "voice_busy" and tools.calls == []
    assert speech.transcribe(WEBM, "audio/webm")["text"] == "Hello there."


@pytest.mark.parametrize(
    ("gone", "speech_to_text", "text_to_speech"),
    [
        (None, True, True),
        ("ffmpeg", False, True),
        ("whisper-cli", False, True),
        ("ggml-small.bin", False, True),
        ("piper", True, False),
        ("alba.onnx", True, False),
        ("alba.onnx.json", True, False),
    ],
)
def test_availability_names_each_piece_that_is_missing(
    set_up, monkeypatch, gone, speech_to_text, text_to_speech
):
    model, piper_voice = set_up
    monkeypatch.setattr(voice, "on_path", lambda tool: tool != gone)
    monkeypatch.setattr(voice, "installed", lambda package: package != gone)
    if gone and (model.parent / gone).exists():
        (model.parent / gone).unlink()
    # Nothing is loaded to find out.
    monkeypatch.setattr(voice, "load_piper", lambda model: pytest.fail("loaded"))
    found = Voice(model, piper_voice, run=lambda *a, **k: pytest.fail("ran")).availability()
    assert found["speech_to_text"] is speech_to_text
    assert found["text_to_speech"] is text_to_speech
    (named,) = found["missing"] if gone else [None]
    assert gone is None and found["missing"] == [] or gone in named


def test_with_a_piece_missing_nothing_is_transcribed_or_spoken(tmp_path, monkeypatch, scratch):
    tools = Tools()
    monkeypatch.setattr(voice, "load_piper", lambda model: pytest.fail("loaded"))
    speech = Voice(tmp_path / "no-model.bin", tmp_path / "no-voice.onnx", run=tools)
    found = speech.availability()
    assert not found["speech_to_text"] and not found["text_to_speech"]
    with pytest.raises(NotSetUp):
        speech.transcribe(WEBM, "audio/webm")
    with pytest.raises(NotSetUp):
        speech.speak("Hello.")
    assert tools.calls == []


def test_a_tool_that_has_gone_since_it_was_looked_for_is_not_set_up(set_up, scratch):
    def gone(arguments: list[str], **options) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError(arguments[0])

    with pytest.raises(NotSetUp):
        Voice(*set_up, run=gone).transcribe(WEBM, "audio/webm")
    assert list(scratch.iterdir()) == []


def test_a_text_is_spoken_as_a_wav_by_a_voice_loaded_once(set_up, monkeypatch):
    model, piper_voice = set_up
    piper, loaded = Piper(), []

    def load(path: Path) -> Piper:
        loaded.append(path)
        return piper

    monkeypatch.setattr(voice, "load_piper", load)
    speech = Voice(model, piper_voice)
    assert loaded == []
    first = speech.speak("  Your bill is\n£20.00.  ")
    speech.speak("Anything else?")
    assert loaded == [piper_voice]
    assert piper.said == ["Your bill is £20.00.", "Anything else?"]
    with wave.open(io.BytesIO(first), "rb") as reader:
        assert reader.getframerate() == 22050 and reader.getnframes() == 11025


def test_a_text_that_is_empty_or_too_long_is_not_spoken(set_up, monkeypatch):
    piper = Piper()
    monkeypatch.setattr(voice, "load_piper", lambda model: piper)
    speech = Voice(*set_up)
    for text, code in ((" \n ", "no_text"), ("... !", "no_text"), ("a" * 601, "text_too_long")):
        with pytest.raises(Unreadable) as caught:
            speech.speak(text)
        assert caught.value.code == code
    assert piper.said == [] and voice.MAX_SPEAK_CHARACTERS == 600
    speech.speak("a" * 600)
    assert len(piper.said) == 1


def test_a_voice_that_fails_gives_an_error_that_does_not_hold_the_text(set_up, monkeypatch):
    class Broken:
        def synthesize_wav(self, text: str, writer: wave.Wave_write) -> None:
            raise RuntimeError(f"cannot say: {text}")

    monkeypatch.setattr(voice, "load_piper", lambda model: Broken())
    speech = Voice(*set_up)
    with pytest.raises(Failed) as caught:
        speech.speak("my secret words")
    assert "secret" not in str(caught.value) and caught.value.__cause__ is None
    assert caught.value.__suppress_context__ and not speech.speaking.locked()


# The real tools run only when asked for: `conftest.py` leaves this test out otherwise.
@pytest.mark.voice
def test_what_piper_says_whisper_reads_back(scratch):
    """The real tools end to end, on a voice that is not a person's: a check that the
    pieces fit, not a measure of how well speech is recognised."""
    import jiwer

    from chihozhwagroup import config

    try:
        models = config.data_dir() / "models"
    except SystemExit as stopped:
        pytest.skip(str(stopped))
    speech = Voice(
        models / "whisper" / "ggml-small.bin", models / "piper" / "en_GB-alba-medium.onnx"
    )
    missing = speech.availability()["missing"]
    if missing:
        pytest.skip(f"Voice is not set up. Missing: {', '.join(missing)}.")
    said = "My broadband has been down since this morning. Can you check for an outage?"
    spoken = speech.speak(said)
    with wave.open(io.BytesIO(spoken), "rb") as reader:
        seconds = reader.getnframes() / reader.getframerate()
    heard = speech.transcribe(spoken, "audio/wav")
    assert abs(heard["audio_seconds"] - seconds) < 0.1
    tidy = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
        ]
    )
    assert jiwer.wer(tidy(said), tidy(heard["text"])) < 0.3
    # Silence comes back as no text, and nothing of either recording is left behind.
    assert speech.transcribe(wav_bytes(1.0, loudest=0), "audio/wav")["text"] == ""
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("asked", ["", "1"])
def test_the_real_tools_are_left_out_of_a_run_unless_asked_for(asked):
    """Only collected, in a run of its own: nothing is run, whatever is asked for."""
    environment = {**os.environ, "CHIHOZHWA_VOICE_TESTS": asked}
    real = "tests/test_voice.py::test_what_piper_says_whisper_reads_back"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "not live", real],
        cwd=Path(__file__).parent.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    listed = [line for line in done.stdout.splitlines() if line.startswith(real)]
    if asked:
        assert done.returncode == 0 and listed == [real]
    else:
        # pytest's code when every test it found was left out.
        assert done.returncode == pytest.ExitCode.NO_TESTS_COLLECTED and listed == []
        assert "1 deselected" in done.stdout


# Fetching the model files


class Host:
    """Stands in for the model host: files by path, a sha256 for the large ones on a
    redirect as the real host gives it, and `Range` honoured."""

    def __init__(self, files: dict[str, bytes], large: tuple[str, ...] = (), lie: bool = False):
        self.files, self.large, self.lie = files, large, lie
        self.asked: list[tuple[str, str | None, str | None]] = []
        self.cut_after: int | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.asked.append((path, request.headers.get("range"), request.headers.get("user-agent")))
        if path.startswith("/cdn/"):
            content = self.files[path.removeprefix("/cdn/")]
            start = int((request.headers.get("range") or "bytes=0-")[6:-1])
            if start >= len(content):
                return httpx.Response(416)
            if self.cut_after is not None:
                cut, self.cut_after = self.cut_after, None
                return httpx.Response(200, stream=Cut(content[:cut]))
            return httpx.Response(206 if start else 200, content=content[start:])
        name = path.split("/resolve/rev1/")[1]
        if name not in self.files:
            return httpx.Response(404)
        if name in self.large:
            digest = hashlib.sha256(b"other" if self.lie else self.files[name]).hexdigest()
            headers = {"location": f"/cdn/{name}", "x-linked-etag": f'"{digest}"'}
            return httpx.Response(302, headers=headers)
        return httpx.Response(200, content=self.files[name])


class Cut(httpx.SyncByteStream):
    """A body that breaks off after its first bytes, as a dropped connection does."""

    def __init__(self, first: bytes) -> None:
        self.first = first

    def __iter__(self):
        yield self.first
        raise httpx.ReadError("the connection dropped")


README = b"---\nlicense: mit\nlanguage:\n- en\n---\n\nVoices.\n"
CARD = (
    b"# Model card\n\n* Language: en_GB\n\n## Dataset\n\n* URL: https://example.org/data\n"
    b"* License: https://example.org/by/4.0/\n\n## Training\n\nFrom a base model.\n"
)


def fetching(tmp_path: Path, host: Host):
    import fetch_voice_models as fetcher

    source = fetcher.Source(
        folder="piper",
        repository="someone/voices",
        revision="rev1",
        files={"voice.onnx": "en/voice.onnx", "MODEL_CARD": "en/MODEL_CARD"},
        card="MODEL_CARD",
    )
    client = httpx.Client(
        transport=httpx.MockTransport(host),
        follow_redirects=True,
        headers={"User-Agent": fetcher.CLIENT},
    )

    def fetch(revision: str = "rev1") -> str:
        return fetcher.fetch(source, revision, tmp_path / "models", client, dt.date(2026, 12, 15))

    return fetch


def test_the_model_files_are_fetched_with_a_note_of_where_they_are_from(tmp_path):
    weights = b"weights " * 1000
    host = Host(
        {"en/voice.onnx": weights, "en/MODEL_CARD": CARD, "README.md": README}, ("en/voice.onnx",)
    )
    fetch = fetching(tmp_path, host)
    note = fetch()
    out = tmp_path / "models" / "piper"
    assert (out / "voice.onnx").read_bytes() == weights and (
        out / "MODEL_CARD"
    ).read_bytes() == CARD
    assert (out / "SOURCE").read_text() == note
    assert note.splitlines() == [
        "repository: someone/voices",
        "revision: rev1",
        "fetched: 2026-12-15",
        f"voice.onnx: en/voice.onnx sha256 {hashlib.sha256(weights).hexdigest()}",
        f"MODEL_CARD: en/MODEL_CARD sha256 {hashlib.sha256(CARD).hexdigest()}",
        "licence, as the repository's README.md states it: license: mit",
        (
            "training data, as MODEL_CARD states it: * URL: https://example.org/data; "
            "* License: https://example.org/by/4.0/"
        ),
    ]
    assert sorted(path.name for path in out.iterdir()) == ["MODEL_CARD", "SOURCE", "voice.onnx"]
    assert not (tmp_path / "models" / "piper.part").exists()
    # The host is told a plain name for the program and nothing else about who asks.
    assert {agent for _, _, agent in host.asked} == {"model-fetch"}
    # A folder that is there is not written over.
    with pytest.raises(SystemExit, match="already there"):
        fetch()


def test_a_fetch_that_was_cut_off_goes_on_from_the_bytes_it_has(tmp_path):
    weights = bytes(range(256)) * 40
    host = Host(
        {"en/voice.onnx": weights, "en/MODEL_CARD": CARD, "README.md": README}, ("en/voice.onnx",)
    )
    fetch = fetching(tmp_path, host)
    host.cut_after = 3000
    with pytest.raises(httpx.ReadError):
        fetch()
    part = tmp_path / "models" / "piper.part"
    assert (part / "voice.onnx.part").read_bytes() == weights[:3000]
    assert not (tmp_path / "models" / "piper").exists()
    host.asked.clear()
    note = fetch()
    assert ("/cdn/en/voice.onnx", "bytes=3000-", "model-fetch") in host.asked
    assert (tmp_path / "models" / "piper" / "voice.onnx").read_bytes() == weights
    assert f"sha256 {hashlib.sha256(weights).hexdigest()}" in note and not part.exists()


def test_a_fetch_cut_off_is_not_gone_on_with_from_another_revision(tmp_path):
    weights = bytes(range(256)) * 40
    host = Host(
        {"en/voice.onnx": weights, "en/MODEL_CARD": CARD, "README.md": README}, ("en/voice.onnx",)
    )
    fetch = fetching(tmp_path, host)
    host.cut_after = 3000
    with pytest.raises(httpx.ReadError):
        fetch()
    part = tmp_path / "models" / "piper.part"
    assert (part / "REVISION").read_text() == "rev1\n"
    # Another revision stops before anything is asked for or changed.
    host.asked.clear()
    with pytest.raises(SystemExit, match="from revision rev1, not rev2"):
        fetch("rev2")
    assert host.asked == [] and (part / "voice.onnx.part").read_bytes() == weights[:3000]
    # So does a folder with no record of its revision, as an older run left it.
    (part / "REVISION").unlink()
    with pytest.raises(SystemExit, match="not recorded, not rev1"):
        fetch()
    assert host.asked == []
    # The revision it was filled from finishes it, and the record is not kept with the files.
    (part / "REVISION").write_text("rev1\n")
    fetch()
    out = tmp_path / "models" / "piper"
    assert sorted(path.name for path in out.iterdir()) == ["MODEL_CARD", "SOURCE", "voice.onnx"]
    assert (out / "voice.onnx").read_bytes() == weights


def test_a_file_that_does_not_come_to_the_hosts_hash_is_not_kept(tmp_path):
    files = {"en/voice.onnx": b"weights", "en/MODEL_CARD": CARD, "README.md": README}
    fetch = fetching(tmp_path, Host(files, ("en/voice.onnx",), lie=True))
    with pytest.raises(SystemExit, match="the host says"):
        fetch()
    assert not (tmp_path / "models" / "piper").exists()
    part = tmp_path / "models" / "piper.part"
    assert list(part.iterdir()) == [part / "REVISION"]
    # A file the host does not have stops the fetch with no folder made.
    missing = fetching(tmp_path, Host({"en/voice.onnx": b"weights", "README.md": README}))
    with pytest.raises(SystemExit, match="gave 404"):
        missing()
    assert not (tmp_path / "models" / "piper").exists()


def test_the_licence_lines_are_copied_from_what_was_fetched():
    import fetch_voice_models as fetcher

    assert fetcher.licence_line(README.decode()) == "license: mit"
    assert fetcher.licence_line("# No block\nlicense: mit\n") == "no license line in README.md"
    assert fetcher.card_lines(CARD.decode()) == [
        "* URL: https://example.org/data",
        "* License: https://example.org/by/4.0/",
    ]
    assert fetcher.card_lines("# A card with no such heading\n") == []


# Measuring the voice tools, with none of them run


@pytest.mark.parametrize("at", ["1920455-changed", None])
def test_readings_are_written_only_from_a_commit_with_nothing_changed(tmp_path, monkeypatch, at):
    import measure_voice

    monkeypatch.setattr(measure_voice.provenance, "commit", lambda: at)
    monkeypatch.setattr(voice, "Voice", lambda *a, **k: pytest.fail("measured"))
    out = tmp_path / "voice.json"
    arguments = ["--whisper-model", str(tmp_path / "m.bin"), "--piper-voice", str(tmp_path / "v")]
    monkeypatch.setattr(sys, "argv", ["measure_voice.py", *arguments, "--out", str(out)])
    with pytest.raises(SystemExit, match="not at a commit with nothing changed"):
        measure_voice.main()
    assert not out.exists()


needs_time = pytest.mark.skipif(
    sys.platform != "darwin" or not Path("/usr/bin/time").exists(),
    reason="whisper-cli's memory is read by /usr/bin/time -l on macOS only",
)


@needs_time
def test_the_memory_of_the_tool_under_time_is_read(monkeypatch):
    import measure_voice

    # Python stands in for whisper-cli.
    monkeypatch.setattr(voice, "WHISPER_CLI", sys.executable)
    timed = measure_voice.Timed()
    done = timed(
        [sys.executable, "-c", "print('heard')"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=20,
        check=False,
    )
    assert done.returncode == 0 and done.stdout.strip() == b"heard"
    assert timed.memory["peak_resident_bytes"] > 0


@needs_time
def test_a_tool_under_time_that_runs_too_long_is_stopped_with_time(tmp_path, monkeypatch):
    import measure_voice

    monkeypatch.setattr(voice, "WHISPER_CLI", sys.executable)
    pid_file = tmp_path / "pid"
    sleeper = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        measure_voice.Timed()(
            [sys.executable, "-c", sleeper],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    assert time.monotonic() - started < 20
    # The tool itself, not only `time`, is gone.
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        pytest.fail("the tool was left running")


class Process:
    """Stands in for a whisper-server process: running until told to stop or `die`."""

    def __init__(self, arguments: list[str], **options) -> None:
        self.arguments, self.options = arguments, options
        self.code: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.code

    def die(self) -> None:
        self.code = 1

    def terminate(self) -> None:
        self.terminated = True
        self.code = 0

    def wait(self, timeout: float | None = None) -> int:
        return self.code or 0

    def kill(self) -> None:
        self.code = -9


class Engine:
    """A WhisperServer over stand-ins for the process and its HTTP. `answers` are given in
    turn to the inference requests: text, an exception to raise, or a status code."""

    def __init__(self, answers: list, healthy: bool = True, idle_s: float = 60) -> None:
        self.answers, self.healthy = list(answers), healthy
        self.processes: list[Process] = []
        self.requests: list[httpx.Request] = []
        self.server = voice.WhisperServer(
            Path("/models/ggml-small.bin"),
            idle_s=idle_s,
            popen=self.popen,
            transport=httpx.MockTransport(self.answer),
            port=lambda: 40000 + len(self.processes),
            ready_timeout_s=1,
        )

    def popen(self, arguments: list[str], **options) -> Process:
        self.processes.append(Process(arguments, **options))
        return self.processes[-1]

    def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            if not self.healthy:
                raise httpx.ConnectError("still loading")
            return httpx.Response(200, json={"status": "ok"})
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, text="error")
        return httpx.Response(200, json={"text": answer})


def test_the_engine_is_started_once_on_loopback_and_reads_each_wav(tmp_path: Path):
    wav = tmp_path / "speech.wav"
    wav.write_bytes(wav_bytes(1.0))
    engine = Engine([" Hello there.\n", " Again."])
    assert engine.server.read(wav) == " Hello there.\n"
    assert engine.server.read(wav) == " Again."
    (process,) = engine.processes
    assert process.arguments == [
        "whisper-server", "-m", "/models/ggml-small.bin", "-l", "en", "-nt",
        "--host", "127.0.0.1", "--port", "40000",
    ]  # fmt: skip
    # Its own output goes nowhere, so nothing it prints of a recording is kept.
    assert process.options["stdout"] == process.options["stderr"] == subprocess.DEVNULL
    request = engine.requests[0]
    assert request.url == "http://127.0.0.1:40000/inference"
    body = request.read()
    assert b'name="file"; filename="speech.wav"' in body and wav.read_bytes() in body
    assert b'name="response_format"\r\n\r\njson' in body
    engine.server.stop()
    assert process.terminated and not engine.server.running()


def test_a_dead_engine_is_started_again_once_then_the_recording_fails(tmp_path: Path):
    wav = tmp_path / "speech.wav"
    wav.write_bytes(wav_bytes(1.0))
    engine = Engine(["First."])
    assert engine.server.read(wav) == "First."
    engine.processes[0].die()
    engine.answers = ["After a restart."]
    assert engine.server.read(wav) == "After a restart."
    assert len(engine.processes) == 2
    # Lost mid-request twice: started again once, then the same failure as before.
    engine.answers = [httpx.ConnectError("gone"), httpx.ConnectError("gone")]
    with pytest.raises(Failed) as failed:
        engine.server.read(wav)
    assert failed.value.code == "voice_failed"
    assert len(engine.processes) == 3
    engine.server.stop()


def test_an_engine_that_errs_or_runs_out_of_time_fails_with_a_fixed_message(tmp_path: Path):
    wav = tmp_path / "speech.wav"
    wav.write_bytes(wav_bytes(1.0))
    engine = Engine([500, httpx.ReadTimeout("slow")])
    with pytest.raises(Failed) as failed:
        engine.server.read(wav)
    assert failed.value.code == "voice_failed"
    with pytest.raises(Failed) as late:
        engine.server.read(wav)
    assert late.value.code == "voice_timed_out"
    assert len(engine.processes) == 1
    engine.server.stop()


def test_an_engine_that_never_answers_is_stopped_and_not_left_running():
    engine = Engine([], healthy=False)
    with pytest.raises(Failed) as failed:
        engine.server.start()
    assert failed.value.code == "voice_timed_out"
    assert engine.processes[0].terminated and not engine.server.running()


def test_the_engine_is_stopped_after_a_while_with_nothing_heard(tmp_path: Path):
    wav = tmp_path / "speech.wav"
    wav.write_bytes(wav_bytes(1.0))
    engine = Engine(["Hello."], idle_s=0.2)
    engine.server.read(wav)
    assert engine.server.running()
    deadline = time.monotonic() + 5
    while engine.server.running() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not engine.server.running() and engine.processes[0].terminated
    # Starting it again makes one new process, never two at once.
    threads = [threading.Thread(target=engine.server.start) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(engine.processes) == 2
    engine.server.stop()


def test_a_voice_with_an_engine_posts_the_wav_and_keeps_its_checks(set_up, scratch):
    model, piper_voice = set_up
    tools = Tools(text="never read")
    engine = Engine(["\n [BLANK_AUDIO] My broadband   is down.\n"])
    speech = Voice(model, piper_voice, run=tools, server=engine.server)
    heard = speech.transcribe(WEBM, "audio/webm;codecs=opus")
    assert heard["text"] == "My broadband is down."
    # ffmpeg converts, the engine reads: whisper-cli is not run.
    assert tools.ran() == [voice.FFMPEG]
    assert list(scratch.iterdir()) == []
    # Silence is still answered without asking the engine.
    quiet = Voice(model, piper_voice, run=Tools(loudest=10), server=engine.server)
    assert quiet.transcribe(WEBM, "audio/webm")["text"] == ""
    assert len(engine.requests) == 1
    assert speech.engine == voice.WHISPER_SERVER
    assert speech.warm() is True
    speech.close()
    assert not engine.server.running()


def test_warming_a_voice_that_cannot_listen_starts_nothing(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(voice, "on_path", lambda tool: False)
    engine = Engine([])
    speech = Voice(tmp_path / "missing.bin", tmp_path / "voice.onnx", server=engine.server)
    assert speech.warm() is False and engine.processes == []
    assert Voice(tmp_path / "m", tmp_path / "v").warm() is False


def test_the_engine_version_is_read_from_where_it_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # whisper-server has no version option; its first line of output is a log line.
    program = tmp_path / "Cellar" / "whisper.cpp" / "1.9.5" / "bin" / "whisper-server"
    program.parent.mkdir(parents=True)
    program.write_text("")
    link = tmp_path / "whisper-server"
    link.symlink_to(program)
    monkeypatch.setattr(voice.shutil, "which", lambda tool: str(link))
    assert voice.engine_version() == "whisper.cpp 1.9.5"
    monkeypatch.setattr(voice.shutil, "which", lambda tool: str(tmp_path / "elsewhere"))
    assert voice.engine_version() is None
    monkeypatch.setattr(voice.shutil, "which", lambda tool: None)
    assert voice.engine_version() is None
