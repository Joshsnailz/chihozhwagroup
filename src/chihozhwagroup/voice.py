"""Speech to text and text to speech on the support app's text chat.

This is not the design's voice channel (Silero voice activity detection, barge-in, the
reply streamed into speech, scored on word error rate and time to first audio), none of
which is built.

There is no web code here: `server.py` puts its voice routes over a `Voice`.

- `Voice.transcribe` takes a browser's recording (WebM or Ogg with Opus, MP4, WAV). `ffmpeg`
  turns it into 16 kHz mono WAV in a temporary folder, and `whisper-cli` (whisper.cpp)
  reads that with the model file, as English. The text comes back with whisper's marks
  for what is not speech (`[BLANK_AUDIO]`, `(music)`) taken out. An empty text is the
  answer for silence.
- `Voice.speak` gives a WAV of a short text, spoken by a Piper voice through its Python
  package on `onnxruntime`. The voice is loaded at the first call and kept.
- `Voice.availability` says which of the two can work and what is missing, by looking for
  the tools and the files. It loads nothing.

Nothing a customer says is kept. The recording and the WAV made from it exist only in a
temporary folder that is removed before `transcribe` returns, whether it worked, failed or
ran out of time. Neither the audio, the transcript nor a text to speak is logged, here or
by the tools, and the errors raised here carry fixed messages, never what was said.

Limits: a recording of at most 30 seconds and 5 MB, a text to speak of at most 600
characters. Each tool is run with a time limit, without a shell, its arguments as a list.
One recording is transcribed at a time and one text spoken at a time: the machine also
runs the chat model. A request that has waited `WAIT_S` for its turn is refused.

The container is read from the recording's first bytes and `ffmpeg` is held to that one
reader and to local files. Left to choose, it would also read a playlist, which can name
other files and addresses to open.

whisper-cli's own voice activity detection is not used: in whisper.cpp 1.9.5 `--vad` needs
a second model file (`--vad-model`) and stops without one. Until the design's voice
activity detection is built, a recording whose
loudest sample is under `SILENT_BELOW` of full scale is answered as silence without being
read, because the small model writes "you" for a recording with nothing in it. That level
is from a few readings on generated noise, not from microphones.
"""

import importlib.util
import io
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

MAX_AUDIO_SECONDS = 30
MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_SPEAK_CHARACTERS = 600
FFMPEG, WHISPER_CLI = "ffmpeg", "whisper-cli"
FFMPEG_TIMEOUT_S, WHISPER_TIMEOUT_S = 20, 90
# How long a recording or a text waits for the one before it.
WAIT_S = 30
SAMPLE_RATE = 16000
# The loudest sample of a recording, as a share of full scale, under which it is silence.
SILENT_BELOW = 0.01
# What a browser may call a recording: sound, or one of the containers sound is recorded
# in under a name that is not `audio/`.
OTHER_AUDIO_TYPES = ("video/webm", "video/mp4", "application/ogg")
# Whisper's marks for what is not speech, in square or round brackets, and its music notes.
MARKS = re.compile(r"\[[^\]]*\]|\([^)]*\)|[♪♫]")

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]


class VoiceError(Exception):
    """Why a recording was not transcribed or a text not spoken: a code and a sentence for
    the app's answer. Neither ever holds what was said."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


class TooLarge(VoiceError):
    """The recording is over the limit in bytes or in seconds."""


class Unreadable(VoiceError):
    """The recording is not sound that can be read, or the text cannot be spoken as given."""


class NotSetUp(VoiceError):
    """A tool or a model file is missing."""


class Failed(VoiceError):
    """A tool stopped with an error or ran out of time, or the wait for a turn was too long."""


class Busy(Failed):
    """Every voice slot is taken: the request is refused at once, to be tried again."""


def on_path(tool: str) -> bool:
    return shutil.which(tool) is not None


def installed(package: str) -> bool:
    """Whether a package can be imported, found without importing it."""
    return importlib.util.find_spec(package) is not None


@contextmanager
def turn(lock: threading.Lock) -> Iterator[None]:
    """The lock held, or a refusal when it did not come free within `WAIT_S`."""
    if not lock.acquire(timeout=WAIT_S):
        raise Busy("voice_busy", "Voice is busy. Please try again.")
    try:
        yield
    finally:
        lock.release()


def container(audio: bytes) -> str | None:
    """The name of ffmpeg's reader for the recording, from its first bytes."""
    if audio[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"
    if audio[:4] == b"OggS":
        return "ogg"
    if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        return "wav"
    if audio[4:8] == b"ftyp":
        return "mov"
    return None


def ffmpeg_arguments(reader: str, source: Path, to: Path) -> list[str]:
    """The first sound track of `source` as 16 kHz mono 16-bit WAV, cut a second past the
    limit so that a longer recording is seen to be longer and no more of it is read."""
    return [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-protocol_whitelist", "file", "-f", reader, "-i", str(source),
        "-map", "0:a:0", "-t", str(MAX_AUDIO_SECONDS + 1),
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", "-y", str(to),
    ]  # fmt: skip


def whisper_arguments(model: Path, wav: Path) -> list[str]:
    """The WAV read as English, with nothing printed but the text and no time stamps."""
    return [WHISPER_CLI, "-m", str(model), "-f", str(wav), "-l", "en", "-nt", "-np"]


def clean(text: str) -> str:
    """Whisper's output without its marks for what is not speech, on one line."""
    return " ".join(MARKS.sub(" ", text).split())


def heard(wav: Path) -> tuple[float, bool]:
    """How many seconds the WAV holds, and whether it is silence."""
    with wave.open(str(wav), "rb") as reader:
        frames = reader.getnframes()
        samples = np.frombuffer(reader.readframes(frames), dtype="<i2")
        seconds = frames / reader.getframerate()
    loudest = int(np.abs(samples.astype(np.int32)).max()) if samples.size else 0
    return seconds, loudest < SILENT_BELOW * 32768


def load_piper(model: Path) -> Any:
    """The Piper voice of a model file, with the settings file beside it."""
    from piper import PiperVoice

    return PiperVoice.load(model)


class Voice:
    """Speech to text with one Whisper model file, text to speech with one Piper voice."""

    def __init__(
        self, whisper_model: Path, piper_voice: Path, run: Runner = subprocess.run
    ) -> None:
        self.whisper_model, self.piper_voice = whisper_model, piper_voice
        self.run = run
        self.listening, self.speaking = threading.Lock(), threading.Lock()
        self.piper: Any = None

    def availability(self) -> dict[str, Any]:
        """Whether each of the two can work, and the name of everything missing."""
        settings = self.piper_voice.with_name(self.piper_voice.name + ".json")
        to_listen = [
            (FFMPEG, on_path(FFMPEG)),
            (WHISPER_CLI, on_path(WHISPER_CLI)),
            (str(self.whisper_model), self.whisper_model.is_file()),
        ]
        to_speak = [
            ("the piper package", installed("piper")),
            (str(self.piper_voice), self.piper_voice.is_file()),
            (str(settings), settings.is_file()),
        ]
        missing = [
            [name for name, there in needed if not there] for needed in (to_listen, to_speak)
        ]
        return {
            "speech_to_text": not missing[0],
            "text_to_speech": not missing[1],
            "missing": missing[0] + missing[1],
        }

    def call(self, arguments: list[str], timeout: float) -> str | None:
        """What a tool printed, or None when it ended with an error."""
        try:
            done = self.run(
                arguments,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # Raised apart from the timeout itself, which holds what the tool had printed.
            raise Failed("voice_timed_out", "That took too long. Please try again.") from None
        except OSError:
            raise NotSetUp("voice_not_set_up", "Voice is not set up here.") from None
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None

    def transcribe(self, audio: bytes, content_type: str) -> dict[str, Any]:
        """The words of a recording: `text`, the `seconds` it took once its turn came, and
        the `audio_seconds` the recording holds."""
        kind = content_type.split(";")[0].strip().lower()
        if not kind.startswith("audio/") and kind not in OTHER_AUDIO_TYPES:
            raise Unreadable("not_audio", "Send a sound recording.")
        if len(audio) > MAX_AUDIO_BYTES:
            raise TooLarge("audio_too_large", "The recording is too large.")
        reader = container(audio)
        if reader is None:
            raise Unreadable("audio_unreadable", "The recording could not be read.")
        if not self.availability()["speech_to_text"]:
            raise NotSetUp("voice_not_set_up", "Voice is not set up here.")
        with turn(self.listening):
            started = time.perf_counter()
            # Removed with everything in it when this block is left, however it is left.
            with tempfile.TemporaryDirectory(prefix="voice-") as folder:
                source, wav = Path(folder) / "recording", Path(folder) / "speech.wav"
                source.write_bytes(audio)
                converted = self.call(ffmpeg_arguments(reader, source, wav), FFMPEG_TIMEOUT_S)
                if converted is None or not wav.is_file():
                    raise Unreadable("audio_unreadable", "The recording could not be read.")
                audio_seconds, silent = heard(wav)
                if audio_seconds > MAX_AUDIO_SECONDS:
                    raise TooLarge(
                        "audio_too_long",
                        f"The recording is longer than {MAX_AUDIO_SECONDS} seconds.",
                    )
                if silent:
                    text = ""
                else:
                    printed = self.call(
                        whisper_arguments(self.whisper_model, wav), WHISPER_TIMEOUT_S
                    )
                    if printed is None:
                        raise Failed("voice_failed", "The recording could not be transcribed.")
                    text = clean(printed)
            seconds = time.perf_counter() - started
        return {
            "text": text,
            "seconds": round(seconds, 2),
            "audio_seconds": round(audio_seconds, 2),
        }

    def speak(self, text: str) -> bytes:
        """A WAV of the text, spoken by the Piper voice."""
        text = " ".join(text.split())
        # Marks alone give the voice nothing to say, and it then writes no sound at all.
        if not any(character.isalnum() for character in text):
            raise Unreadable("no_text", "There is no text to speak.")
        if len(text) > MAX_SPEAK_CHARACTERS:
            raise Unreadable(
                "text_too_long", f"The text is longer than {MAX_SPEAK_CHARACTERS} characters."
            )
        if not self.availability()["text_to_speech"]:
            raise NotSetUp("voice_not_set_up", "Voice is not set up here.")
        buffer = io.BytesIO()
        with turn(self.speaking):
            try:
                if self.piper is None:
                    self.piper = load_piper(self.piper_voice)
                with wave.open(buffer, "wb") as writer:
                    self.piper.synthesize_wav(text, writer)
            except Exception:  # noqa: BLE001 - whatever the voice raises, the answer is one
                # Raised apart from the error itself, whose text may hold what was to be said.
                raise Failed("voice_failed", "The text could not be spoken.") from None
        return buffer.getvalue()
