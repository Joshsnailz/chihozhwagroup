"""Time speech to text and text to speech on this machine, with the real tools.

    uv run python scripts/measure_voice.py
    uv run python scripts/measure_voice.py --out data/measurements/voice.json

Piper speaks a few sentences of different lengths and whisper reads each back, through
`voice.py` as the support app calls it. For each sentence it prints the seconds to speak
it, the seconds of sound that made, the seconds to transcribe it, and the two real-time
factors (time taken over length of sound; under 1 is faster than speech). It also gives
the word error rate of the text read back, and memory: the peak of the whisper-cli
process, read by `/usr/bin/time -l` on macOS and left out elsewhere, and the peak of this
process before the Piper voice was loaded and after the last sentence.

This is a first reading on synthetic speech, not an evaluation. The voice is a clean,
studio-trained one with no accent the model was not trained on, no noise and no
microphone, so the word error rate here says only that the pieces fit. Each sentence is
timed once. whisper-cli loads its model again for every recording, and the first call can
also include reading the model file from the drive. No chat model is called, and none
should be running a job beside it if the times are to mean anything.

`--out` writes the readings as JSON with the versions of the tools and the hashes of the
model files. It is not written over, and it is written only from a checkout at a commit
with nothing changed, so that the code that made the readings can be found again.
"""

import argparse
import datetime as dt
import importlib.metadata
import io
import json
import os
import platform
import re
import resource
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import jiwer

from chihozhwagroup import provenance, voice
from chihozhwagroup.config import data_path

SENTENCES = [
    "Is there an outage in Leeds?",
    "My broadband has been down since this morning. Can you check for an outage?",
    (
        "I'm going to Spain for two weeks in March, and I'd like to know what it costs to "
        "use my phone there, whether I need to switch roaming on before I leave, and if "
        "there is an add-on that would make it cheaper."
    ),
]
TIME = Path("/usr/bin/time")
TIDY = jiwer.Compose(
    [jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()]
)


class Timed:
    """Runs a tool as `voice.py` asks, and whisper-cli under `/usr/bin/time -l` where that
    can give its peak memory. The readings of the last whisper-cli run are kept.

    Under `time` whisper-cli is a process of a process. The two are started in a process
    group of their own, and the group is killed when the time limit is passed: killing
    `time` alone would leave whisper-cli running on.
    """

    def __init__(self) -> None:
        self.reads_memory = sys.platform == "darwin" and TIME.exists()
        self.memory: dict[str, int] = {}

    def __call__(self, arguments: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        check = options.pop("check", False)
        if arguments[0] != voice.WHISPER_CLI or not self.reads_memory:
            return subprocess.run(arguments, check=check, **options)
        timeout = options.pop("timeout", None)
        options["stderr"] = subprocess.PIPE
        timed = [str(TIME), "-l", *arguments]
        with subprocess.Popen(timed, start_new_session=True, **options) as process:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                raise
        done = subprocess.CompletedProcess(timed, process.returncode, stdout, stderr)
        if check:
            done.check_returncode()
        report = stderr.decode("utf-8", "replace")
        self.memory = {
            name: int(found.group(1))
            for name, label in (
                ("peak_resident_bytes", "maximum resident set size"),
                ("peak_footprint_bytes", "peak memory footprint"),
            )
            if (found := re.search(rf"(\d+)\s+{label}", report))
        }
        return done


def own_peak_bytes() -> int:
    """The most memory this process has held. macOS counts it in bytes, Linux in KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def first_line(arguments: list[str]) -> str | None:
    try:
        done = subprocess.run(arguments, capture_output=True, text=True, timeout=20, check=False)
    except OSError, subprocess.TimeoutExpired:
        return None
    lines = (done.stdout + done.stderr).strip().splitlines()
    return lines[0] if lines else None


def megabytes(count: int | None) -> str:
    return "n/a" if count is None else f"{count / 1e6:,.0f} MB"


def measure(speech: voice.Voice, timed: Timed) -> dict[str, Any]:
    before = own_peak_bytes()
    started = time.perf_counter()
    speech.speak("Hello.")
    first = time.perf_counter() - started
    loaded = own_peak_bytes()
    rows = []
    for said in SENTENCES:
        started = time.perf_counter()
        spoken = speech.speak(said)
        speak_s = time.perf_counter() - started
        with wave.open(io.BytesIO(spoken), "rb") as reader:
            sound_s = reader.getnframes() / reader.getframerate()
        timed.memory = {}
        heard = speech.transcribe(spoken, "audio/wav")
        rows.append(
            {
                "said": said,
                "heard": heard["text"],
                "words": len(said.split()),
                "sound_s": round(sound_s, 2),
                "speak_s": round(speak_s, 2),
                "speak_real_time_factor": round(speak_s / sound_s, 3),
                "transcribe_s": heard["seconds"],
                "transcribe_real_time_factor": round(heard["seconds"] / sound_s, 3),
                "word_error_rate": round(jiwer.wer(TIDY(said), TIDY(heard["text"])), 3),
                "whisper_cli": dict(timed.memory),
            }
        )
    return {
        "sentences": rows,
        "first_speak_with_voice_load_s": round(first, 2),
        "this_process_peak_resident_bytes": {
            "before_the_voice_was_loaded": before,
            "after_the_first_text": loaded,
            "after_the_last_sentence": own_peak_bytes(),
        },
    }


def show(measured: dict[str, Any]) -> None:
    print(
        "words  sound  speak    rtf  transcribe    rtf    wer  whisper-cli peak (resident, footprint)"
    )
    for row in measured["sentences"]:
        memory = row["whisper_cli"]
        print(
            f"{row['words']:5d} {row['sound_s']:5.2f}s {row['speak_s']:5.2f}s "
            f"{row['speak_real_time_factor']:6.3f} {row['transcribe_s']:10.2f}s "
            f"{row['transcribe_real_time_factor']:6.3f} {row['word_error_rate']:6.3f}  "
            f"{megabytes(memory.get('peak_resident_bytes'))}, "
            f"{megabytes(memory.get('peak_footprint_bytes'))}"
        )
        if row["word_error_rate"]:
            print(f"      said:  {row['said']}\n      heard: {row['heard']}")
    own = measured["this_process_peak_resident_bytes"]
    print(
        f"first text spoken, with the voice loaded for it: "
        f"{measured['first_speak_with_voice_load_s']:.2f}s\n"
        f"this process, peak resident memory: {megabytes(own['before_the_voice_was_loaded'])} "
        f"before the voice was loaded, {megabytes(own['after_the_first_text'])} after the first "
        f"text, {megabytes(own['after_the_last_sentence'])} after the last sentence"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--whisper-model", type=data_path, default="data/models/whisper/ggml-small.bin"
    )
    parser.add_argument(
        "--piper-voice", type=data_path, default="data/models/piper/en_GB-alba-medium.onnx"
    )
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    at = provenance.commit()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the readings could "
                "not be traced to the code that made them. Run without --out, or commit first."
            )
    timed = Timed()
    speech = voice.Voice(args.whisper_model, args.piper_voice, run=timed)
    missing = speech.availability()["missing"]
    if missing:
        raise SystemExit(f"Voice is not set up. Missing: {', '.join(missing)}.")
    measured = measure(speech, timed)
    show(measured)
    if args.out:
        settings = args.piper_voice.with_name(args.piper_voice.name + ".json")
        measured["measured_with"] = {
            "day": dt.date.today().isoformat(),
            "commit": at,
            "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
            "python": platform.python_version(),
            "ffmpeg": first_line([voice.FFMPEG, "-version"]),
            "whisper_cli": first_line([voice.WHISPER_CLI, "--version"]),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("piper-tts", "onnxruntime", "jiwer", "numpy")
            },
            "whisper_arguments": voice.whisper_arguments(Path("MODEL"), Path("WAV")),
            "model_files": {
                path.name: provenance.file_hash(path)
                for path in (args.whisper_model, args.piper_voice, settings)
            },
            "read_with": [
                (
                    "A first reading on synthetic speech, not an evaluation: one clean voice, "
                    "no noise, no microphone, each sentence timed once."
                ),
                "transcribe_s is ffmpeg and whisper-cli together, the model loaded anew.",
                "whisper-cli's memory is read by /usr/bin/time -l; empty where that is not there.",
            ],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(measured, indent=2, ensure_ascii=False) + "\n", "utf-8")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
