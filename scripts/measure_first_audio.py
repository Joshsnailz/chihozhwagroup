"""The server part of the voice channel's time to first audio, a spoken question at a time.

    uv run python scripts/measure_first_audio.py --make-fixtures data/voice-fixtures
    uv run python scripts/measure_first_audio.py --fixtures data/voice-fixtures \
        --base-url http://127.0.0.1:8770 --repeats 5 --warm-up 1 \
        --out data/runs/first-audio-server-COMMIT

What it times. The web app's hands-free voice channel (Silero voice detection in the
browser, barge-in, the reply read aloud a sentence at a time) calls the back end's routes
for each spoken turn: the finished recording to `/voice/transcribe`, the transcript as a
chat message, then each sentence of the reply to `/voice/speak`. This script calls the same
routes, from this process, and times the server part of that channel: from the moment a
finished recording is sent to the moment the WAV of the reply's first sentence has arrived.
It does not include the browser voice detector's pause of 0.7 s that ends a turn, the
microphone, the browser's playback, the web app's proxy, or the network between a phone and
the server; those are added on top of every figure here. The design's targets for time to
first audio (1.5 s at the median, 3 s at the 95th percentile) are printed beside the
figures for orientation, under that label, and not judged: these figures are the server
part only.

`--make-fixtures FOLDER` has the Piper voice of `voice.py` speak each question of
`QUESTIONS` once into `FOLDER` (`q01.wav` and `q01.txt`, and so on). It is not written
over. Any folder of WAV files, each with a `.txt` of what is said, can be given instead,
such as recordings of a person through a microphone.

Each measurement, one at a time, in a new chat:

1. open a chat (`POST /api/chat/sessions`); not part of the sum; its `session_id` is kept
   in the row, so the turn can be found in the admin's audit;
2. send the recording to `/voice/transcribe` (`transcribe_s`, from the request to the
   answer, upload included);
3. send the transcript as a message and read the server-sent events. The back end sends a
   reply only once its checks have read the whole of it, as a `token` event (a `reset`
   withdraws what came before it), then `done`: so the first sentence waits for the whole
   reply to be written and checked. The first sentence is cut from the text the same way
   the web app does (`chihozhwa-web/src/lib/voice/speech-text.ts`, ported below). `reply_s`
   is from sending the message to the moment the first sentence is ready;
4. send that sentence (its first part, if it is over the speak limit) to `/voice/speak`
   (`first_speech_s`, to the whole WAV received). It starts once the stream has been read;
   the web app asks while the stream is open, which differs only by the moment between
   `token` and `done`.

`first_audio_s` is the sum of the three. An HTTP error, a lost connection or an answer
that is not JSON is recorded in the row as `failed`, and the run goes on.

Each question is asked `--repeats` times. `--warm-up N` asks the first question N times
first and keeps those rows marked `warm_up`, outside the percentiles. The 50th and 95th
percentiles (linear interpolation, `numpy.percentile`) of every part are taken over the
same rows, those that reached a first sentence spoken; with a few dozen of them the 95th
percentile rests on one or two.

Rows go to `rows.jsonl` in `--out` as each is measured, and the same command resumes a run
that was cut off; a failed measurement is tried again (the last row of each counts, with
the reasons of earlier failures). `--out` is written only from a checkout at a commit with
nothing changed. The record holds the back end's `/api/voice` answer, the hashes of every
fixture WAV and `.txt`, the folders given, and the digest of the chat model as Ollama
reports it (`--ollama-url`, `--model`), and what the back end's `/api/health` says it
serves: its commit, its chat model, the speech engine's version and the hash of its Whisper
model file. The script stops unless the back end is at this script's own commit with
nothing changed and serves `--model`: serve it from the same clean checkout. Run it with the
back end serving the configuration to be measured, nothing else using the model, and
Docker quit; it calls the chat model through the back end, so it is a model run.
"""

import argparse
import datetime as dt
import json
import os
import platform
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from measure_wer import latest_by, load, normalise, tidy

from chihozhwagroup import provenance, voice
from chihozhwagroup.config import data_path

QUESTIONS = [
    "How much is Mobile Plus a month?",
    "Can I use my phone in Spain without paying extra?",
    "What's the fastest broadband I can get in Derby?",
    "How long is the contract on Fibre Essential?",
    "Which has better 4G coverage, Aberdeen or Bristol?",
    "What do you charge per minute to call Germany?",
    "How do I get a replacement SIM?",
    "Is there an outage in Leeds?",
]
TARGETS = {"p50": 1.5, "p95": 3.0}
TIMEOUT_S = 300

# The web app's sentence rule (speech-text.ts), ported. JavaScript counts length in UTF-16
# units and Python in code points; they differ only past the Basic Multilingual Plane.


def has_words(text: str) -> bool:
    """A letter or a digit: only such text can be spoken."""
    return any(unicodedata.category(c)[0] in "LN" for c in text)


ESCAPED = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>~|])")
HELD = re.compile("[\ue000-\ue07f]")
HOLD = 0xE000
TARGET = r"\((?:[^()]|\([^()]*\))*\)"
IMAGE = re.compile(rf"!\[([^\]]*)\]{TARGET}")
LINK = re.compile(rf"\[([^\]]*)\]{TARGET}")
STRIP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"</?[a-zA-Z][^>]*>"), ""),
    (re.compile(r"^[ \t]*(?:>[ \t]?)+", re.MULTILINE), ""),
    (re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE), ""),
    (re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$", re.MULTILINE), ""),
    (re.compile(r"^[ \t]*\|?[ \t]*:?-{2,}[ \t:|-]*$", re.MULTILINE), ""),
    (re.compile(r"^[ \t]*[-*+][ \t]+(?:\[[ xX]\][ \t]+)?", re.MULTILINE), ""),
    (re.compile(r"`+"), ""),
    (re.compile(r"~~"), ""),
    (re.compile(r"\*\*|__"), ""),
    (re.compile(r"(\A|[\s(\[\"'])[*_]+(?=\S)"), r"\1"),
    (re.compile(r"(\S)[*_]+(?=[\s.,;:!?)\]\"']|\Z)"), r"\1"),
    (re.compile(r"[ \t]*\|[ \t]*"), ", "),
    (re.compile(r"^(?:, )+|(?:, ?)+$", re.MULTILINE), ""),
]
FENCE = re.compile(r"^[ \t]*(?:```|~~~)")
LIST_NUMBER = re.compile(r"^[ \t]*(?:[-*+>][ \t]+)*\d{1,3}[.)]$")
SHORT_FORM = re.compile(r"(?:^|[\s(])(?:mr|mrs|ms|dr|prof|vs|e\.g|i\.e)\.$", re.IGNORECASE)
ENDING = re.compile(r"[.!?…]+[\"'”’)\]*_]*\s+(?=\S)")
CLAUSE = re.compile(r"[,;:—–]\s")


def strip_markdown(text: str) -> str:
    """The words of a piece of a reply, its Markdown marks removed."""
    text = ESCAPED.sub(lambda m: chr(HOLD + ord(m.group(1))), text)
    text = IMAGE.sub(r"\1", text)
    text = LINK.sub(r"\1", text)
    for pattern, put in STRIP:
        text = pattern.sub(put, text)
    text = HELD.sub(lambda m: chr(ord(m.group(0)) - HOLD), text)
    return re.sub(r"\s+", " ", text).strip()


def cut_sentences(text: str, final: bool) -> list[str]:
    """The finished sentences of a reply, as the web app finds them."""
    sentences: list[str] = []

    def keep(piece: str) -> None:
        words = strip_markdown(piece)
        if has_words(words):
            sentences.append(words)

    lines = re.split(r"\r?\n", text)
    fenced = False
    for i, line in enumerate(lines):
        whole = final or i < len(lines) - 1
        if FENCE.search(line):
            if not whole:
                break
            fenced = not fenced
            continue
        if fenced:
            continue
        start = 0
        for match in ENDING.finditer(line):
            following = match.end()
            if unicodedata.category(line[following]) == "Ll":
                continue
            piece = line[start:following].rstrip()
            if LIST_NUMBER.search(piece):
                continue
            one_stop = match.group(0)[0] == "." and not re.match(r"[.!?…]", match.group(0)[1])
            if one_stop and SHORT_FORM.search(line[start : match.start() + 1]):
                continue
            keep(piece)
            start = following
        if whole:
            keep(line[start:])
    return sentences


def split_long(text: str, most: int) -> list[str]:
    """Text over `most` characters cut into parts no longer than that, as the web app does."""
    parts: list[str] = []
    rest = text.strip()
    while len(rest) > most:
        fits = rest[: most + 1]
        cut = -1
        for match in CLAUSE.finditer(fits):
            cut = match.start() + 1
        if cut < most / 2:
            space = fits.rfind(" ")
            cut = space if space > 0 else most
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    parts.append(rest)
    return [part for part in parts if has_words(part)]


# Reading the reply.


def events(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Server-sent events as (name, data)."""
    name, data = "message", ""
    for line in lines:
        if line == "":
            if data:
                yield name, json.loads(data)
            name, data = "message", ""
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data += line[5:].strip()
    if data:
        yield name, json.loads(data)


def first_sentence(
    stream: Iterator[tuple[str, dict[str, Any]]], clock: Callable[[], float]
) -> dict[str, Any]:
    """Reads a reply's events to the end: the first sentence the web app would speak, when
    it was ready, and how the reply ended."""
    text, sentence, ready = "", None, None
    for name, data in stream:
        if name == "token":
            text += str(data.get("text", ""))
            if sentence is None:
                found = cut_sentences(text, final=False)
                if found:
                    sentence, ready = found[0], clock()
        elif name == "reset":
            text, sentence, ready = "", None, None
        elif name == "done":
            if sentence is None:
                found = cut_sentences(str(data.get("reply") or text), final=True)
                if found:
                    sentence, ready = found[0], clock()
            return {"ended": "done", "sentence": sentence, "ready": ready, "data": data}
        elif name == "error":
            return {"ended": "error", "sentence": None, "ready": None, "data": data}
    return {"ended": "no closing event", "sentence": None, "ready": None, "data": {}}


def measure_one(
    client: httpx.Client,
    audio: bytes,
    most: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """One spoken question through the back end. Raises nothing: a failure is in the row."""
    row: dict[str, Any] = {}
    try:
        return through(client, audio, most, clock, row)
    except httpx.HTTPError as error:
        return row | {"failed": f"http_{type(error).__name__}"}
    except json.JSONDecodeError, KeyError, TypeError, AttributeError:
        return row | {"failed": "answer_not_understood"}


def through(
    client: httpx.Client,
    audio: bytes,
    most: int,
    clock: Callable[[], float],
    row: dict[str, Any],
) -> dict[str, Any]:
    """The steps of `measure_one`, filling `row` as they go so a failure keeps what came
    before it."""
    opened = client.post("/api/chat/sessions")
    if opened.status_code != 200:
        return row | {"failed": f"open_chat_http_{opened.status_code}"}
    session = str(opened.json()["session_id"])
    row["session_id"] = session
    base = f"/api/chat/sessions/{session}"
    started = clock()
    heard = client.post(
        f"{base}/voice/transcribe", content=audio, headers={"Content-Type": "audio/wav"}
    )
    transcribe_s = clock() - started
    row["transcribe_s"] = round(transcribe_s, 3)
    if heard.status_code != 200:
        return row | {"failed": f"transcribe_http_{heard.status_code}"}
    answer = heard.json()
    transcript = str(answer.get("text", ""))
    row |= {"transcript": transcript, "server_transcribe_s": answer.get("seconds")}
    if not transcript.strip():
        return row | {"failed": "empty_transcript"}
    sent = clock()
    with client.stream(
        "POST", f"{base}/messages", json={"text": transcript}, timeout=TIMEOUT_S
    ) as stream:
        if stream.status_code != 200:
            stream.read()
            return row | {"failed": f"message_http_{stream.status_code}"}
        reply = first_sentence(events(stream.iter_lines()), clock)
    row |= {
        "reply_whole_s": round(clock() - sent, 3),
        "action": reply["data"].get("action"),
        "reply": reply["data"].get("reply"),
    }
    if reply["ended"] != "done":
        return row | {"failed": f"reply_{reply['ended'].replace(' ', '_')}"}
    if reply["sentence"] is None:
        return row | {"failed": "no_sentence_to_speak"}
    first = split_long(reply["sentence"], most)[0]
    row |= {"first_sentence": first, "reply_s": round(reply["ready"] - sent, 3)}
    asked = clock()
    spoken = client.post(f"{base}/voice/speak", json={"text": first})
    first_speech_s = clock() - asked
    if spoken.status_code != 200:
        return row | {"failed": f"speak_http_{spoken.status_code}"}
    row |= {
        "first_speech_s": round(first_speech_s, 3),
        "first_speech_bytes": len(spoken.content),
        "first_audio_s": round(transcribe_s + (reply["ready"] - sent) + first_speech_s, 3),
    }
    return row


def fixtures(folder: Path) -> list[tuple[str, Path, str]]:
    """(name, WAV, what is said) for each WAV of the folder with a `.txt` beside it."""
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder. Make it with --make-fixtures.")
    found = [
        (wav.stem, wav, wav.with_suffix(".txt").read_text("utf-8").strip())
        for wav in sorted(folder.glob("*.wav"))
        if wav.with_suffix(".txt").is_file()
    ]
    if not found:
        raise SystemExit(f"{folder} has no WAV file with a .txt beside it.")
    return found


def make_fixtures(folder: Path, speaker: Any) -> None:
    """Each question of `QUESTIONS` spoken once into `folder`. Never written over."""
    if folder.exists():
        raise SystemExit(f"{folder} is already there, and is not written over.")
    folder.mkdir(parents=True)
    for number, question in enumerate(QUESTIONS, start=1):
        (folder / f"q{number:02d}.wav").write_bytes(speaker.speak(question))
        (folder / f"q{number:02d}.txt").write_text(question + "\n", "utf-8")
    print(f"{len(QUESTIONS)} questions spoken into {folder}")


def plan(names: list[str], repeats: int, warm_up: int) -> list[tuple[str, int, bool]]:
    """(fixture, repeat, warm-up) in the order they are measured."""
    warm = [(names[0], index, True) for index in range(warm_up)]
    return warm + [(name, index, False) for index in range(repeats) for name in names]


def percentiles(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Over the rows that reached a first sentence spoken, warm-up left out, so that every
    part is read over the same measurements as their sum."""
    values = [row[key] for row in rows if not row.get("warm_up") and "first_audio_s" in row]
    if not values:
        return {"count": 0}
    p50, p95 = np.percentile(values, [50, 95])
    return {"count": len(values), "p50": round(float(p50), 3), "p95": round(float(p95), 3)}


def key_of(row: dict[str, Any]) -> str:
    return f"{row['fixture']}|{row['repeat']}|{row['warm_up']}"


def summarise(rows: list[dict[str, Any]], record: dict[str, Any]) -> dict[str, Any]:
    rows = latest_by(rows, key_of)
    counted = [row for row in rows if not row.get("warm_up")]
    failed: dict[str, int] = {}
    for row in counted:
        if "failed" in row:
            failed[row["failed"]] = failed.get(row["failed"], 0) + 1
    return {
        "what": "the server part of the voice channel's time to first audio",
        "script_commit": record.get("script_commit"),
        "server_commit": record.get("server_commit"),
        "measured": len(counted),
        "warm_up": len(rows) - len(counted),
        "failed": failed,
        "first_audio_s": percentiles(rows, "first_audio_s"),
        "transcribe_s": percentiles(rows, "transcribe_s"),
        "reply_s": percentiles(rows, "reply_s"),
        "first_speech_s": percentiles(rows, "first_speech_s"),
        "design_targets_for_the_whole_channel_s": TARGETS,
        "transcript_differs": sum(
            1
            for row in counted
            if "transcript" in row and normalise(row["transcript"]) != normalise(row["said"])
        ),
        "read_with": [
            (
                "The server part of the voice channel only, from a finished recording sent: "
                "the browser's end-of-speech pause (0.7 s), the microphone, playback, the "
                "web proxy and the network are not in it, so the targets are for orientation."
            ),
            (
                "The back end sends a reply only once its checks have read it, so the first "
                "sentence waits for the whole reply."
            ),
            (
                "The back end was checked to be at the script's own commit with nothing "
                "changed, serving the chat model named; transcript_differs compares the "
                "transcript with what was said after the word error rate's normaliser."
            ),
            (
                "Failed rows are counted and left out; every part's percentiles are over the "
                "same rows as first_audio_s."
            ),
            "With a few dozen rows the 95th percentile rests on one or two of them.",
            "Fixtures made by the Piper voice are clean synthetic speech.",
        ],
    }


def show(summary: dict[str, Any]) -> None:
    for key in ("transcribe_s", "reply_s", "first_speech_s", "first_audio_s"):
        part = summary[key]
        if part["count"]:
            print(
                f"{key:15s} n={part['count']:3d}  p50 {part['p50']:7.3f}s  p95 {part['p95']:7.3f}s"
            )
        else:
            print(f"{key:15s} n=  0")
    print(
        f"server part only. Design targets for the whole channel's first audio: p50 "
        f"{TARGETS['p50']} s, p95 {TARGETS['p95']} s (for orientation, not judged). "
        f"Failed: {summary['failed'] or 'none'}."
    )


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> None:
    parse = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parse.add_argument("--make-fixtures", type=data_path)
    parse.add_argument(
        "--piper-voice", type=data_path, default="data/models/piper/en_GB-alba-medium.onnx"
    )
    parse.add_argument("--fixtures", type=data_path)
    parse.add_argument("--base-url", default="http://127.0.0.1:8770")
    parse.add_argument(
        "--ollama-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434")
    )
    parse.add_argument("--model", default="qwen3:8b", help="the chat model the back end serves")
    parse.add_argument("--repeats", type=int, default=5)
    parse.add_argument("--warm-up", type=int, default=1)
    parse.add_argument("--out", type=data_path)
    args = parse.parse_args(argv)
    if args.make_fixtures:
        speaker = voice.Voice(Path("unused"), args.piper_voice)
        if not speaker.availability()["text_to_speech"]:
            raise SystemExit("Text to speech is not set up: fetch the Piper voice first.")
        make_fixtures(args.make_fixtures, speaker)
        return
    if args.fixtures is None or args.out is None:
        raise SystemExit("Give --fixtures and --out, or --make-fixtures.")
    found = fixtures(args.fixtures)
    at = provenance.commit()
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This code is not at a commit with nothing changed, so the readings could not be "
            "traced to the code that made them. Commit first."
        )
    with httpx.Client(base_url=args.base_url, timeout=TIMEOUT_S, transport=transport) as client:
        served = client.get("/api/health").json()
        if served.get("commit") != at:
            raise SystemExit(
                f"The back end at {args.base_url} is at {served.get('commit')}, not at this "
                f"script's {at}. Serve it from this checkout."
            )
        if served.get("chat_model") != args.model:
            raise SystemExit(f"The back end serves {served.get('chat_model')}, not {args.model}.")
        ready = client.get("/api/voice")
        if ready.status_code != 200 or not ready.json().get("available"):
            raise SystemExit(f"The back end at {args.base_url} says voice is not available.")
        rows_file = args.out / "rows.jsonl"
        tidy(rows_file)
        rows = load(rows_file)
        digests = provenance.model_digests([args.model], args.ollama_url)
        inputs = {wav.name: wav for _, wav, _ in found}
        inputs |= {wav.with_suffix(".txt").name: wav.with_suffix(".txt") for _, wav, _ in found}
        record = provenance.record(
            args.out,
            models=digests,
            inputs=inputs,
            settings={
                "base_url": args.base_url,
                "ollama_url": args.ollama_url,
                "fixtures_folder": str(args.fixtures),
                "repeats": args.repeats,
                "warm_up": args.warm_up,
                "voice": ready.json(),
                "server_commit": served["commit"],
                "served": served,
            },
            rows_already=len(rows),
        )
        environment = args.out / "environment.json"
        if not environment.exists():
            environment.write_text(
                json.dumps(
                    {
                        "python": platform.python_version(),
                        "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
                        "httpx": httpx.__version__,
                        "speech_engine": served.get("speech_engine"),
                        "out_folder": str(args.out),
                        "started": dt.datetime.now().isoformat(timespec="seconds"),
                    },
                    indent=2,
                )
                + "\n",
                "utf-8",
            )
        last = {key_of(row): row for row in latest_by(rows, key_of)}
        done = {key for key, row in last.items() if "failed" not in row}
        failures: dict[str, list[str]] = {}
        for earlier in rows:
            if "failed" in earlier:
                failures.setdefault(key_of(earlier), []).append(earlier["failed"])
        said = {name: (wav, text) for name, wav, text in found}
        most = int(ready.json().get("max_speak_characters", voice.MAX_SPEAK_CHARACTERS))
        with rows_file.open("a", encoding="utf-8") as out:
            for name, repeat, warm in plan(sorted(said), args.repeats, args.warm_up):
                row: dict[str, Any] = {
                    "fixture": name,
                    "repeat": repeat,
                    "warm_up": warm,
                    "said": said[name][1],
                }
                if key_of(row) in done:
                    continue
                if key_of(row) in failures:
                    row["earlier_failures"] = failures[key_of(row)]
                row |= measure_one(client, said[name][0].read_bytes(), most)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"{name} {repeat}{' warm-up' if warm else ''}: "
                    f"{row.get('first_audio_s', row.get('failed'))}",
                    flush=True,
                )
    summary = summarise(
        load(rows_file),
        {"script_commit": at, "server_commit": record["settings"]["server_commit"]},
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    show(summary)


if __name__ == "__main__":
    main(sys.argv[1:])
