"""Word error rate of the app's speech to text on two public speech sets, by accent.

    uv run python scripts/measure_wer.py common-voice \
        --folder data/external/common-voice-28-en/test --dry-run
    uv run python scripts/measure_wer.py common-voice \
        --folder data/external/common-voice-28-en/test --out data/runs/wer-common-voice-test-COMMIT
    uv run python scripts/measure_wer.py afrispeech --csv "PATH/test.csv" \
        --audio-root "PATH/afrispeech-200" --out data/runs/wer-afrispeech-general-test-COMMIT
    uv run python scripts/measure_wer.py common-voice --folder ... --out FOLDER --summarise-only

Each clip is read the way the support app reads a recording (`voice.py`): `ffmpeg` makes
16 kHz mono WAV of it, a clip whose loudest sample is under `voice.SILENT_BELOW` is taken
as silence (an empty transcript, as the app answers), and otherwise the app's own speech
engine reads it: `whisper-server` (`voice.WhisperServer`), started once for the run with
the same arguments and model file the app uses, each WAV posted to it as the app posts a
recording, and whisper's marks for what is not speech taken out. It is not `whisper-cli`,
whose decoding settings differ from the server's, so the rate is the app's engine's. The one difference: the app holds a browser's recording to
the container named by its first bytes and to 30 seconds, and refuses MP3. Here ffmpeg
chooses its reader for a local dataset file, and a clip over 30 seconds is read whole and
marked `over_app_limit`.

The data sets are not in the repo and the script never fetches them. Give the folders on
the command line (a path that starts with `data/` is in the data folder, wherever that is;
quote a path with a space in it). A missing folder or list file stops the script with a
message. A clip whose audio file is missing is recorded as failed and the run goes on.

Layouts assumed, from the sets' own documentation as read on 17 December 2026:

- Common Voice (Mozilla, Scripted Speech, any recent corpus release; downloads are now
  from the Mozilla Data Collective, not Hugging Face). The English folder holds `test.tsv`
  and `clips/` with the MP3s. Columns read from `test.tsv` (tab-separated, no quoting):
  `path` (the file name under `clips/`), `sentence` (the reference), `accents` (`accent`
  in releases before about 8.0), `gender`, `age`. The other columns are not used. Source:
  github.com/common-voice/cv-dataset, `datasets/scripted-speech/README.md`. The member names
  of the release 28.0 archive were listed on 17 December 2026 and match it
  (`cv-corpus-28.0-2026-12-04/en/test.tsv`, `.../en/clips/common_voice_en_N.mp3`); the
  columns of its `test.tsv` were not read, since that needs the archive opened.
  `scripts/extract_common_voice_test.py` takes the test list and its clips out of the
  archive into a folder of this layout.
- AfriSpeech-200 (Intron Health, Hugging Face `intronhealth/afrispeech-200`). The dataset
  card lists the fields `speaker_id`, `path`, `audio_id`, `transcript`, `age_group`,
  `gender`, `accent`, `domain` (`general` or `clinical`), `country`, `duration`. The card
  does not say what the test split's list file is called or how `path` relates to the
  folder the audio was downloaded to, so both are given: `--csv` is the test split's list,
  and `--audio-root` the folder the audio is under. `path` is looked for under the root as
  written, then with its leading folders taken off one at a time, so that a path written
  from another root (such as `/AfriSpeech-100/test/<speaker>/<file>.wav`) is still found.
  Only rows whose `domain` is `general` are read. Check both choices against the files
  before the run: `--dry-run` prints how many clips were found and how many are missing.

How the text is made comparable, the same for the reference and whisper's text: Unicode
NFKC, lower case, apostrophes removed ("I'm" and "im" are one word), every other character
that is not a letter or a digit made a space, spaces collapsed. Numbers are left as they
are written: whisper often writes "50" where a reference says "fifty", and that counts as
an error. This makes the rate higher than a normaliser that spells out numbers would; it is
the stated choice, not a correction. The word error rate is the sum of substitutions,
deletions and insertions over the sum of reference words (`jiwer.process_words`), so long
clips weigh more than short ones. A clip whose reference is empty once normalised is left
out and counted. A failed clip (no audio file, ffmpeg or the speech engine ended with an error or
ran out of time) is left out of the rate and counted by its reason.

The interval is a percentile bootstrap over speakers (2,000 resamples, a fixed seed): the
speakers of a group are drawn with replacement, each with all its clips, because one
person's clips are not independent of each other. The speaker is Common Voice's
`client_id` and AfriSpeech's `speaker_id`; a clip with none counts as a speaker of its own.
The overall rate and every accent and gender group give their count of speakers beside
their count of clips. A group of few speakers has a wide interval, or none worth reading;
a group of one speaker is given no interval. Accent labels are kept as the set gives them.

Rows are written to `rows.jsonl` in `--out` as each clip is read, and a run that was cut
off is resumed by giving the same command again: clips already read are skipped, and clips
that failed are tried again (a new row is added; the last row of a clip is the one counted,
and it keeps the reasons of the earlier failures). A last line left half-written by a stop
is dropped with a message before the run goes on. The folder's `run.json` records the list
file's and model file's hashes and every setting, and a resume with any of them different
stops. `--out` and `--summarise-only` work only from a checkout at a commit with nothing
changed, and the summary records that commit, the number of resamples and the seed.
`summary.json` is written again from the rows at the end, or alone with `--summarise-only`.

Each row keeps the seconds its clip took, ffmpeg included, and the summary their median:
a record of the run, not a latency (whatever else ran on the machine is not recorded). The
engine loads its model once for the run. The
English test split of a recent Common Voice release is about 16,000 clips, so the whole of
it takes hours; run it when nothing else is running on the machine, with no chat model
loaded. The whole split is read unless `--limit N` (the first N clips of the list) or
`--sample N --seed S` (a random N) is given; the run planned is the whole split.
"""

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np

from chihozhwagroup import provenance, voice
from chihozhwagroup.config import data_path

RESAMPLES = 2000
BOOTSTRAP_SEED = 20261217
NOT_GIVEN = "not given"
NORMALISER = "nfkc, lower case, apostrophes removed, other non-alphanumerics to spaces"
APOSTROPHES = re.compile(r"['\u2018\u2019\u02bc`]")
NOT_A_WORD = re.compile(r"[^\w]|_")


@dataclass(frozen=True)
class Clip:
    """One clip of a speech set: where its audio is meant to be and what was said."""

    id: str
    speaker: str
    audio: Path
    reference: str
    accent: str
    gender: str
    age: str


def normalise(text: str) -> str:
    """The text as it is compared: see the module's notes."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = APOSTROPHES.sub("", text)
    return " ".join(NOT_A_WORD.sub(" ", text).split())


def given(value: str | None) -> str:
    value = (value or "").strip()
    return value or NOT_GIVEN


def read_rows(path: Path, delimiter: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"{path} is not there. Give the folder of the downloaded set.")
    with path.open(encoding="utf-8", newline="") as handle:
        if delimiter == "\t":
            # Common Voice's lists are not quoted: a sentence may hold a quotation mark.
            return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
        return list(csv.DictReader(handle, delimiter=delimiter))


def need(rows: list[dict[str, str]], path: Path, columns: Iterable[str]) -> None:
    found = set(rows[0]) if rows else set()
    missing = [column for column in columns if column not in found]
    if missing:
        raise SystemExit(
            f"{path} has no column {', '.join(missing)}. Columns found: "
            f"{', '.join(sorted(found)) or 'none'}. The layout assumed is in this script's notes."
        )


def common_voice(folder: Path) -> tuple[list[Clip], Path]:
    """The clips of Common Voice's `test.tsv`, with the file it was read from."""
    listing = folder / "test.tsv"
    rows = read_rows(listing, "\t")
    need(rows, listing, ("path", "sentence"))
    accent = "accents" if rows and "accents" in rows[0] else "accent"
    return [
        Clip(
            id=row["path"],
            speaker=(row.get("client_id") or "").strip() or f"clip:{row['path']}",
            audio=folder / "clips" / row["path"],
            reference=row["sentence"],
            accent=given(row.get(accent)),
            gender=given(row.get("gender")),
            age=given(row.get("age")),
        )
        for row in rows
    ], listing


def found_under(root: Path, written: str) -> Path:
    """Where a clip's audio is under `root`: the path as written, or with its leading
    folders taken off one at a time. The path as written when none of them is a file."""
    parts = Path(written.lstrip("/")).parts
    for start in range(len(parts)):
        candidate = root.joinpath(*parts[start:])
        if candidate.is_file():
            return candidate
    return root.joinpath(*parts) if parts else root


def afrispeech(listing: Path, root: Path) -> tuple[list[Clip], Path]:
    """The general-domain clips of an AfriSpeech-200 list file."""
    if not root.is_dir():
        raise SystemExit(f"{root} is not a folder. Give the folder the audio is under.")
    rows = read_rows(listing, ",")
    need(rows, listing, ("path", "transcript", "domain"))
    return [
        Clip(
            id=row.get("audio_id") or row["path"],
            speaker=(row.get("speaker_id") or "").strip() or f"clip:{row['path']}",
            audio=found_under(root, row["path"]),
            reference=row["transcript"],
            accent=given(row.get("accent")),
            gender=given(row.get("gender")),
            age=given(row.get("age_group")),
        )
        for row in rows
        # A row with no domain is not taken as general.
        if (row.get("domain") or "").strip().lower() == "general"
    ], listing


def chosen(clips: list[Clip], limit: int | None, sample: int | None, seed: int) -> list[Clip]:
    """The first `limit` clips, or a random `sample` of them in the list's order."""
    if sample is not None:
        picked = set(random.Random(seed).sample(range(len(clips)), min(sample, len(clips))))
        clips = [clip for index, clip in enumerate(clips) if index in picked]
    return clips[:limit] if limit is not None else clips


def ffmpeg_arguments(source: Path, to: Path) -> list[str]:
    """The first sound track of a local file as 16 kHz mono 16-bit WAV, read whole."""
    return [
        voice.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-protocol_whitelist", "file", "-i", str(source),
        "-map", "0:a:0", "-ac", "1", "-ar", str(voice.SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "wav", "-y", str(to),
    ]  # fmt: skip


class Reader:
    """Reads a clip as the app does, with `voice.Voice`'s way of calling a tool."""

    def __init__(
        self,
        whisper_model: Path,
        run: voice.Runner = subprocess.run,
        server: Any = None,
    ) -> None:
        self.whisper_model = whisper_model
        # Only ffmpeg is run through the Voice: no Piper voice is loaded.
        self.tools = voice.Voice(whisper_model, Path("unused"), run=run)
        # The app's engine, kept running for the whole run.
        self.server = server if server is not None else voice.WhisperServer(whisper_model)

    def missing(self) -> list[str]:
        return [
            name
            for name, there in (
                (voice.FFMPEG, voice.on_path(voice.FFMPEG)),
                (voice.WHISPER_SERVER, voice.on_path(voice.WHISPER_SERVER)),
                (str(self.whisper_model), self.whisper_model.is_file()),
            )
            if not there
        ]

    def read(self, audio: Path) -> dict[str, Any]:
        """`text`, the `seconds` it took, the `audio_seconds` and whether it was `silent`."""
        if not audio.is_file():
            raise voice.Unreadable("audio_missing", "The audio file is not there.")
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="wer-") as folder:
            wav = Path(folder) / "speech.wav"
            converted = self.tools.call(ffmpeg_arguments(audio, wav), voice.FFMPEG_TIMEOUT_S)
            if converted is None or not wav.is_file():
                raise voice.Unreadable("audio_unreadable", "ffmpeg could not read the clip.")
            audio_seconds, silent = voice.heard(wav)
            text = ""
            if not silent:
                text = voice.clean(self.server.read(wav))
        return {
            "text": text,
            "seconds": round(time.perf_counter() - started, 3),
            "audio_seconds": round(audio_seconds, 3),
            "silent": silent,
        }


def scored(clip: Clip, heard: dict[str, Any]) -> dict[str, Any]:
    """The row of a clip that was read."""
    reference, hypothesis = normalise(clip.reference), normalise(heard["text"])
    counts = jiwer.process_words(reference, hypothesis)
    return {
        "reference_normalised": reference,
        "hypothesis": heard["text"],
        "hypothesis_normalised": hypothesis,
        "reference_words": len(reference.split()),
        "substitutions": counts.substitutions,
        "deletions": counts.deletions,
        "insertions": counts.insertions,
        "hits": counts.hits,
        "seconds": heard["seconds"],
        "audio_seconds": heard["audio_seconds"],
        "silent": heard["silent"],
        "over_app_limit": heard["audio_seconds"] > voice.MAX_AUDIO_SECONDS,
    }


def row_of(clip: Clip, reader: Reader, earlier: list[str] | None = None) -> dict[str, Any]:
    """The row of a clip. `earlier` are the reasons it failed on earlier tries."""
    row: dict[str, Any] = {
        "id": clip.id,
        "speaker": clip.speaker,
        "accent": clip.accent,
        "gender": clip.gender,
        "age": clip.age,
        "reference": clip.reference,
    }
    if earlier:
        row["earlier_failures"] = earlier
    if not normalise(clip.reference):
        return row | {"left_out": "empty_reference"}
    try:
        heard = reader.read(clip.audio)
    except voice.VoiceError as error:
        return row | {"failed": error.code}
    return row | scored(clip, heard)


def tidy(rows_file: Path) -> None:
    """Drop a last line a stop left half-written, so that the next row starts on its own."""
    if not rows_file.exists():
        return
    text = rows_file.read_text("utf-8")
    if text and not text.endswith("\n"):
        kept = text[: text.rfind("\n") + 1]
        print(f"The last line of {rows_file} was half-written and is dropped.", flush=True)
        rows_file.write_text(kept, "utf-8")


def load(rows_file: Path) -> list[dict[str, Any]]:
    """Every row of the file. A last line that is not whole JSON is skipped with a message;
    any other line that is not stops."""
    if not rows_file.exists():
        return []
    lines = [line for line in rows_file.read_text("utf-8").splitlines() if line]
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number < len(lines):
                raise SystemExit(f"Line {number} of {rows_file} is not JSON.") from None
            print(f"The last line of {rows_file} is half-written and is skipped.", flush=True)
    return rows


def latest_by(
    rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], str]
) -> list[dict[str, Any]]:
    """The last row of each key, in the order the last rows were written."""
    last: dict[str, dict[str, Any]] = {}
    for row in rows:
        last.pop(key(row), None)
        last[key(row)] = row
    return list(last.values())


def latest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last row of each clip."""
    return latest_by(rows, lambda row: str(row["id"]))


def interval(
    errors: np.ndarray, words: np.ndarray, speakers: list[str], seed: int = BOOTSTRAP_SEED
) -> list[float]:
    """A 95% percentile bootstrap interval of errors over words, resampling speakers with
    all their clips. An empty list for fewer than two speakers, where resampling gives back the one
    speaker every time and the interval would be a point."""
    if len(words) == 0:
        return []
    index = {name: n for n, name in enumerate(dict.fromkeys(speakers))}
    if len(index) < 2:
        return []
    of = np.array([index[name] for name in speakers])
    by_errors = np.bincount(of, weights=errors, minlength=len(index))
    by_words = np.bincount(of, weights=words, minlength=len(index))
    rng = np.random.default_rng(seed)
    rates = np.empty(RESAMPLES)
    for n in range(RESAMPLES):
        picked = rng.integers(0, len(index), len(index))
        total = by_words[picked].sum()
        rates[n] = by_errors[picked].sum() / total if total else np.nan
    low, high = np.nanpercentile(rates, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = np.array([r["substitutions"] + r["deletions"] + r["insertions"] for r in rows])
    words = np.array([r["reference_words"] for r in rows])
    speakers = [r["speaker"] for r in rows]
    total = int(words.sum())
    return {
        "clips": len(rows),
        "speakers": len(set(speakers)),
        "reference_words": total,
        "errors": int(errors.sum()),
        "substitutions": sum(r["substitutions"] for r in rows),
        "deletions": sum(r["deletions"] for r in rows),
        "insertions": sum(r["insertions"] for r in rows),
        "word_error_rate": round(int(errors.sum()) / total, 4) if total else None,
        "interval_95": interval(errors, words, speakers),
    }


def summarise(rows: list[dict[str, Any]], at: str | None) -> dict[str, Any]:
    rows = latest(rows)
    read = [row for row in rows if "reference_words" in row]
    by: dict[str, dict[str, list[dict[str, Any]]]] = {"accent": defaultdict(list)}
    by["gender"] = defaultdict(list)
    for row in read:
        for key in by:
            by[key][row[key]].append(row)
    seconds = [row["seconds"] for row in read]
    return {
        "summarised_at_commit": at,
        "bootstrap": {"over": "speakers", "resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        "clips_in_rows": len(rows),
        "overall": rate(read),
        # The app's silence gate turns away quiet recordings before whisper reads them; such
        # a clip counts as wholly deleted. The rate without them, beside it, says how much
        # of the overall rate that is.
        "taken_as_silence_words": sum(row["reference_words"] for row in read if row["silent"]),
        "overall_without_taken_as_silence": rate([row for row in read if not row["silent"]]),
        # The app turns away a recording over its length limit; the whole clip is read here
        # all the same. The rate without those clips, beside it, says how much they weigh.
        "over_app_limit_words": sum(
            row["reference_words"] for row in read if row["over_app_limit"]
        ),
        "overall_without_over_app_limit": rate([row for row in read if not row["over_app_limit"]]),
        "by_accent": {
            name: rate(group)
            for name, group in sorted(by["accent"].items(), key=lambda kv: (-len(kv[1]), kv[0]))
        },
        "by_gender": {name: rate(group) for name, group in sorted(by["gender"].items())},
        "failed": dict(Counter(row["failed"] for row in rows if "failed" in row)),
        "left_out": dict(Counter(row["left_out"] for row in rows if "left_out" in row)),
        "taken_as_silence": sum(1 for row in read if row["silent"]),
        "over_app_limit": sum(1 for row in read if row["over_app_limit"]),
        "seconds_a_clip": {
            "median": round(float(np.median(seconds)), 3) if seconds else None,
            "total": round(float(sum(seconds)), 1),
        },
        "read_with": [
            "Word error rate is errors over reference words, summed over clips.",
            (
                "The interval resamples speakers with all their clips; a group of few "
                "speakers has a wide interval, and a group of one speaker none."
            ),
            "Failed clips (their last try) are left out of the rate and counted under `failed`.",
            "Numbers are not spelt out: '50' against 'fifty' is an error.",
            "An accent is the set's own label; 'not given' is speakers who gave none.",
            (
                "A clip the app's silence gate takes as silence is never read by whisper and "
                "counts as wholly deleted; some such clips hold quiet speech."
            ),
            (
                "Insertions include whisper repeating itself and writing text that was not "
                "said; substitutions, deletions and insertions are given beside each rate."
            ),
            (
                "A clip over the app's 30-second limit is read whole and counted in `overall`; "
                "the app would refuse it; `overall_without_over_app_limit` leaves those clips "
                "out."
            ),
            "seconds_a_clip includes ffmpeg and is not a latency.",
        ],
    }


def show(summary: dict[str, Any], top: int = 15) -> None:
    def line(name: str, part: dict[str, Any]) -> str:
        wer = part["word_error_rate"]
        shown = "n/a" if wer is None else f"{wer:.3f}"
        span = part["interval_95"]
        around = f" ({span[0]:.3f} to {span[1]:.3f})" if span else ""
        return (
            f"{name[:40]:40s} {part['clips']:7d} {part['speakers']:8d} "
            f"{part['reference_words']:9d}  {shown}{around}"
        )

    print(f"{'':40s} {'clips':>7s} {'speakers':>8s} {'words':>9s}  word error rate (95% interval)")
    print(line("all", summary["overall"]))
    for name, part in list(summary["by_accent"].items())[:top]:
        print(line(name, part))
    if len(summary["by_accent"]) > top:
        print(f"... {len(summary['by_accent']) - top} more accents in summary.json")
    print(
        f"failed: {summary['failed'] or 'none'}; left out: {summary['left_out'] or 'none'}; "
        f"taken as silence: {summary['taken_as_silence']}; over the app's 30 s: "
        f"{summary['over_app_limit']}"
    )


# The temperature increment is not an option of whisper-server, so it is not recorded;
# with fallback on, the entropy and log-probability thresholds decide when it is used.
DECODING_OPTIONS = (
    "--beam-size",
    "--best-of",
    "--no-fallback",
    "--entropy-thold",
    "--logprob-thold",
)


def decoding_defaults() -> dict[str, str] | None:
    """The decoding settings whisper-server uses when not given them, as its `--help` prints
    them for the version installed (they are not passed, so they are the version's)."""
    try:
        done = subprocess.run(
            [voice.WHISPER_SERVER, "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    found = {}
    for line in (done.stdout + done.stderr).splitlines():
        for option in DECODING_OPTIONS:
            match = re.search(re.escape(option) + r"\b[^\[]*\[\s*([^\]]+?)\s*\]", line)
            if match:
                found[option.lstrip("-")] = match.group(1)
    return found or None


def first_line(arguments: list[str]) -> str | None:
    try:
        done = subprocess.run(arguments, capture_output=True, text=True, timeout=20, check=False)
    except OSError, subprocess.TimeoutExpired:
        return None
    lines = (done.stdout + done.stderr).strip().splitlines()
    return lines[0] if lines else None


def each(clips: list[Clip], read: set[str]) -> Iterator[Clip]:
    for clip in clips:
        if clip.id not in read:
            yield clip


def parser() -> argparse.ArgumentParser:
    parse = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parse.add_argument("dataset", choices=("common-voice", "afrispeech"))
    parse.add_argument("--folder", type=data_path, help="Common Voice's English folder")
    parse.add_argument("--csv", type=data_path, help="AfriSpeech-200's test list file")
    parse.add_argument(
        "--audio-root", type=data_path, help="the folder AfriSpeech's audio is under"
    )
    parse.add_argument(
        "--whisper-model", type=data_path, default="data/models/whisper/ggml-small.bin"
    )
    parse.add_argument("--limit", type=int)
    parse.add_argument("--sample", type=int)
    parse.add_argument("--seed", type=int, default=0)
    parse.add_argument("--out", type=data_path)
    parse.add_argument("--dry-run", action="store_true", help="count clips; run no tool")
    parse.add_argument("--summarise-only", action="store_true")
    return parse


def main(
    argv: list[str] | None = None, run: voice.Runner = subprocess.run, server: Any = None
) -> None:
    args = parser().parse_args(argv)
    if args.dataset == "common-voice":
        if args.folder is None:
            raise SystemExit("Give --folder, Common Voice's English folder.")
        if not args.folder.is_dir():
            raise SystemExit(f"{args.folder} is not a folder. Is the drive connected?")
        clips, listing = common_voice(args.folder)
    else:
        if args.csv is None or args.audio_root is None:
            raise SystemExit("Give --csv, the test split's list, and --audio-root.")
        clips, listing = afrispeech(args.csv, args.audio_root)
    clips = chosen(clips, args.limit, args.sample, args.seed)
    if args.dry_run:
        missing = sum(1 for clip in clips if not clip.audio.is_file())
        accents = Counter(clip.accent for clip in clips)
        print(f"{len(clips)} clips from {listing}; {missing} audio files missing.")
        for name, count in accents.most_common(15):
            print(f"{count:7d}  {name}")
        return
    if args.out is None:
        raise SystemExit("Give --out, the run folder, or --dry-run.")
    rows_file = args.out / "rows.jsonl"
    at = provenance.commit()
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This code is not at a commit with nothing changed, so the readings could not be "
            "traced to the code that made them. Commit first, or use --dry-run."
        )
    if args.summarise_only:
        rows = load(rows_file)
        if not rows:
            raise SystemExit(f"{rows_file} has no rows.")
        summary = summarise(rows, at)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        show(summary)
        return
    reader = Reader(args.whisper_model, run=run, server=server)
    missing_tools = reader.missing()
    if missing_tools:
        raise SystemExit(f"Speech to text is not set up. Missing: {', '.join(missing_tools)}.")
    tidy(rows_file)
    rows = load(rows_file)
    last = {row["id"]: row for row in latest(rows)}
    read = {clip_id for clip_id, row in last.items() if "failed" not in row}
    failures: dict[str, list[str]] = {}
    for row in rows:
        if "failed" in row:
            failures.setdefault(row["id"], []).append(row["failed"])
    provenance.record(
        args.out,
        models={},
        inputs={"list": listing, "whisper_model": args.whisper_model},
        settings={
            "dataset": args.dataset,
            "folder": str(args.folder) if args.folder else None,
            "csv": str(args.csv) if args.csv else None,
            "audio_root": str(args.audio_root) if args.audio_root else None,
            "domain": "general" if args.dataset == "afrispeech" else None,
            "limit": args.limit,
            "sample": args.sample,
            "seed": args.seed,
            "normaliser": NORMALISER,
            "ffmpeg_arguments": ffmpeg_arguments(Path("CLIP"), Path("WAV")),
            "engine_arguments": voice.server_arguments(Path("MODEL"), 0),
            "engine_decoding_defaults": decoding_defaults(),
            "engine_request": {"temperature": "0.0", "response_format": "json"},
            "silent_below": voice.SILENT_BELOW,
        },
        rows_already=len(rows),
    )
    # What it ran on: `record` reads that only from an Ollama server, so it is kept apart.
    environment_file = args.out / "environment.json"
    if not environment_file.exists():
        environment_file.write_text(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "ffmpeg": first_line([voice.FFMPEG, "-version"]),
                    # whisper-server has no version option: read from where it is installed.
                    "speech_engine": voice.engine_version(),
                    "packages": {
                        name: importlib.metadata.version(name) for name in ("jiwer", "numpy")
                    },
                    "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
                    "started": dt.datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            )
            + "\n",
            "utf-8",
        )
    todo = len(clips) - len(read & {clip.id for clip in clips})
    print(f"{len(clips)} clips, {todo} to read.", flush=True)
    try:
        with rows_file.open("a", encoding="utf-8") as out:
            for count, clip in enumerate(each(clips, read), start=1):
                row = row_of(clip, reader, failures.get(clip.id))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if count % 100 == 0:
                    print(f"{count} of {todo}", flush=True)
    finally:
        reader.server.stop()
    summary = summarise(load(rows_file), at)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    show(summary)


if __name__ == "__main__":
    main(sys.argv[1:])
