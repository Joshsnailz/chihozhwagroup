"""Fetch the two voice models from Hugging Face into folders `voice.py` can read.

    uv run python scripts/fetch_voice_models.py

- `data/models/whisper/`: `ggml-small.bin`, the multilingual small Whisper model in
  whisper.cpp's format (about 466 MB), from `ggerganov/whisper.cpp`.
- `data/models/piper/`: `en_GB-alba-medium.onnx`, its `.onnx.json` and its `MODEL_CARD`
  (about 63 MB), one British English voice from `rhasspy/piper-voices`.

Beside the files of each a `SOURCE` note is written: the repository, the revision, the
day, each file's path there and its sha256, and the licence as the fetched files state it.
The licence lines are copied from what was fetched (the `license:` line at the top of the
repository's `README.md`, and for the voice the dataset lines of its `MODEL_CARD`), never
written from memory.

Each revision is a commit of its repository, so the same command fetches the same files
later; the hashes in the note say whether it did. Where the host gives a sha256 for a
file, a fetch that does not come to it is stopped.

A fetch that is cut off can be run again: a file is written as `NAME.part` in a folder
`FOLDER.part` and goes on from the bytes already there. The folder holds a `REVISION` file
naming the revision it is being filled from, and a run for another revision stops rather
than mix the files of two in a folder whose note names one. The folder takes its name only
once every file is whole and the note is written, and a folder that exists is not written
over. Nothing fetched is put in this repository: the folders belong on the data drive, and
each model's licence is its own.
"""

import argparse
import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from chihozhwagroup.config import data_path

HOST = "https://huggingface.co"
# The name the host is given for this program. Nothing about the machine or its user.
CLIENT = "model-fetch"
PIECE = 1 << 20


@dataclass(frozen=True)
class Source:
    folder: str
    repository: str
    revision: str
    # The name each file is kept under, and its path in the repository.
    files: dict[str, str]
    # A kept file whose licence lines are copied into the note beside the repository's.
    card: str | None = None


WHISPER = Source(
    folder="whisper",
    repository="ggerganov/whisper.cpp",
    revision="5359861c739e955e79d9a303bcbc70fb988958b1",
    files={"ggml-small.bin": "ggml-small.bin"},
)
PIPER = Source(
    folder="piper",
    repository="rhasspy/piper-voices",
    revision="58a8b9408e89ae616f72cdef2df05ebce43aa58d",
    files={
        "en_GB-alba-medium.onnx": "en/en_GB/alba/medium/en_GB-alba-medium.onnx",
        "en_GB-alba-medium.onnx.json": "en/en_GB/alba/medium/en_GB-alba-medium.onnx.json",
        "MODEL_CARD": "en/en_GB/alba/medium/MODEL_CARD",
    },
    card="MODEL_CARD",
)


def hosts_hash(response: httpx.Response) -> str | None:
    """The sha256 the host gives for a large file, on the answer that redirects to it."""
    for answer in [*response.history, response]:
        tag = answer.headers.get("x-linked-etag", "").strip('"')
        if re.fullmatch(r"[0-9a-f]{64}", tag):
            return tag
    return None


def fetch_file(url: str, to: Path, client: httpx.Client) -> str:
    """Write the file at `url` to `to` and return its sha256, going on from `to.part`."""
    part = to.with_name(to.name + ".part")
    digest = hashlib.sha256()
    have = 0
    if part.exists():
        with part.open("rb") as handle:
            while piece := handle.read(PIECE):
                digest.update(piece)
                have += len(piece)
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", url, headers=headers) as response:
        expected = hosts_hash(response)
        if have and expected is None:
            # With no hash from the host a part cannot be checked, so it is not gone on from.
            part.unlink()
            return fetch_file(url, to, client)
        if response.status_code in (httpx.codes.OK, httpx.codes.PARTIAL_CONTENT):
            if response.status_code == httpx.codes.OK and have:
                # The host sent the whole file again, so the part is started again.
                digest, have = hashlib.sha256(), 0
            with part.open("ab" if have else "wb") as handle:
                # As the bytes arrive, so that a fetch cut off keeps all it was sent.
                for piece in response.iter_bytes():
                    digest.update(piece)
                    handle.write(piece)
        elif not (have and response.status_code == httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE):
            # That one answer to a part means nothing is left to send: the part is whole.
            raise SystemExit(f"The host gave {response.status_code} for {url}.")
    found = digest.hexdigest()
    if expected is not None and expected != found:
        part.unlink()
        raise SystemExit(
            f"{to.name} came to sha256 {found}, and the host says {expected}. "
            "The part was removed: run the command again."
        )
    part.rename(to)
    return found


def licence_line(readme: str) -> str:
    """The `license:` line of the block at the top of a repository's `README.md`."""
    block = re.match(r"---\n(.*?)\n---", readme, re.DOTALL)
    found = re.search(r"^license:.*$", block.group(1), re.MULTILINE) if block else None
    return found.group(0).strip() if found else "no license line in README.md"


def card_lines(card: str) -> list[str]:
    """The lines under a model card's `## Dataset` heading, as written."""
    section = re.search(r"^## Dataset\n(.*?)(?=^## |\Z)", card, re.DOTALL | re.MULTILINE)
    return (
        [line.strip() for line in section.group(1).splitlines() if line.strip()] if section else []
    )


def fetch(source: Source, revision: str, models: Path, client: httpx.Client, day: dt.date) -> str:
    """Write the folder and return its note."""
    out = models / source.folder
    if out.exists():
        raise SystemExit(f"{out} is already there, and is not written over.")
    part = out.with_name(out.name + ".part")
    # The revision the folder's files are from, so that a run for another stops.
    marker = part / "REVISION"
    if part.exists():
        held = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
        if held != revision:
            raise SystemExit(
                f"{part} holds files from revision {held or 'not recorded'}, not {revision}. "
                "Remove it and run the command again."
            )
    else:
        part.mkdir(parents=True)
        marker.write_text(revision + "\n", encoding="utf-8")
    base = f"{HOST}/{source.repository}/resolve/{revision}"
    lines = [f"repository: {source.repository}", f"revision: {revision}", f"fetched: {day}"]
    for name, path in source.files.items():
        to = part / name
        # A file made whole by an earlier run is read again for its hash, not fetched.
        if to.exists():
            with to.open("rb") as handle:
                found = hashlib.file_digest(handle, "sha256").hexdigest()
        else:
            found = fetch_file(f"{base}/{path}", to, client)
        lines.append(f"{name}: {path} sha256 {found}")
    readme = client.get(f"{base}/README.md")
    if readme.status_code != httpx.codes.OK:
        raise SystemExit(f"The host gave {readme.status_code} for {source.repository}'s README.md.")
    lines.append(f"licence, as the repository's README.md states it: {licence_line(readme.text)}")
    if source.card:
        stated = card_lines((part / source.card).read_text(encoding="utf-8"))
        lines.append(
            f"training data, as {source.card} states it: " + ("; ".join(stated) or "nothing")
        )
    note = "\n".join(lines) + "\n"
    (part / "SOURCE").write_text(note, encoding="utf-8")
    marker.unlink()
    part.rename(out)
    return note


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=data_path, default="data/models")
    parser.add_argument("--whisper-revision", default=WHISPER.revision)
    parser.add_argument("--piper-revision", default=PIPER.revision)
    parser.add_argument("--only", choices=[WHISPER.folder, PIPER.folder])
    args = parser.parse_args()
    wanted = [(WHISPER, args.whisper_revision), (PIPER, args.piper_revision)]
    headers = {"User-Agent": CLIENT}
    with httpx.Client(follow_redirects=True, timeout=600, headers=headers) as client:
        for source, revision in wanted:
            if args.only not in (None, source.folder):
                continue
            if (args.out / source.folder).exists():
                print(f"{args.out / source.folder} is already there, and is not written over.\n")
                continue
            print(fetch(source, revision, args.out, client, dt.date.today()))


if __name__ == "__main__":
    main()
