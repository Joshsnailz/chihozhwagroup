"""Take the English test split of a Common Voice archive out of it, and nothing else.

    uv run python scripts/extract_common_voice_test.py \
        "data/external/common-voice-28-en/common-voice-scripted-speech-28-0-englis-3810486b.tar.gz" \
        --out data/external/common-voice-28-en/test

The release is one gzipped tar of about 95 GB. A gzipped tar cannot be read from the middle,
so the archive is read once from start to end as a stream, and only `en/test.tsv` and the
clips it lists are written, as `OUT/test.tsv` and `OUT/clips/<name>.mp3`: the folder
`scripts/measure_wer.py common-voice --folder OUT` reads. Every other member is skipped as
it passes. In release 28.0 (`cv-corpus-28.0-2026-12-04/en/`) the `.tsv` files come before
the clips in the archive, which is what makes one pass enough; the script stops with a
message if a clip comes before `test.tsv`.

A member is written only when it is a regular file (not a link of either kind) whose name
is `test.tsv` or a clip named in it, directly under the English folder, with no `..` and no
leading `/` in its path. It is written by its base name into the folder, never by the path
the archive gives, so a member cannot be written outside it.

The files are written into `OUT.part` and the folder is renamed to `OUT` only when the pass
has ended, so an `OUT` that exists is whole. A `OUT.part` left by a stop is not resumed:
remove it and start again. `OUT/extracted.json` records the archive's name and size, the
sha256 of `test.tsv`, how many clips it lists and how many were written, and every listed
clip the archive did not hold. An existing `OUT` or `OUT.part` is not written over. The
archive is only read.

The pass reads the whole archive, which takes a long time and keeps the drive busy (not
measured; at the download's 34 MB/s it would be about 45 minutes, and decompression may be
slower). Run it when the machine is free.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

from chihozhwagroup.config import data_path


def listed_clips(tsv: bytes) -> set[str]:
    """The file names in the `path` column of a Common Voice list (tab-separated, unquoted)."""
    rows = csv.DictReader(io.StringIO(tsv.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
    if rows.fieldnames is None or "path" not in rows.fieldnames:
        raise SystemExit("test.tsv has no `path` column; the layout is not the one assumed.")
    return {row["path"] for row in rows if row["path"]}


def safe(parts: tuple[str, ...], name: str) -> bool:
    """A member path with no way out of the folder it names: no `..`, not absolute."""
    return ".." not in parts and not name.startswith("/")


def extract(archive: Path, out: Path, language: str = "en") -> dict[str, object]:
    if not archive.is_file():
        raise SystemExit(f"{archive} is not there. Is the drive connected?")
    part = out.with_name(out.name + ".part")
    for there in (out, part):
        if there.exists():
            raise SystemExit(f"{there} is already there, and is not written over.")
    wanted: set[str] | None = None
    written: set[str] = set()
    digest = ""
    (part / "clips").mkdir(parents=True)
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 2 or not safe(parts, member.name):
                continue
            if parts[-2] == language and parts[-1] == "test.tsv":
                handle = stream.extractfile(member)
                assert handle is not None
                tsv = handle.read()
                (part / "test.tsv").write_bytes(tsv)
                digest = hashlib.sha256(tsv).hexdigest()
                wanted = listed_clips(tsv)
                continue
            if len(parts) >= 3 and parts[-3] == language and parts[-2] == "clips":
                if wanted is None:
                    raise SystemExit(
                        "A clip came before test.tsv in the archive, so one pass cannot pick "
                        "the test clips. This archive's order is not the one this script "
                        f"was written for. Remove {part} before trying anything else."
                    )
                name = parts[-1]
                if name in wanted and name not in written:
                    handle = stream.extractfile(member)
                    assert handle is not None
                    (part / "clips" / name).write_bytes(handle.read())
                    written.add(name)
                    if len(written) % 1000 == 0:
                        print(f"{len(written)} of {len(wanted)} clips", flush=True)
    if wanted is None:
        raise SystemExit(f"The archive has no {language}/test.tsv. Remove {part}.")
    missing = sorted(wanted - written)
    found: dict[str, object] = {
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "language": language,
        "test_tsv_sha256": digest,
        "listed": len(wanted),
        "written": len(written),
        "missing": missing,
    }
    (part / "extracted.json").write_text(json.dumps(found, indent=2) + "\n", "utf-8")
    part.rename(out)
    print(f"{len(written)} of {len(wanted)} listed clips written to {out}.")
    if missing:
        print(f"Not in the archive: {len(missing)}, first {', '.join(missing[:5])}")
    return found


def main(argv: list[str] | None = None) -> None:
    parse = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parse.add_argument("archive", type=data_path)
    parse.add_argument("--out", type=data_path, required=True)
    parse.add_argument("--language", default="en")
    args = parse.parse_args(argv)
    extract(args.archive, args.out, args.language)


if __name__ == "__main__":
    main(sys.argv[1:])
