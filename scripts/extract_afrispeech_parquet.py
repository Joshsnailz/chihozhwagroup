"""Write AfriSpeech-200's test split from parquet files into the layout `measure_wer.py` reads.

    uv run python scripts/extract_afrispeech_parquet.py \
        "/Volumes/JOSH SSD/chihozhwagroup-data/external/afrispeech-200-evie-8/test-parquet" \
        --revision cafdc16d1e1dcfcd2b599c00b1ea44d5624db08f \
        --out "/Volumes/JOSH SSD/chihozhwagroup-data/external/afrispeech-200-evie-8/test"

The folder is outside the data folder (`data/...` means inside `CHIHOZHWA_DATA_DIR`), so it
is given as a full path.

The copy of AfriSpeech-200 used here is the parquet re-upload `evie-8/afrispeech-200` on
Hugging Face, not Intron Health's own repository (`intronhealth/afrispeech-200`), whose
files need access granted by its owners. The copy's rows carry the original's fields
(`speaker_id`, `path`, `audio_id`, `transcript`, `age_group`, `gender`, `accent`,
`domain`, `country`, `duration`) with the audio held inside each row. Against the original's
card its train and dev splits are 181 and 4 clips short (57,819 against 58,000; 3,227
against 3,231); the card gives no test count, so whether the test split is whole cannot be
checked from here.

The files are named `test-<index>-of-<total>.parquet`. Nothing is written unless every index
from 0 to total - 1 is there, all name one total, no other `test-*.parquet` file is there,
and every file's footer opens (a file still downloading does not), so a part of the split is
never taken for the whole. Every row of every file is then read. Its audio bytes are written
to `OUT/audio/<path>` and its other fields to one row of `OUT/test.csv`, so that
`measure_wer.py afrispeech --csv OUT/test.csv --audio-root OUT/audio` reads it. The domain
filter (`general` only) is the WER script's, not this one's: every row is written.

A `path` is written only when it is relative, has no `..` part and no empty part, so a file
cannot land outside `OUT/audio`. A row with no audio bytes, an unsafe path, or a path seen
before (compared without case, since the drive may not tell case apart) is not written, and
is counted by its reason in `OUT/extracted.json`. That file also holds the dataset revision
given with `--revision`, the shards expected and found, the sha256 of each parquet file
read, how many rows each held, how many were written, and the sha256 of `test.csv`.

A path that uses an earlier file's path as a folder is not handled: the run ends with an
uncaught error and leaves `OUT.part`, to be removed before a second run. This copy has no
such path (all 6,318 are `<id>/<id>.wav`, none repeated).

The files are written into `OUT.part`, renamed to `OUT` only when every file has been read,
so an `OUT` that exists is whole. An existing `OUT` or `OUT.part` is not written over. The
parquet files are only read. `pyarrow` is declared in the `voice` dependency group.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from chihozhwagroup.config import data_path

FIELDS = (
    "speaker_id", "path", "audio_id", "transcript", "age_group",
    "gender", "accent", "domain", "country", "duration",
)  # fmt: skip


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(path: str) -> PurePosixPath | None:
    """A relative path with no `..` and no empty part, or None."""
    if not path or path.startswith("/") or "\\" in path:
        return None
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return PurePosixPath(*parts)


SHARD = re.compile(r"test-(\d+)-of-(\d+)\.parquet")


def whole_split(folder: Path) -> tuple[list[Path], int]:
    """Every shard of the split, in order, or a stop that says what is missing."""
    files = sorted(folder.glob("test-*.parquet"))
    if not files:
        raise SystemExit(f"No test-*.parquet files in {folder}. Is the drive connected?")
    named = [(file, SHARD.fullmatch(file.name)) for file in files]
    stray = [file.name for file, match in named if match is None]
    if stray:
        raise SystemExit(f"Files not named test-<index>-of-<total>.parquet: {', '.join(stray)}")
    totals = {int(match.group(2)) for _, match in named if match}
    if len(totals) != 1:
        raise SystemExit(f"The files name more than one total: {sorted(totals)}")
    total = totals.pop()
    found = sorted(int(match.group(1)) for _, match in named if match)
    if found != list(range(total)):
        missing = sorted(set(range(total)) - set(found))
        raise SystemExit(
            f"{len(found)} of {total} shards found; missing indices {missing}. "
            "Is the download finished?"
        )
    for file in files:
        try:
            _ = pq.ParquetFile(file).metadata
        except (pa.ArrowInvalid, OSError) as error:
            raise SystemExit(
                f"{file.name} does not open as parquet ({error}). Is the download finished?"
            ) from None
    return files, total


def extract(folder: Path, out: Path, revision: str) -> dict[str, Any]:
    files, total = whole_split(folder)
    part = out.with_name(out.name + ".part")
    for existing in (out, part):
        if existing.exists():
            raise SystemExit(f"{existing} exists; it is not written over. Remove it first.")
    audio = part / "audio"
    audio.mkdir(parents=True)
    seen: set[str] = set()
    skipped: dict[str, int] = {"no_audio": 0, "unsafe_path": 0, "path_seen_before": 0}
    read: list[dict[str, Any]] = []
    written = 0
    with (part / "test.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for file in files:
            table = pq.read_table(file)
            missing = [name for name in (*FIELDS, "audio") if name not in table.column_names]
            if missing:
                raise SystemExit(f"{file.name} has no column {', '.join(missing)}.")
            rows = table.to_pylist()
            read.append({"file": file.name, "sha256": sha256(file), "rows": len(rows)})
            for row in rows:
                where = safe(str(row["path"] or ""))
                sound = (row["audio"] or {}).get("bytes")
                if where is None:
                    skipped["unsafe_path"] += 1
                    continue
                if not sound:
                    skipped["no_audio"] += 1
                    continue
                if str(where).lower() in seen:
                    skipped["path_seen_before"] += 1
                    continue
                seen.add(str(where).lower())
                target = audio.joinpath(*where.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(sound)
                writer.writerow({name: row[name] for name in FIELDS})
                written += 1
    record = {
        "source": "Hugging Face dataset evie-8/afrispeech-200, split test",
        "revision": revision,
        "shards_expected": total,
        "shards_found": len(files),
        "files": read,
        "rows_read": sum(entry["rows"] for entry in read),
        "rows_written": written,
        "not_written": skipped,
        "test_csv_sha256": sha256(part / "test.csv"),
    }
    (part / "extracted.json").write_text(json.dumps(record, indent=2) + "\n", "utf-8")
    part.rename(out)
    return record


def main(argv: list[str] | None = None) -> None:
    parse = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parse.add_argument("folder", type=data_path, help="the folder holding test-*.parquet")
    parse.add_argument("--out", type=data_path, required=True)
    parse.add_argument("--revision", required=True, help="the dataset revision downloaded")
    args = parse.parse_args(argv)
    record = extract(args.folder, args.out, args.revision)
    print(
        f"{record['rows_written']} of {record['rows_read']} rows written to {args.out}; "
        f"not written: {record['not_written']}"
    )


if __name__ == "__main__":
    main()
