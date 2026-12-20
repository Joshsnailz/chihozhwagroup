"""`scripts/extract_afrispeech_parquet.py` on tiny made-up parquet files."""

import csv
import json
from pathlib import Path
from typing import Any

import extract_afrispeech_parquet as extract
import measure_wer
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REV = "abc123"


def row(path: str, sound: bytes | None, domain: str = "general") -> dict[str, Any]:
    return {
        "speaker_id": "spk-1", "path": path, "audio_id": path.removesuffix(".wav"),
        "audio": {"bytes": sound, "path": path}, "transcript": "hello there",
        "age_group": "19-25", "gender": "Female", "accent": "setswana",
        "domain": domain, "country": "BW", "duration": 1.5,
    }  # fmt: skip


def write(folder: Path, name: str, rows: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / name)


def test_rows_are_written_in_the_layout_the_wer_script_reads(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00002.parquet", [row("a/1.wav", b"one"), row("a/2.wav", b"two")])
    write(source, "test-00001-of-00002.parquet", [row("b/3.wav", b"three", domain="clinical")])
    write(source, "dev-00000-of-00001.parquet", [row("c/4.wav", b"dev")])
    out = tmp_path / "test"
    record = extract.extract(source, out, REV)
    assert record["rows_read"] == 3 and record["rows_written"] == 3
    assert (out / "audio" / "a" / "1.wav").read_bytes() == b"one"
    assert (out / "audio" / "b" / "3.wav").read_bytes() == b"three"
    assert not (out / "audio" / "c").exists()
    with (out / "test.csv").open(encoding="utf-8") as handle:
        listed = list(csv.DictReader(handle))
    assert [r["path"] for r in listed] == ["a/1.wav", "a/2.wav", "b/3.wav"]
    assert {r["domain"] for r in listed} == {"general", "clinical"}
    assert tuple(listed[0]) == extract.FIELDS
    saved = json.loads((out / "extracted.json").read_text())
    assert saved["test_csv_sha256"] == extract.sha256(out / "test.csv")
    assert [f["rows"] for f in saved["files"]] == [2, 1]
    assert not out.with_name("test.part").exists()
    assert saved["revision"] == REV
    assert (saved["shards_expected"], saved["shards_found"]) == (2, 2)


def test_unsafe_empty_and_repeated_rows_are_counted_not_written(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(
        source,
        "test-00000-of-00001.parquet",
        [
            row("../escape.wav", b"x"),
            row("/abs.wav", b"x"),
            row("a//b.wav", b"x"),
            row("ok/1.wav", None),
            row("ok/2.wav", b"y"),
            row("ok/2.wav", b"z"),
        ],
    )
    out = tmp_path / "test"
    record = extract.extract(source, out, REV)
    assert record["rows_written"] == 1
    assert record["not_written"] == {"no_audio": 1, "unsafe_path": 3, "path_seen_before": 1}
    assert (out / "audio" / "ok" / "2.wav").read_bytes() == b"y"
    assert not (tmp_path / "escape.wav").exists()


def test_an_existing_output_or_part_folder_is_not_written_over(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00001.parquet", [row("a/1.wav", b"one")])
    (tmp_path / "test.part").mkdir()
    with pytest.raises(SystemExit, match="not written over"):
        extract.extract(source, tmp_path / "test", REV)


def test_a_folder_with_no_test_files_stops(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No test"):
        extract.extract(tmp_path, tmp_path / "test", REV)


def test_a_file_missing_a_field_stops(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    broken = row("a/1.wav", b"one")
    del broken["domain"]
    write(source, "test-00000-of-00001.parquet", [broken])
    with pytest.raises(SystemExit, match="domain"):
        extract.extract(source, tmp_path / "test", REV)


def test_a_missing_shard_stops_before_anything_is_written(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00003.parquet", [row("a/1.wav", b"one")])
    write(source, "test-00002-of-00003.parquet", [row("a/2.wav", b"two")])
    with pytest.raises(SystemExit, match=r"2 of 3 shards found; missing indices \[1\]"):
        extract.extract(source, tmp_path / "test", REV)
    assert not (tmp_path / "test.part").exists() and not (tmp_path / "test").exists()


def test_files_naming_two_totals_stop(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00002.parquet", [row("a/1.wav", b"one")])
    write(source, "test-00001-of-00003.parquet", [row("a/2.wav", b"two")])
    with pytest.raises(SystemExit, match="more than one total"):
        extract.extract(source, tmp_path / "test", REV)


def test_a_stray_file_name_stops(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00001.parquet", [row("a/1.wav", b"one")])
    write(source, "test-extra.parquet", [row("a/2.wav", b"two")])
    with pytest.raises(SystemExit, match="test-extra.parquet"):
        extract.extract(source, tmp_path / "test", REV)


def test_a_cut_off_shard_stops_with_a_message_and_writes_nothing(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00002.parquet", [row("a/1.wav", b"one")])
    write(source, "test-00001-of-00002.parquet", [row("a/2.wav", b"two")])
    whole = (source / "test-00001-of-00002.parquet").read_bytes()
    (source / "test-00001-of-00002.parquet").write_bytes(whole[: len(whole) // 2])
    with pytest.raises(SystemExit, match="test-00001-of-00002.parquet does not open"):
        extract.extract(source, tmp_path / "test", REV)
    assert not (tmp_path / "test.part").exists()


def test_paths_differing_only_in_case_are_one_file(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    write(source, "test-00000-of-00001.parquet", [row("a/X.wav", b"one"), row("A/x.wav", b"two")])
    record = extract.extract(source, tmp_path / "test", REV)
    assert record["rows_written"] == 1
    assert record["not_written"]["path_seen_before"] == 1


def test_the_wer_script_reads_what_is_written(tmp_path: Path) -> None:
    source = tmp_path / "parquet"
    awkward = row("a/1.wav", b"RIFF-one")
    awkward["transcript"] = 'Take 2, "twice" a day\nafter meals'
    write(
        source,
        "test-00000-of-00001.parquet",
        [awkward, row("b/2.wav", b"RIFF-two", domain="clinical")],
    )
    out = tmp_path / "test"
    extract.extract(source, out, REV)
    clips, _ = measure_wer.afrispeech(out / "test.csv", out / "audio")
    assert len(clips) == 1
    assert clips[0].reference == 'Take 2, "twice" a day\nafter meals'
    assert clips[0].audio is not None and clips[0].audio.read_bytes() == b"RIFF-one"
    assert clips[0].accent == "setswana"
