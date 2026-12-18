"""`scripts/extract_common_voice_test.py` on a tiny archive laid out like Common Voice 28.0."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import extract_common_voice_test as extract
import pytest

TOP = "cv-corpus-28.0-2026-12-04"


def archive(
    tmp_path: Path,
    members: list[tuple[str, bytes]],
    links: list[tuple[str, bytes, str]] | None = None,
) -> Path:
    """A gzipped tar of `members` (name, content), then `links` (name, type, target)."""
    path = tmp_path / "cv.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, kind, target in links or []:
            info = tarfile.TarInfo(name)
            info.type, info.linkname = kind, target
            tar.addfile(info)
    return path


TSV = b'client_id\tpath\tsentence\naa\tcommon_voice_en_2.mp3\tShe said "hi".\nbb\tcommon_voice_en_9.mp3\tGone.\n'


def test_only_the_test_list_and_its_clips_are_written(tmp_path: Path) -> None:
    path = archive(
        tmp_path,
        [
            (f"{TOP}/en/README.md", b"readme"),
            (f"{TOP}/en/dev.tsv", b"client_id\tpath\tsentence\n"),
            (f"{TOP}/en/test.tsv", TSV),
            (f"{TOP}/en/clips/common_voice_en_1.mp3", b"one"),
            (f"{TOP}/en/clips/common_voice_en_2.mp3", b"two"),
        ],
    )
    out = tmp_path / "test"
    found = extract.extract(path, out)
    assert (out / "test.tsv").read_bytes() == TSV
    assert sorted(p.name for p in (out / "clips").iterdir()) == ["common_voice_en_2.mp3"]
    assert (found["listed"], found["written"], found["missing"]) == (
        2,
        1,
        ["common_voice_en_9.mp3"],
    )
    record = json.loads((out / "extracted.json").read_text())
    assert record["archive"] == "cv.tar.gz" and record["archive_bytes"] == path.stat().st_size
    assert record["test_tsv_sha256"] == hashlib.sha256(TSV).hexdigest()
    assert not (tmp_path / "test.part").exists()
    with pytest.raises(SystemExit, match="not written over"):
        extract.extract(path, out)


def test_a_part_folder_left_by_a_stop_is_not_written_over(tmp_path: Path) -> None:
    path = archive(tmp_path, [(f"{TOP}/en/test.tsv", TSV)])
    (tmp_path / "test.part").mkdir()
    with pytest.raises(SystemExit, match="test.part is already there"):
        extract.extract(path, tmp_path / "test")


def test_unsafe_members_are_never_written(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("kept")
    path = archive(
        tmp_path,
        [
            (f"{TOP}/en/test.tsv", TSV),
            (f"{TOP}/../en/clips/common_voice_en_2.mp3", b"escaped"),
            (f"{TOP}/fr/clips/common_voice_en_2.mp3", b"french"),
        ],
        links=[
            (f"{TOP}/en/clips/common_voice_en_2.mp3", tarfile.SYMTYPE, str(secret)),
            (f"{TOP}/en/clips/common_voice_en_9.mp3", tarfile.LNKTYPE, str(secret)),
        ],
    )
    out = tmp_path / "out"
    found = extract.extract(path, out)
    assert found["written"] == 0
    assert list((out / "clips").iterdir()) == []
    assert not (tmp_path / "en").exists() and secret.read_text() == "kept"


def test_a_clip_before_the_list_stops(tmp_path: Path) -> None:
    path = archive(
        tmp_path,
        [(f"{TOP}/en/clips/common_voice_en_2.mp3", b"two"), (f"{TOP}/en/test.tsv", TSV)],
    )
    with pytest.raises(SystemExit, match="came before test.tsv"):
        extract.extract(path, tmp_path / "out")


def test_a_missing_archive_or_list_stops(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="is not there"):
        extract.extract(tmp_path / "gone.tar.gz", tmp_path / "out")
    path = archive(tmp_path, [(f"{TOP}/en/README.md", b"x")])
    with pytest.raises(SystemExit, match="no en/test.tsv"):
        extract.extract(path, tmp_path / "out2")
