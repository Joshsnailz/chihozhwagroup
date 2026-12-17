"""The documentation's excerpts, links into the code and commands are checked against the repo."""

from pathlib import Path

from check_doc_excerpts import FILE_URL, check, main

SOURCE = '''import argparse


class Index:
    """Search."""

    def search(self, query: str, k: int = 5) -> list[str]:
        words = query.split()
        return words[:k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--limit", type=int)
'''

HEADING = f"[`src/chihozhwagroup/index.py`]({FILE_URL}src/chihozhwagroup/index.py)"
SEARCH = (
    "```python\n"
    "def search(self, query: str, k: int = 5) -> list[str]:\n"
    "    words = query.split()\n"
    "    return words[:k]\n"
    "```\n"
)


def page(text: str, tmp_path: Path) -> Path:
    package = tmp_path / "src" / "chihozhwagroup"
    package.mkdir(parents=True, exist_ok=True)
    (package / "index.py").write_text(SOURCE, encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "page.md").write_text(text, encoding="utf-8")
    return docs


def problems(text: str, tmp_path: Path) -> list[str]:
    return check(page(text, tmp_path), tmp_path)[2]


def test_an_excerpt_copied_from_its_source_passes(tmp_path: Path) -> None:
    docs = page(
        f"Some text.\n\n{HEADING} · `Index.search`\n\n{SEARCH}\n"
        "```text\nan unnamed block that is not Python is not checked\n```\n",
        tmp_path,
    )
    assert check(docs, tmp_path) == (1, 0, [])
    assert main(["--docs", str(docs), "--root", str(tmp_path)]) == 0


def test_an_excerpt_indented_inside_an_admonition_passes(tmp_path: Path) -> None:
    indented = "".join(f"    {line}\n" for line in f"{HEADING}\n\n{SEARCH}".splitlines())
    assert problems(f'!!! note "Search"\n\n{indented}', tmp_path) == []


def test_an_excerpt_that_drifted_from_its_source_fails(tmp_path: Path) -> None:
    found = problems(
        f"{HEADING}\n\n```python\n"
        "def search(self, query: str, k: int = 10) -> list[str]:\n"
        "    return query.split()[:k]\n```\n",
        tmp_path,
    )
    assert len(found) == 1
    assert "not in src/chihozhwagroup/index.py as written" in found[0]


def test_lines_left_out_inside_an_excerpt_fail(tmp_path: Path) -> None:
    found = problems(
        f"{HEADING}\n\n```python\nclass Index:\n"
        "    def search(self, query: str, k: int = 5) -> list[str]:\n```\n",
        tmp_path,
    )
    assert len(found) == 1


def test_a_missing_file_a_wrong_address_and_an_anchor_fail(tmp_path: Path) -> None:
    found = problems(
        f"[`src/missing.py`]({FILE_URL}src/missing.py)\n\n```python\npass\n```\n\n"
        f"[`src/chihozhwagroup/index.py`]({FILE_URL}src/other.py)\n\n{SEARCH}\n"
        f"See [the index]({FILE_URL}src/chihozhwagroup/index.py#L7).\n",
        tmp_path,
    )
    assert len(found) == 3
    assert "src/missing.py does not exist" in found[0]
    assert "not https://" in found[1]
    assert "has an anchor" in found[2]


def test_python_with_no_source_line_fails(tmp_path: Path) -> None:
    found = problems("Here is some code.\n\n```python\nprint('made up')\n```\n", tmp_path)
    assert found == ["docs/page.md:3: a block of Python with no source line"]


def test_a_link_to_a_file_that_is_not_there_fails(tmp_path: Path) -> None:
    found = problems(
        f"Read [the index]({FILE_URL}src/chihozhwagroup/index.py) and "
        f"[the other]({FILE_URL}src/chihozhwagroup/gone.py).\n",
        tmp_path,
    )
    assert len(found) == 1
    assert "gone.py, which is not a file here" in found[0]


def test_commands_name_modules_and_options_that_exist(tmp_path: Path) -> None:
    docs = page(
        "```bash\nuv run python -m chihozhwagroup.index --out data/x --limit 5\n```\n",
        tmp_path,
    )
    assert check(docs, tmp_path) == (0, 1, [])
    found = problems(
        "```bash\n"
        "uv run python -m chihozhwagroup.index --out data/x --seed 3\n"
        "uv run python -m chihozhwagroup.nothing --out data/x\n"
        "uv run python scripts/nothing.py\n"
        "uv run pytest tests/test_nothing.py\n"
        "```\n",
        tmp_path,
    )
    assert len(found) == 4
    assert "has no option --seed" in found[0]
    assert "src/chihozhwagroup/nothing.py does not exist" in found[1]
    assert "scripts/nothing.py does not exist" in found[2]
    assert "tests/test_nothing.py does not exist" in found[3]


def test_a_command_split_over_lines_is_read_whole(tmp_path: Path) -> None:
    found = problems(
        "```bash\nuv run python -m chihozhwagroup.index \\\n  --out data/x \\\n  --seed 3\n```\n",
        tmp_path,
    )
    assert len(found) == 1
    assert "has no option --seed" in found[0]
