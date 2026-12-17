"""Check the documentation's code excerpts, links to the code and commands against the repo.

Three checks over every Markdown page under `docs/`:

1. Excerpts. An excerpt is a fenced code block whose nearest non-blank line above the
   opening fence is a source line: a link whose text is a path of this repository in
   backticks and whose address is that file on GitHub, optionally followed by a middle
   dot and what the excerpt is, such as

       [`src/chihozhwagroup/retrieval.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/retrieval.py) · `KeywordIndex.search`

   The block has to occur in that file line for line, after the indentation the block's
   lines share and the file's matching lines share are taken off, and with spaces at
   the ends of lines ignored. An excerpt is copied whole: no line may be left out or
   shortened inside it. A fenced block of Python with no source line above it fails,
   so code shown as Python is always code that is in the repository.
2. Links into the repository. A link to a file of this repository on GitHub names a
   file that exists here, with no line anchor (`#L12`), since line numbers move.
3. Commands. In a fenced block of shell (`bash`, `sh`, `shell`, `console`), each
   `python -m chihozhwagroup.NAME` or `python scripts/NAME.py` names a module or script
   that exists, and each `--option` given to it is written as `"--option"` in that
   file, so a page cannot give an option the command does not have. A path of the
   repository in such a block (under `src/`, `scripts/`, `tests/`, `facts/`,
   `regression/` or `migrations/`) has to exist.

    uv run python scripts/check_doc_excerpts.py

It prints each problem with the page and line, and exits 1 if there is any; otherwise
it says how many excerpts and commands were checked and exits 0. It needs only the
standard library, so the documentation workflow runs it without installing the project.
"""

import argparse
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/Joshsnailz/chihozhwagroup/"
FILE_URL = REPOSITORY + "blob/develop/"
SOURCE_LINE = re.compile(
    r"^\[`(?P<path>[A-Za-z0-9_./-]+)`\]\((?P<url>[^)\s]+)\)(?:\s*·\s*(?P<what>.+))?$"
)
FENCE = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})\s*(?P<info>[^\s`]*)")
REPO_LINK = re.compile(re.escape(REPOSITORY) + r"(?:blob|tree)/[^)\s>\"']*")
SHELL = ("bash", "sh", "shell", "console")
MODULE = re.compile(r"\bpython -m chihozhwagroup\.(?P<name>\w+)")
SCRIPT = re.compile(r"\bpython (?P<path>scripts/[\w-]+\.py)")
OPTION = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")
REPO_PATH = re.compile(
    r"(?<![\w/.-])(?:src|scripts|tests|facts|regression|migrations)/[\w./-]*[\w]"
)


@dataclass(frozen=True)
class Block:
    page: Path
    line: int
    info: str
    above: str
    # The number (from 0) of the line above the block that `above` is, or -1.
    above_number: int
    text: str


def normalise(lines: list[str]) -> list[str]:
    """The lines with trailing spaces and their shared indentation taken off."""
    return textwrap.dedent("\n".join(line.rstrip() for line in lines)).split("\n")


def closes(line: str, fence: str) -> bool:
    """Whether a line closes a block opened by `fence`: the same character, as many or more."""
    mark = line.strip()
    return len(mark) >= len(fence) and set(mark) == {fence[0]}


def blocks(lines: list[str], page: Path) -> tuple[list[Block], set[int]]:
    """Every fenced block on a page, and the numbers (from 0) of the lines inside fences."""
    found: list[Block] = []
    fenced: set[int] = set()
    index = 0
    while index < len(lines):
        opening = FENCE.match(lines[index])
        if not opening:
            index += 1
            continue
        fence = opening.group("fence")
        indent = len(opening.group("indent"))
        body: list[str] = []
        end = index + 1
        while end < len(lines) and not closes(lines[end], fence):
            line = lines[end]
            body.append(line[indent:] if line[:indent].isspace() else line)
            end += 1
        fenced.update(range(index, end + 1))
        above = index - 1
        while above >= 0 and not lines[above].strip():
            above -= 1
        found.append(
            Block(
                page,
                index + 1,
                opening.group("info").lower(),
                lines[above].strip() if above >= 0 else "",
                above,
                "\n".join(body),
            )
        )
        index = end + 1
    return found, fenced


def occurs(excerpt: str, source: str) -> bool:
    """Whether the excerpt's lines occur together, in order, in the source."""
    wanted = normalise(excerpt.split("\n"))
    while wanted and not wanted[-1]:
        wanted.pop()
    while wanted and not wanted[0]:
        wanted.pop(0)
    if not wanted:
        return False
    lines = source.splitlines()
    first = wanted[0].strip()
    for start in range(len(lines) - len(wanted) + 1):
        if lines[start].strip() != first:
            continue
        if normalise(lines[start : start + len(wanted)]) == wanted:
            return True
    return False


def link_problem(url: str, root: Path) -> str | None:
    """What is wrong with a link into the repository, or None."""
    if "#" in url:
        return f"{url} has an anchor; link to the file alone"
    kind, _, rest = url.removeprefix(REPOSITORY).partition("/")
    branch, _, path = rest.partition("/")
    if branch != "develop":
        return f"{url} does not point at the develop branch"
    target = root / path
    if kind == "blob" and not target.is_file():
        return f"{url} names {path}, which is not a file here"
    if kind == "tree" and not target.is_dir():
        return f"{url} names {path}, which is not a folder here"
    return None


def excerpt_problem(block: Block, root: Path) -> str | None:
    """What is wrong with an excerpt, or None. The block has a source line above it."""
    named = SOURCE_LINE.match(block.above)
    assert named is not None
    path, url = named.group("path"), named.group("url")
    if url != FILE_URL + path:
        return f"the excerpt's link is {url}, not {FILE_URL + path}"
    source = root / path
    if not source.is_file():
        return f"{path} does not exist"
    if not occurs(block.text, source.read_text(encoding="utf-8")):
        return f"the excerpt is not in {path} as written"
    return None


def command_problems(text: str, root: Path) -> tuple[int, list[str]]:
    """How many commands a block of shell holds, and what is wrong with them."""
    checked = 0
    problems: list[str] = []
    for line in text.replace("\\\n", " ").split("\n"):
        for path in REPO_PATH.findall(line):
            if not (root / path).exists():
                problems.append(f"{path} does not exist")
        found = MODULE.search(line) or SCRIPT.search(line)
        if not found:
            continue
        checked += 1
        if found.re is MODULE:
            target = Path("src/chihozhwagroup") / f"{found.group('name')}.py"
        else:
            target = Path(found.group("path"))
        if not (root / target).is_file():
            if f"{target} does not exist" not in problems:
                problems.append(f"{target} does not exist")
            continue
        source = (root / target).read_text(encoding="utf-8")
        for option in OPTION.findall(line[found.end() :]):
            if option != "--help" and f'"{option}"' not in source:
                problems.append(f"{target} has no option {option}")
    return checked, problems


def check(docs: Path, root: Path) -> tuple[int, int, list[str]]:
    """How many excerpts and commands were checked, and a message for each problem."""
    excerpts = commands = 0
    problems: list[str] = []
    for page in sorted(docs.rglob("*.md")):
        where = page.relative_to(root) if page.is_relative_to(root) else page
        lines = page.read_text(encoding="utf-8").splitlines()
        found, skipped = blocks(lines, page)
        for block in found:
            if SOURCE_LINE.match(block.above):
                # Its link is checked with the excerpt, and not again below.
                skipped.add(block.above_number)
                excerpts += 1
                problem = excerpt_problem(block, root)
                if problem:
                    problems.append(f"{where}:{block.line}: {problem}")
            elif block.info in ("python", "py"):
                problems.append(f"{where}:{block.line}: a block of Python with no source line")
            if block.info in SHELL:
                count, wrong = command_problems(block.text, root)
                commands += count
                problems += [f"{where}:{block.line}: {problem}" for problem in wrong]
        for number, line in enumerate(lines):
            if number in skipped:
                continue
            for url in REPO_LINK.findall(line):
                problem = link_problem(url, root)
                if problem:
                    problems.append(f"{where}:{number + 1}: {problem}")
    return excerpts, commands, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--root", type=Path, default=ROOT, help="where the source paths start")
    args = parser.parse_args(argv)
    excerpts, commands, problems = check(args.docs, args.root)
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} problems in {excerpts} excerpts, {commands} commands and links.")
        return 1
    print(f"All {excerpts} excerpts, {commands} commands and the links match the repository.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
