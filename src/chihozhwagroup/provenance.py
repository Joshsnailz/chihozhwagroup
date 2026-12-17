"""What produced a run: the models, the inputs, the settings and the code.

Each run folder gets a `run.json`. It is written when the run starts. When a run is
resumed, the record is made again and compared: if a model, an input file or a setting
is different, the run stops, because its earlier rows came from something else. The
commit is recorded and not compared, since code may be committed while a long run waits.

The scoring rule is part of the code, so rows added on a resume are scored by the rule
of the checkout that resumes. A run whose rows were scored again (`rescored_at`) is
resumed only from the commit that last scored them, with no changes in it: otherwise
its rows would stand under one mark and two rules.
"""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import httpx


def file_hash(path: Path) -> str:
    """The hash of a file, or of a folder: every file under it, by name and content.

    Hidden files are left out. The desktop writes them into a folder unasked, and a run
    must not look changed because of one.
    """
    digest = hashlib.sha256()
    if path.is_dir():
        digest.update(b"folder\n")
        for inner in sorted(p for p in path.rglob("*") if p.is_file()):
            name = inner.relative_to(path)
            if any(part.startswith(".") for part in name.parts):
                continue
            digest.update(f"{name.as_posix()}\0{file_hash(inner)}\n".encode())
        return digest.hexdigest()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_digests(names: list[str], base_url: str) -> dict[str, str]:
    """The digest Ollama holds for each model, so a re-pulled model is noticed."""
    tags = httpx.get(f"{base_url}/api/tags", timeout=30).json()["models"]
    held = {model["name"]: model["digest"] for model in tags}
    held |= {name.removesuffix(":latest"): digest for name, digest in held.items()}
    missing = [name for name in names if name not in held]
    if missing:
        raise SystemExit(f"Ollama does not have: {', '.join(missing)}. Pull it first.")
    return {name: held[name] for name in names}


def environment(base_url: str, models: dict[str, str]) -> dict[str, Any]:
    """What the run ran on. Recorded, and not compared on a resume."""
    tags = httpx.get(f"{base_url}/api/tags", timeout=30).json()["models"]
    return {
        "python": platform.python_version(),
        "ollama": httpx.get(f"{base_url}/api/version", timeout=30).json().get("version"),
        "quantisation": {
            model["name"]: model.get("details", {}).get("quantization_level")
            for model in tags
            if model["name"] in models or model["name"].removesuffix(":latest") in models
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "httpx",
                "bm25s",
                "numpy",
                "onnxruntime",
                "tokenizers",
                # The app's customer API and its database: the support app's runs go
                # through them.
                "fastapi",
                "pydantic",
                "sqlalchemy",
                "psycopg",
            )
        },
    }


def mark_rescored(out_dir: Path, name: str = "run.json") -> dict[str, Any] | None:
    """Note in the run's record that its rows were scored again by the rules at this commit.

    The rows are still the run's; the scores no longer come from the commit that made
    them. The note lives in the record so that a comparison of two runs carries it.
    """
    file = out_dir / name
    if not file.exists():
        return None
    made = json.loads(file.read_text(encoding="utf-8"))
    # The last entry is the code the scores now come from, so a repeat moves to the end.
    now = commit()
    made["rescored_at"] = [mark for mark in made.get("rescored_at", []) if mark != now] + [now]
    file.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    return made


def subject_of(out_dir: Path) -> tuple[str, str]:
    """The model and retriever a run was made with, from the run and not the command line.

    A finished run has them in its summary. One that was cut off has only its record,
    where the model under test is the first one listed.
    """
    for name in ("summary.json", "run.json"):
        file = out_dir / name
        if not file.exists():
            continue
        made = json.loads(file.read_text(encoding="utf-8"))
        if name == "summary.json" and "model" in made and "retriever" in made:
            return made["model"], made["retriever"]
        if name == "run.json" and made.get("models") and "retriever" in made.get("settings", {}):
            return next(iter(made["models"])), made["settings"]["retriever"]
    raise SystemExit(f"{out_dir} has no summary or record that names its model and retriever.")


def same_input(out_dir: Path, name: str, path: Path) -> None:
    """Stop if a file differs from the one the run's record says it was made from."""
    file = out_dir / "run.json"
    if not file.exists():
        return
    recorded = json.loads(file.read_text(encoding="utf-8")).get("inputs", {}).get(name)
    if recorded != file_hash(path):
        raise SystemExit(f"{path} is not the {name} file this run was made from.")


def replace_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Rewrite a rows file whole or not at all: it may be the only copy of a run."""
    fresh = path.with_name(path.name + ".rewriting")
    fresh.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    fresh.replace(path)


def commit() -> str | None:
    """The commit of the code, marked when files differ from it. None outside a checkout."""
    here = Path(__file__).parent

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *arguments], cwd=here, capture_output=True, text=True, check=True
            )
        except OSError, subprocess.CalledProcessError:
            return None
        return done.stdout.strip()

    head = git("rev-parse", "HEAD")
    if head is None:
        return None
    return head + ("-changed" if git("status", "--porcelain") else "")


def kb_inputs(kb_dir: Path) -> dict[str, Path]:
    """The knowledge base's two manifests. `manifest.json` holds a hash of every document's
    text, so a changed document changes it."""
    return {"kb": kb_dir / "manifest.jsonl", "kb_content": kb_dir / "manifest.json"}


def record(
    out_dir: Path,
    *,
    models: dict[str, str],
    inputs: dict[str, Path],
    settings: dict[str, Any],
    rows_already: int = 0,
    name: str = "run.json",
    base_url: str | None = None,
    more_environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the run's record, or check it against the one already there.

    `rows_already` is how many result rows the folder holds. A folder with rows and no
    record was started before records were kept: what produced those rows is not known,
    and the record says so instead of claiming them.

    A record can lack a setting or input for two reasons: the code that made it did not
    record it yet, or the command has since been given an option it did not have (a
    split, a second wording file). The record cannot tell the two apart, so the message
    names both. A run started on earlier code is resumed from the commit it was started
    at, where the record still matches.

    `more_environment` is added to what `environment` records, such as the version of the
    database server a run used.
    """
    made: dict[str, Any] = {
        "models": models,
        "inputs": {name: file_hash(path) for name, path in inputs.items()},
        "settings": settings,
    }
    file = out_dir / name
    if file.exists():
        earlier = json.loads(file.read_text(encoding="utf-8"))
        changed = [
            f"{part}.{key}"
            for part, values in made.items()
            for key in sorted(set(values) | set(earlier.get(part, {})))
            if (key in values) != (key in earlier.get(part, {}))
            or values[key] != earlier[part][key]
        ]
        not_recorded_then = [
            f"{part}.{key}"
            for part, values in made.items()
            for key in sorted(values)
            if key not in earlier.get(part, {})
        ]
        if changed and changed == not_recorded_then:
            started = [c for c in earlier.get("commits", []) if c] or ["not recorded"]
            raise SystemExit(
                f"{out_dir} has a record without these: {', '.join(changed)}. Either the "
                "command has an option the run was not started with, or the run was "
                "started before they were recorded. Give the command as it was first "
                f"given, from the commit the run was started at ({started[0]}), or start "
                "a new run folder."
            )
        if changed:
            raise SystemExit(
                f"{out_dir} was started with something different: {', '.join(changed)}. "
                "Start a new run folder, or put back what changed."
            )
        head = commit()
        scored = earlier.get("rescored_at", [])[-1:]
        if scored and (not head or head.endswith("-changed") or scored[0] != head):
            raise SystemExit(
                f"{out_dir} was scored again at {scored[0]}, and this checkout is at {head}. "
                "Rows added now would be scored by another rule than the rest. Score the "
                "run again from this checkout, with no changes in it, and then resume it."
            )
        commits = [*earlier.get("commits", []), head]
    else:
        commits = [commit()]
        if rows_already:
            made["not_recorded"] = (
                f"The first {rows_already} rows were written before this record existed. "
                "What produced them is not known."
            )
    if file.exists() and "not_recorded" in earlier:
        made["not_recorded"] = earlier["not_recorded"]
    made["commits"] = list(dict.fromkeys(commits))
    # One entry for each distinct setup the run has seen, as with the commits: a run
    # resumed after an upgrade shows both.
    setups = list(earlier.get("environments", [])) if file.exists() else []
    if base_url:
        now = environment(base_url, models) | (more_environment or {})
        if now not in setups:
            setups.append(now)
    if setups:
        made["environments"] = setups
    if file.exists() and "rescored_at" in earlier:
        made["rescored_at"] = earlier["rescored_at"]
    out_dir.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    return made
