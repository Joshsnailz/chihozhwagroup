"""What produced a run: the models, the inputs, the settings and the code.

Each run folder gets a `run.json`. It is written when the run starts. When a run is
resumed, the record is made again and compared: if a model, an input file or a setting
is different, the run stops, because its earlier rows came from something else. The
commit is recorded and not compared, since code may be committed while a long run waits.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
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
) -> dict[str, Any]:
    """Write the run's record, or check it against the one already there.

    `rows_already` is how many result rows the folder holds. A folder with rows and no
    record was started before records were kept: what produced those rows is not known,
    and the record says so instead of claiming them.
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
        if changed:
            raise SystemExit(
                f"{out_dir} was started with something different: {', '.join(changed)}. "
                "Start a new run folder, or put back what changed."
            )
        commits = [*earlier.get("commits", []), commit()]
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
    out_dir.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    return made
