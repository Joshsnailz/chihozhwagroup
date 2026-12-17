"""Fetch a reranker's files from Hugging Face into a folder the runner can load.

A reranker folder holds `model.onnx`, `tokenizer.json` and `SOURCE`, a note of the
repository, the revision and the two files they were taken from, with each file's hash.
The run record of a reranked run keeps that note and the hash of the folder.

    uv run python scripts/fetch_reranker.py cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c44 --out data/models/ms-marco-MiniLM-L6-v2

Give the revision as a commit of the model's repository, so the same command fetches
the same files later. The script takes whatever revision the host accepts and writes it
down as given, so it is the two hashes in the note that say whether a later fetch got
the same files. The weights are the repository's ONNX export (`onnx/model.onnx` unless
`--model` names another). Nothing fetched is put in this repository: the folder belongs
on the data drive, and the model's licence is its own. A folder that exists is not
written over.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import httpx

from chihozhwagroup.config import data_path

HOST = "https://huggingface.co"


def fetch(repository: str, revision: str, model: str, out: Path, client: httpx.Client) -> str:
    """Write the folder and return its note. Leaves no folder if a file cannot be had."""
    if out.exists():
        raise SystemExit(f"{out} is already there, and is not written over.")
    wanted = {"model.onnx": model, "tokenizer.json": "tokenizer.json"}
    # Written beside the folder first, a piece at a time, so the weights are never held
    # in memory whole and a fetch that fails leaves nothing that looks like a reranker.
    part = out.with_name(out.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    lines = [f"repository: {repository}", f"revision: {revision}"]
    try:
        for name, path in wanted.items():
            digest = hashlib.sha256()
            url = f"{HOST}/{repository}/resolve/{revision}/{path}"
            with client.stream("GET", url) as response, (part / name).open("wb") as handle:
                if response.status_code != httpx.codes.OK:
                    raise SystemExit(
                        f"{repository} at {revision} gave {response.status_code} for {path}."
                    )
                for piece in response.iter_bytes():
                    digest.update(piece)
                    handle.write(piece)
            lines.append(f"{name}: {path} sha256 {digest.hexdigest()}")
    except BaseException:
        shutil.rmtree(part)
        raise
    note = "\n".join(lines) + "\n"
    (part / "SOURCE").write_text(note, encoding="utf-8")
    part.rename(out)
    return note


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("repository", help="such as cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--revision", required=True, help="a commit of the repository")
    parser.add_argument("--model", default="onnx/model.onnx", help="the weights' path in it")
    parser.add_argument("--out", type=data_path, required=True)
    args = parser.parse_args()
    with httpx.Client(follow_redirects=True, timeout=600) as client:
        print(fetch(args.repository, args.revision, args.model, args.out, client), end="")


if __name__ == "__main__":
    main()
