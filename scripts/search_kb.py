"""Search the knowledge base the way the agent does, and print what it would be shown.

For answering a question by hand: the same keyword search, over the same documents, in
the same order. Some of the documents are out of date on purpose, as they are for the
agent, so check a value that matters against the files in `facts/`.

The search can miss. Five results without a fact do not show that the knowledge base
lacks it: ask for more with `--top-k 20`, try other words, or read `facts/`.

    uv run python scripts/search_kb.py "what does texting Germany cost"
"""

import argparse

from chihozhwagroup.config import data_path
from chihozhwagroup.retrieval import KeywordIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--characters", type=int, default=1500, help="how much of each to print")
    args = parser.parse_args()
    for number, hit in enumerate(KeywordIndex(args.kb).search(args.query, args.top_k), 1):
        print(f"--- {number}. {hit.path} (score {hit.score:.2f})")
        print(hit.text[: args.characters].strip())
        if len(hit.text) > args.characters:
            print(f"[{len(hit.text) - args.characters} more characters]")
        print()


if __name__ == "__main__":
    main()
