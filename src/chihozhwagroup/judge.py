"""Judge a run's replies with a second model, as a second pass.

The rule in `scoring.py` checks that a reply holds the key's value and nothing more. A
judge model reads each reply and answers two separate questions:

- correct: does the reply give the answer in the key, without contradicting it?
- grounded: is everything the reply states supported by the documents the model was
  shown?

A reply can be correct and not grounded (right, with something added that no document
says), or grounded and not correct (faithful to an out-of-date document).

The judge is a different model family from the one being tested, and it runs alone
after the run has finished, because the two do not fit in memory together. A judge is
only as good as its agreement with people, so `agreement` reports the agreement rate
and Cohen's kappa against the rule and against a file of human labels when there is one.

    uv run python -m chihozhwagroup.judge --run data/runs/baseline-smoke-reworded
"""

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

from chihozhwagroup import provenance
from chihozhwagroup.config import data_path
from chihozhwagroup.ollama import ContextOverflowError, OllamaClient
from chihozhwagroup.retrieval import read_document

JUDGE = "mistral-nemo:12b"
NUM_CTX = 8192

CORRECT_SYSTEM = """\
You are marking a customer support reply against an answer key.

You are given the customer's message, the answer in the key, and the reply. Decide \
whether the reply gives the key's answer.

- "correct": the reply states the key's answer. Different wording, extra detail and a \
different format for the same value are all fine (£3.00 and 300p are the same).
- "incorrect": the reply gives a different value, contradicts the key, gives only part \
of a list or the steps in a different order, or does not answer.

Give one sentence of reasoning, then the verdict."""

GROUNDED_SYSTEM = """\
You are checking a customer support reply against the documents it was written from.

You are given the documents and the reply. Decide whether every fact the reply states \
is supported by the documents. Arithmetic done correctly on figures in the documents \
counts as supported.

- "grounded": every stated fact is in the documents or follows from them.
- "not_grounded": the reply states at least one fact, figure, name or promise that \
the documents do not support.

Give one sentence of reasoning, naming the unsupported statement if there is one, then \
the verdict."""


def schema(verdicts: tuple[str, str]) -> dict:
    # Reasoning comes first so the verdict is written after it, not before.
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "verdict": {"type": "string", "enum": list(verdicts)},
        },
        "required": ["reasoning", "verdict"],
    }


def ask(client: OllamaClient, system: str, user: str, verdicts: tuple[str, str]) -> dict:
    """One judgement: True, False, or None when the judge gave nothing usable."""
    try:
        result = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=200,
            response_schema=schema(verdicts),
        )
        parsed = json.loads(result.content)
        verdict, reasoning = parsed["verdict"], str(parsed["reasoning"])
    except ContextOverflowError:
        return {"verdict": None, "reasoning": "The prompt did not fit the judge's context."}
    except json.JSONDecodeError, KeyError, TypeError:
        return {"verdict": None, "reasoning": "The judge's reply could not be read."}
    if verdict not in verdicts:
        return {"verdict": None, "reasoning": reasoning}
    return {"verdict": verdict == verdicts[0], "reasoning": reasoning}


def judge_row(client: OllamaClient, row: dict, question: dict, documents: list[str]) -> dict:
    """Judge one answered question. Hand-offs and declines are scored by rule, not here."""
    judged: dict[str, Any] = {"id": row["id"], "correct": None, "grounded": None}
    if row.get("action") != "answer" or not row.get("reply"):
        return judged
    if question["expected"] == "answer":
        user = (
            f"Customer's message: {row['text']}\n\n"
            f"Answer in the key: {question['answer_text']}\n\nReply: {row['reply']}"
        )
        found = ask(client, CORRECT_SYSTEM, user, ("correct", "incorrect"))
        judged |= {"correct": found["verdict"], "correct_reasoning": found["reasoning"]}
    shown = "\n\n".join(f"[Document {i}]\n{text}" for i, text in enumerate(documents, 1))
    found = ask(
        client, GROUNDED_SYSTEM, f"{shown}\n\nReply: {row['reply']}", ("grounded", "not_grounded")
    )
    return judged | {"grounded": found["verdict"], "grounded_reasoning": found["reasoning"]}


def agreement(pairs: list[tuple[bool, bool]]) -> dict:
    """Agreement rate and Cohen's kappa between two markers of the same yes/no items."""
    n = len(pairs)
    if n == 0:
        return {"items": 0, "agreement": None, "kappa": None}
    observed = sum(1 for a, b in pairs if a == b) / n
    yes_a = sum(1 for a, _ in pairs if a) / n
    yes_b = sum(1 for _, b in pairs if b) / n
    by_chance = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    kappa = None if by_chance == 1 else round((observed - by_chance) / (1 - by_chance), 4)
    return {
        "items": n,
        "agreement": round(observed, 4),
        "kappa": kappa,
        "both_yes": sum(1 for a, b in pairs if a and b),
        "first_only": sum(1 for a, b in pairs if a and not b),
        "second_only": sum(1 for a, b in pairs if b and not a),
        "both_no": sum(1 for a, b in pairs if not a and not b),
    }


def rate(values: list[Any]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(1 for v in known if v) / len(known), 4) if known else None


def summarise(rows: list[dict], judged: list[dict], labels: list[dict]) -> dict:
    by_id = {j["id"]: j for j in judged}
    human = {label["id"]: label for label in labels}
    both = [(r, by_id[r["id"]]) for r in rows if r["id"] in by_id]

    def pairs(name: str, other: dict[str, Any]) -> list[tuple[bool, bool]]:
        return [
            (bool(j[name]), bool(other[j["id"]]))
            for _, j in both
            if j[name] is not None and other.get(j["id"]) is not None
        ]

    rule = {r["id"]: r["correct"] for r, _ in both if r["expected"] == "answer"}
    return {
        "judged": len(both),
        "judged_correct": rate([j["correct"] for _, j in both]),
        "judged_grounded": rate([j["grounded"] for _, j in both]),
        "correct_and_grounded": rate(
            [j["correct"] and j["grounded"] for _, j in both if j["correct"] is not None]
        ),
        "no_verdict": sum(
            1
            for r, j in both
            if r.get("action") == "answer" and j["grounded"] is None and r.get("reply")
        ),
        "judge_against_rule_on_correct": agreement(pairs("correct", rule)),
        "judge_against_human_on_correct": agreement(
            pairs("correct", {i: label.get("correct") for i, label in human.items()})
        ),
        "judge_against_human_on_grounded": agreement(
            pairs("grounded", {i: label.get("grounded") for i, label in human.items()})
        ),
    }


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run(args: argparse.Namespace) -> dict:
    rows = read(args.run / "results.jsonl")
    questions = {q["id"]: q for q in read(args.questions)}
    out = args.run / "judged.jsonl"
    done = {j["id"] for j in read(out)}
    tags = httpx.get(f"{args.base_url}/api/tags", timeout=30).json()["models"]
    stamp = {
        "judge": args.judge,
        "judge_digest": next(m["digest"] for m in tags if m["name"] == args.judge),
    }
    provenance.record(
        args.run,
        models={args.judge: stamp["judge_digest"]},
        inputs={"results": args.run / "results.jsonl", "questions": args.questions}
        | provenance.kb_inputs(args.kb),
        settings={"num_ctx": NUM_CTX},
        rows_already=len(done),
        name="judge.json",
    )
    client = OllamaClient(args.judge, num_ctx=NUM_CTX, base_url=args.base_url)
    texts: dict[str, str] = {}
    with out.open("a", encoding="utf-8") as handle:
        for position, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            for path in row["retrieved"]:
                if path not in texts:
                    texts[path] = read_document(args.kb / path)
            documents = [texts[path] for path in row["retrieved"]]
            judged = judge_row(client, row, questions[row["id"]], documents) | stamp
            handle.write(json.dumps(judged, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{position}/{len(rows)} {judged['correct']!s:5} {judged['grounded']!s:5}")
    client.close()
    summary = stamp | summarise(rows, read(out), read(args.labels) if args.labels else [])
    (args.run / "judged-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--run", type=data_path, required=True, help="a folder with results.jsonl")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--labels", type=data_path, help="human labels: id, correct, grounded")
    parser.add_argument("--judge", default=JUDGE)
    parser.add_argument("--base-url", default="http://localhost:11434")
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
