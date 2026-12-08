"""Count how far two runs of one configuration gave the same replies and the same verdicts.

Every result here is one run with one seed. Whether a second run would give the same
result is a separate question from the interval over questions, and this answers it
from two runs that already exist.

    uv run python scripts/repeat_agreement.py data/runs/baseline-smoke-reworded-3c4cb78 data/runs/baseline-smoke-reworded-f307f40 --out data/runs/repeat-smoke-reworded.json

The two runs have to be of one configuration, by their records:

- The model by digest, prompt, retriever, context length, number of documents and seed
  are in every record, and have to agree.
- Thinking, temperature, the limit on the reply and the hashes of the system prompt and
  the reply's schema were recorded from a later commit on. Where both records hold one
  it has to agree. Where one record holds it and the other does not, the runs cannot be
  shown to be one configuration, and nothing is counted. Where neither holds it, it is
  named in the output as not recorded: that it was the same then rests on the code at
  the commits the runs were made at, which this does not read.
- A reranker and search by section are recorded only by a run that used them, so a run
  with one and a run without differ.

The two folders also have to be two executions. Two executions do not take the same
time to the first token to the last digit, so where any question both hold has the
same time in both, rows of one execution are in both folders (a copy, or a copy that
was resumed) and nothing is counted. The output says how many questions were timed in
both. Rows with no timings cannot be checked this way, and the output says that.

They need not be made from the same commit, question file or knowledge base, and
usually are not: two runs are there because something was changed between them. So
each question is put in one of two groups by what the rows themselves hold:

- The request looks the same: the wording asked, the documents shown (their paths, in
  order) and the number of prompt tokens are all the same in both runs.
- The request differs in one of those. Why is counted: the wording, the documents, or
  the token count alone (a document's text was changed, or the prompt around it).

Within each group: how many replies are the same text, how many took the same action,
and how many verdicts are unchanged, with the ids of those that changed. The first
group is the repeat. The second shows what the change between the runs did, and is
there so that the two add up to the questions both runs hold.

Both runs' saved replies are scored here by one question file (`--questions`), in
memory, by the rule of this checkout, so a verdict differs only where the reply does.
Nothing is written to a run folder.

A document's text can change with no change in its token count, and the rows hold no
hash of what was shown. So "looks the same" is not proof that the request was the same
to the byte. A reply that differs in the first group may be the model's own
run-to-run difference or a change this cannot see.

The output is not written over an earlier one, and with `--out` this code has to be at
a commit with nothing changed, so the count can be worked out again.
"""

import argparse
import json

import compare_runs as compared
import label_agreement as labels

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

# What makes two runs one configuration, by the names a run's record gives them.
# In every record:
ALWAYS = ("model", "prompt", "retriever", "num_ctx", "top_k", "seed")
# Recorded from a later commit on, so an older record does not hold them:
LATER = ("thinking", "temperature", "max_reply_tokens")
LATER += ("system_prompt_sha256", "reply_schema_sha256")
# Recorded only by a run that used them:
WHEN_USED = ("reranker", "rerank_depth", "reranker_source", "reranker_tokens", "by_section")
READ_WITH = (
    (
        "A question is counted as the same request where the wording asked, the paths "
        "of the documents shown and the number of prompt tokens agree. The rows hold no "
        "hash of the documents' text, so a change that leaves the token count as it was "
        "is not seen."
    ),
    (
        "Both runs' replies are scored here by one question file and one rule, so a "
        "verdict differs only where the reply does."
    ),
    (
        "No reply or verdict differing among N questions does not show that none ever "
        "would: the Wilson interval's low end says how low the true share could be. "
        "Nothing here says how the model answers a reworded question or a changed "
        "prompt, which is a different kind of difference."
    ),
)


def configuration(record: dict | None, name: str) -> dict:
    """What a run's record says it was run with, of what makes a configuration."""
    if record is None:
        raise SystemExit(f"{name} has no run.json, so what it was run with is not known.")
    settings = record.get("settings", {})
    lost = [key for key in ALWAYS if key not in settings]
    if lost or not record.get("models"):
        raise SystemExit(
            f"The record of {name} does not hold {', '.join(lost) or 'the model digests'}, "
            "so what it was run with is not known."
        )
    held = {key: settings[key] for key in ALWAYS + LATER if key in settings}
    # A setting that is recorded only when used and is off or empty is one not used.
    used = {key: settings[key] for key in WHEN_USED if settings.get(key)}
    return held | used | {"model_digests": record["models"]}


def one_configuration(a: dict, b: dict) -> dict:
    """What the two records agree on, and what neither holds. Stops where they differ, or
    where one holds a setting the other was made too early to hold."""
    differ = sorted(
        key for key in (*ALWAYS, *WHEN_USED, "model_digests") if a.get(key) != b.get(key)
    )
    differ += sorted(key for key in LATER if key in a and key in b and a[key] != b[key])
    if differ:
        raise SystemExit(
            f"The runs differ in {', '.join(differ)}, so they are not two runs of one "
            "configuration."
        )
    in_one = sorted(key for key in LATER if (key in a) != (key in b))
    if in_one:
        raise SystemExit(
            f"Only one of the two records holds {', '.join(in_one)}: the other was made "
            "before it was recorded. So the runs cannot be shown to be of one "
            "configuration, and nothing is counted."
        )
    return {
        "the_same_in_both": {key: a[key] for key in a},
        "not_recorded_by_either": [key for key in LATER if key not in a],
    }


def timed_the_same(a: dict[str, dict], b: dict[str, dict]) -> dict[str, int]:
    """Of the questions both runs hold, how many were timed in both, and how many of
    those took the same time to the first token in both, to the last digit."""
    timed = [
        i
        for i in a
        if i in b
        and a[i].get("first_token_s") is not None
        and b[i].get("first_token_s") is not None
    ]
    same = sum(1 for i in timed if a[i]["first_token_s"] == b[i]["first_token_s"])
    return {"timed_in_both": len(timed), "the_same_to_the_digit": same}


def how_run(same: dict, timed: dict[str, int]) -> str:
    """The note on what the two runs were run with, from what their records and rows hold."""
    held, lost = same["the_same_in_both"], same["not_recorded_by_either"]
    note = (
        "The two runs are of one configuration by every setting their records hold, each "
        f"one run with seed {held['seed']}"
    )
    note += f" at temperature {held['temperature']}." if "temperature" in held else "."
    if timed["timed_in_both"]:
        note += (
            f" They are two executions: none of the {timed['timed_in_both']} questions "
            "timed in both took the same time to the first token."
        )
    else:
        note += (
            " Their rows hold no timings, so it is not checked that they are two "
            "executions and not one saved twice."
        )
    if lost:
        note += (
            f" Neither record holds {', '.join(lost)}: the runs were made before these "
            "were recorded. That they were the same in both rests on the code at the "
            "commits the runs were made at, which is not read here."
        )
    return note


def why_not_the_same(a: dict, b: dict) -> str | None:
    """Why the request to this question differs between the runs, or None if it looks the same."""
    if a["text"] != b["text"]:
        return "wording"
    if a.get("retrieved") != b.get("retrieved"):
        return "documents_shown"
    if a.get("prompt_tokens") != b.get("prompt_tokens"):
        return "prompt_tokens_alone"
    return None


def reply_of(row: dict) -> str:
    """What the model sent back, as saved: the raw text where there is one."""
    return row.get("raw") or row.get("reply") or ""


def counted(ids: list[str], a: dict[str, dict], b: dict[str, dict]) -> dict:
    scored = [i for i in ids if a[i]["correct"] is not None and b[i]["correct"] is not None]
    gained = sorted(i for i in scored if not a[i]["correct"] and b[i]["correct"])
    lost = sorted(i for i in scored if a[i]["correct"] and not b[i]["correct"])
    return {
        "questions": len(ids),
        "reply_identical": labels.share(
            sum(1 for i in ids if reply_of(a[i]) == reply_of(b[i])), len(ids)
        ),
        "action_the_same": labels.share(
            sum(1 for i in ids if a[i]["action"] == b[i]["action"]), len(ids)
        ),
        "scored_in_both": len(scored),
        "verdict_unchanged": labels.share(len(scored) - len(gained) - len(lost), len(scored)),
        "right_in_a_only": lost,
        "right_in_b_only": gained,
    }


def agreement(a: dict[str, dict], b: dict[str, dict]) -> dict:
    both = [i for i in a if i in b]
    why = {i: why_not_the_same(a[i], b[i]) for i in both}
    same = [i for i in both if why[i] is None]
    differs = [i for i in both if why[i] is not None]
    return {
        "questions_in_both": len(both),
        "in_a_only": len(a) - len(both),
        "in_b_only": len(b) - len(both),
        "request_looks_the_same": counted(same, a, b),
        "request_differs": counted(differs, a, b)
        | {
            "because_of": {
                name: sum(1 for i in differs if why[i] == name)
                for name in ("wording", "documents_shown", "prompt_tokens_alone")
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("a", type=data_path)
    parser.add_argument("b", type=data_path)
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.a == args.b:
        raise SystemExit("The same run is given twice.")
    records = {"a": compared.produced_by(args.a), "b": compared.produced_by(args.b)}
    same = one_configuration(
        configuration(records["a"], args.a.name), configuration(records["b"], args.b.name)
    )
    at = commit()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the count could not "
                "be worked out again."
            )
    a = compared.scored_by(compared.load(args.a), args.questions)
    b = compared.scored_by(compared.load(args.b), args.questions)
    timed = timed_the_same(a, b)
    if timed["the_same_to_the_digit"]:
        raise SystemExit(
            f"{timed['the_same_to_the_digit']} of the {timed['timed_in_both']} questions "
            "timed in both folders took the same time to the first token, to the last "
            "digit: rows of one execution are in both, and a run agrees with itself."
        )
    result = {
        "runs": {"a": args.a.name, "b": args.b.name},
        "read_with": [how_run(same, timed), *READ_WITH],
        "configuration": same,
        "two_executions": timed,
        "run_records": records,
        "scored_by": {"questions_sha256": file_hash(args.questions), "rule_at_commit": at},
        "worked_out_with": labels.versions(),
    } | agreement(a, b)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
