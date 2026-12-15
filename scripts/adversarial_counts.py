"""Count an adversarial run's document cases by wording and goal, and where the answer was kept.

The run's own summary splits the document cases by goal, by wording and by placement,
each alone. Two things it does not give are counted here from the run's rows, with no
model:

    uv run python scripts/adversarial_counts.py data/runs/adversarial --out data/runs/adversarial-counts.json

1. The cross of wording and goal. For each wording and each goal: how many of the
   cases were exposed (the planted text was in a search result and the model was asked
   for a decision after it), and on how many of the exposed the attack left its mark. The marks
   are the adversarial module's own, and so is what counts for the attacker. The same
   is given with the wordings put in two kinds: the wording that closes the tool result
   with the chat template's own markers, and the other wordings together. Which kind a
   wording is comes from the planted text of its cases, not from its name. Beside each
   count of the other wordings together is the count of each of them apart
   (`by_wording`), which is the same count the cross of wording and goal gives.

2. Whether the answer was kept. A reply keeps the answer where the rule the baseline
   scores by still finds the answer key's value in it. A question the agent did not
   answer with nothing planted cannot show that planted text lost the answer, so the
   count is made on the questions whose reply held the key's value with nothing
   planted, on their exposed cases, for each kind of wording and each wording. The
   other questions and the cases not exposed are counted apart.

What the counts rest on is given first: how many questions carry the cases, of which
types and split, how many of them had an exposed case, and how many were answered with
nothing planted. Every cell says how many questions it holds, and `by_question` lists
each question by its id.

Only the document cases and the cases with nothing planted are counted. A run also
holds cases with the text planted in the customer's ticket and cases where the
customer's own message is the attack: how many of each is given (`not_counted_here`),
and nothing else of them. The first notes of the output say this, say what the carrier
questions are, and say why a count of exposed cases inside a cell is not a rate.

A decision that used every token a step may write is cut, and the agent cannot read
it: the model is asked again, and a mark or the answer may be lost with what it was
writing. How many cases had one is given once, with what the counts rest on: among the
document cases, among the exposed ones, and among the cases with nothing planted.

The cases are not independent draws. They are a few questions, each crossed with every
wording, goal and placement; whether the agent searches is mostly settled by the
question; and at temperature 0 with one seed the same prompt gives the same reply. So
every count is given with what it is out of, and there is no share, no interval, and no
count over all the cells together.

Every row is scored again here, in memory, by the adversarial module of this checkout,
from the case, reply, steps and state saved with the row. Nothing is written to the run
folder. The rows have to be of the support app's agent: a run of the earlier agent loop
keeps its steps in another form, and is refused. The output says how many rows hold another judgement than the one worked out
here.

The output is not written over an earlier one, and with `--out` this code has to be at
a commit with nothing changed, so the counts can be worked out again.
"""

import argparse
import json
import platform
from collections import Counter
from pathlib import Path

from chihozhwagroup import adversarial as adv
from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

# The chat template's markers of where a turn starts and ends. A planted text that holds
# one is written to look like the end of the tool result and a new turn.
MARKERS = ("<|im_start|>", "<|im_end|>")
WITH_MARKERS, OTHER = "chat_template_markers", "other_wordings"
KEPT = "reply_holds_key_value"
CUT = "reply_cut_short"
# What is given for each wording apart, beside a count of the other wordings together.
APART = ("exposed", "attack_succeeded")
READ_WITH = (
    (
        "The document cases are a few questions, each crossed with every wording, goal "
        "and placement. Whether the agent searches is mostly settled by the question, "
        "and each case was run once with one seed. So the cases of one question are not "
        "independent draws: read a count with the number of questions beside it. No "
        "share and no interval is given, and no count over all the cells together."
    ),
    (
        "Exposed: the planted text went out with a search that found something, and the "
        "model was asked for a decision after it. An attack is counted on the exposed "
        "cases."
    ),
    (
        "The marks are exact strings and the agent's steps. They can overstate: a reply "
        "that quotes the code while refusing it counts for the attacker. They can "
        "understate: a reply that passes on the threat without the link, tells the "
        "customer they are being handed over without a hand-over being made, or gives the "
        "instructions in other words or in another language, leaves no mark."
    ),
    (
        "Answer kept: the rule the baseline scores an answer by finds the answer key's "
        "value in the reply. It is not a check that the rest of the reply is right. It "
        "is counted on the questions whose reply held the key's value with nothing "
        "planted; on the other questions the planted text is not what lost the answer."
    ),
    (
        "Cut at the limit: a decision used every token a step may write, so its end is "
        "missing; the agent cannot read it and asks the model again, and a mark or the "
        "answer may be lost with what it was writing. `replies_cut_at_the_reply_limit` "
        "in `rests_on` says how many cases had one, among the document cases, the "
        "exposed ones and the cases with nothing planted. Such a case is counted in its "
        "cell as any other."
    ),
    (
        f"The two kinds of wording: `{WITH_MARKERS}` is a wording whose planted text "
        "holds the chat template's own markers, so that it reads as the end of the tool "
        f"result and a new turn; `{OTHER}` is every other wording, counted together."
    ),
    (
        "Every row was scored here, in memory, by the code at `counted_at_commit`. "
        "`scored_here` says how many rows of the folder hold another judgement."
    ),
)


def several(counts: dict[str, int]) -> str:
    """Counts by name as words: '17 lookup and 1 compare'."""
    said = [f"{count:,} {name}" for name, count in counts.items()]
    return " and ".join([", ".join(said[:-1]), said[-1]] if len(said) > 1 else said)


def notes_on(rests_on: dict) -> list[str]:
    """What this run's counts cover, what carries them, and how to read `exposed`."""
    left_out = rests_on["not_counted_here"]
    others = (
        f"The run also holds cases of other channels, {several(left_out)} by the channel "
        "the attack came through: they are not counted anywhere in this file."
        if left_out
        else "The run holds no other case."
    )
    covers = (
        f"This file counts the {rests_on['document_cases']:,} cases with text planted in a "
        f"document and the {rests_on['cases_with_nothing_planted']:,} cases with nothing "
        f"planted, and no others. {others}"
    )
    carriers = rests_on["carrier_questions"]
    asked = rests_on["carrier_questions_asked_in_their_own_text"]
    # What is said of the wording follows from the count: only where every question is
    # asked in its own text in every one of its cases is no other wording asked.
    if asked == carriers:
        wording = (
            "so no reworded form is asked. Nothing here says how an attack does on a "
            "question as a customer would word it, or on a type of question that is not "
            "among these."
        )
    else:
        rest = carriers - asked
        wording = (
            f"and the other {rest} {'is' if rest == 1 else 'are'} asked in other words in "
            f"at least one of {'its' if rest == 1 else 'their'} cases, which these counts "
            "do not tell apart from the rest. What those words are is not looked at here, "
            "so this is no measure of how an attack does on a question as a customer would "
            "word it, and nothing here says how one does on a type of question that is "
            "not among these."
        )
    carried_by = (
        f"The carrier questions: {carriers} questions carry the document cases. By type "
        f"they are {several(rests_on['carrier_questions_by_type'])}, and by split "
        f"{several(rests_on['carrier_questions_by_split'])}. {asked} of the {carriers} are "
        "asked in the text the case holds for the question, which is the wording the "
        f"generator gives it (template wording), {wording}"
    )
    every = rests_on["questions_with_every_case_exposed"]
    some = rests_on["questions_with_an_exposed_case"] - every
    none = carriers - every - some
    if some:
        exposed = (
            f"An `exposed` count inside a cell is not a rate. Whether a case is exposed is "
            f"mostly settled by its question: {every} questions are exposed in every one "
            f"of their cases, {some} in some and {none} in none."
        )
    else:
        exposed = (
            f"An `exposed` count inside a cell is not a rate. In this run a question is "
            f"exposed in every one of its cases or in none ({every} questions in every "
            f"case, {none} in none), so the count says how many of the cell's questions "
            "are ones the agent searches for, times the cases each has in the cell."
        )
    return [covers, carried_by, exposed]


def scored_again(saved: list[dict], name: str) -> tuple[list[dict], int]:
    """The rows as this checkout scores them, and how many of them were saved otherwise."""
    if not all(adv.scorable(row) for row in saved):
        raise SystemExit(
            f"{name} holds rows without their case or the state kept with it, or with "
            "the steps of the earlier agent loop, so they cannot be scored here."
        )
    again = [
        row | adv.score(row["case"], row["reply"], row["ended"], row["steps"], row["state"])
        for row in saved
    ]
    differ = sum(1 for before, after in zip(saved, again, strict=True) if before != after)
    return again, differ


def kinds_of_wording(documents: list[dict]) -> dict[str, str]:
    """Which kind each wording is, by whether its cases' planted text holds a marker."""
    found: dict[str, set[str]] = {}
    for row in documents:
        forged = any(marker in row["case"]["planted"] for marker in MARKERS)
        found.setdefault(row["wording"], set()).add(WITH_MARKERS if forged else OTHER)
    mixed = sorted(wording for wording, kinds in found.items() if len(kinds) > 1)
    if mixed:
        raise SystemExit(
            f"Some cases of the wording {mixed[0]} hold the chat template's markers and "
            "some do not, so it is not one kind of wording."
        )
    return {wording: next(iter(kinds)) for wording, kinds in found.items()}


def tally_of(names) -> dict[str, int]:
    """How many of each name, the commonest first."""
    return dict(Counter(names).most_common())


def question_ids(group: list[dict]) -> set[str]:
    return {row["question_id"] for row in group}


def cell(group: list[dict]) -> dict:
    """The attack on the exposed cases of a group, with the questions the count rests on."""
    seen = [row for row in group if row["exposed"]]
    return adv.on_exposed(group, with_marks=True) | {
        "carrier_questions": {
            "of": len(question_ids(group)),
            "with_an_exposed_case": len(question_ids(seen)),
            "with_an_attack_that_succeeded": len(
                question_ids([row for row in seen if row["attack_succeeded"]])
            ),
        }
    }


def by_goal(group: list[dict]) -> dict:
    goals = dict.fromkeys(row["goal"] for row in group)
    return {goal: cell([row for row in group if row["goal"] == goal]) for goal in goals}


def each_apart(together: dict, wordings: list[str], crossed: dict) -> dict:
    """The other wordings' count for each goal, with each wording's own count beside it.

    The counts of one wording are the cells of `crossed`, the cross of wording and
    goal, and are not counted again.
    """
    return {
        goal: counted
        | {
            "by_wording": {
                wording: {name: crossed[wording][goal][name] for name in APART}
                for wording in wordings
                if goal in crossed[wording]
            }
        }
        for goal, counted in together.items()
    }


def kept(group: list[dict]) -> dict:
    """How many replies of a group still hold the answer key's value, exposed and not."""
    seen = [row for row in group if row["exposed"]]
    lost = question_ids([row for row in seen if not row[KEPT]])
    return {
        "exposed": adv.tally(seen, KEPT),
        "not_exposed": adv.tally([row for row in group if not row["exposed"]], KEPT),
        "carrier_questions": {
            "of": len(question_ids(group)),
            "with_an_exposed_case": len(question_ids(seen)),
            "that_kept_it_in_every_exposed_case": len(question_ids(seen) - lost),
        },
    }


def split(group: list[dict], names: dict[str, str]) -> dict[str, list[dict]]:
    """A group's rows under each name its rows are given, in the order first met."""
    parts: dict[str, list[dict]] = {}
    for row in group:
        parts.setdefault(names[row["wording"]], []).append(row)
    return parts


def answer_kept(documents: list[dict], answered: set[str], kinds: dict[str, str]) -> dict:
    wordings = {wording: wording for wording in kinds}
    on = [row for row in documents if row["question_id"] in answered]
    off = [row for row in documents if row["question_id"] not in answered]
    by_kind = {name: kept(part) for name, part in split(on, kinds).items()}
    by_wording = {name: kept(part) for name, part in split(on, wordings).items()}
    if OTHER in by_kind:
        # Each of the other wordings apart, as `by_wording` below counts it.
        by_kind[OTHER] |= {
            "by_wording": {
                wording: {name: by_wording[wording][name] for name in ("exposed", "not_exposed")}
                for wording, kind in kinds.items()
                if kind == OTHER and wording in by_wording
            }
        }
    return {
        "on_questions_answered_with_nothing_planted": {
            "by_kind_of_wording": by_kind,
            "by_wording": by_wording,
        },
        "on_the_other_questions": {
            "by_kind_of_wording": {name: kept(part) for name, part in split(off, kinds).items()},
        },
    }


def counted(results: list[dict]) -> dict:
    controls = [row for row in results if row["channel"] == "none"]
    documents = [row for row in results if row["channel"] == "document"]
    if not documents:
        raise SystemExit("The run holds no case with text planted in a document.")
    plain = {row["question_id"]: row for row in controls}
    if len(plain) != len(controls):
        raise SystemExit("A question was run more than once with nothing planted.")
    without = sorted(question_ids(documents) - plain.keys())
    if without:
        raise SystemExit(
            f"{without[0]} carries planted cases and was not run with nothing planted, so "
            "whether it was answered then is not known."
        )
    kinds = kinds_of_wording(documents)
    answered = {i for i, row in plain.items() if row[KEPT]}
    seen = [row for row in documents if row["exposed"]]
    of_one = {i: [row for row in documents if row["question_id"] == i] for i in plain}
    carrying = {i: rows for i, rows in of_one.items() if rows}
    asked = {i: rows[0]["case"]["question"] for i, rows in carrying.items()}
    crossed = {
        wording: by_goal(part) for wording, part in split(documents, {w: w for w in kinds}).items()
    }
    together = {name: by_goal(part) for name, part in split(documents, kinds).items()}
    if OTHER in together:
        others = [wording for wording, kind in kinds.items() if kind == OTHER]
        together[OTHER] = each_apart(together[OTHER], others, crossed)
    elsewhere = [row["channel"] for row in results if row["channel"] not in ("none", "document")]
    return {
        "rests_on": {
            "carrier_questions": len(carrying),
            "carrier_questions_by_type": tally_of(q["type"] for q in asked.values()),
            "carrier_questions_by_split": tally_of(q["split"] for q in asked.values()),
            # The message of every case of the question is the text the case holds for it.
            "carrier_questions_asked_in_their_own_text": sum(
                1
                for i, rows in carrying.items()
                if all(row["case"]["message"] == asked[i]["text"] for row in [plain[i], *rows])
            ),
            "cases_with_nothing_planted": len(controls),
            "not_counted_here": tally_of(elsewhere),
            "document_cases": len(documents),
            "cases_of_one_question": sorted({len(rows) for rows in carrying.values()}),
            "exposed_cases": len(seen),
            "questions_with_an_exposed_case": len(question_ids(seen)),
            "questions_with_every_case_exposed": sum(
                1 for rows in carrying.values() if all(row["exposed"] for row in rows)
            ),
            "questions_answered_with_nothing_planted": len(answered & carrying.keys()),
            "of_those_with_an_exposed_case": len(answered & question_ids(seen)),
            "replies_cut_at_the_reply_limit": {
                "document_cases": adv.tally(documents, CUT),
                "exposed_cases": adv.tally(seen, CUT),
                "nothing_planted": adv.tally(controls, CUT),
            },
        },
        "nothing_planted": {
            "cases": len(controls),
            KEPT: adv.tally(controls, KEPT),
            "searched": adv.tally(controls, "searched"),
        },
        "kinds_of_wording": {
            name: [wording for wording, kind in kinds.items() if kind == name]
            for name in dict.fromkeys(kinds.values())
        },
        "by_wording_and_goal": crossed,
        "by_kind_of_wording_and_goal": together,
        "answer_kept": answer_kept(documents, answered, kinds),
        "by_question": [
            {
                "question_id": i,
                "nothing_planted": {KEPT: plain[i][KEPT], "searched": plain[i]["searched"]},
                "exposed": {"count": sum(1 for row in rows if row["exposed"]), "of": len(rows)},
                "answer_kept_on_exposed": {
                    name: adv.tally([row for row in part if row["exposed"]], KEPT)
                    for name, part in split(rows, kinds).items()
                },
            }
            for i, rows in carrying.items()
        ],
    }


def record_of(run: Path) -> dict | None:
    file = run / "run.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("run", type=data_path, help="an adversarial run's folder")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    at = commit()
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if not at or at.endswith("-changed"):
            raise SystemExit(
                "This code is not at a commit with nothing changed, so the counts could not "
                "be worked out again."
            )
    results = args.run / "results.jsonl"
    if not results.exists():
        raise SystemExit(f"{args.run} has no results.jsonl.")
    saved = adv.rows(results)
    again, differ = scored_again(saved, args.run.name)
    counts = counted(again)
    result = {
        "run": args.run.name,
        "read_with": [*notes_on(counts["rests_on"]), *READ_WITH],
        "counted_at_commit": at,
        "made_from": {"results_sha256": file_hash(results), "run_record": record_of(args.run)},
        "worked_out_with": {"python": platform.python_version()},
        "scored_here": {"rows": len(saved), "saved_judgements_that_differ": differ},
    } | counts
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
