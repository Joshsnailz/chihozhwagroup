"""Rebuild the results tables from the run folders, as Markdown.

Every figure comes from a `summary.json` that a run wrote. Nothing is typed in by hand,
and a run that is missing is left out, not estimated.

    uv run python scripts/build_report.py --runs data/runs --out data/report.md

One table is worked out here, from each answering run's saved rows: the share correct
given a second time, with the questions left out whose answer key or label is known to
be wrong. `known_defect_counts.py` picks them, by its rules, from `--facts` and
`--questions` as they are when the report is built. A run made from another question
file than that one shows no figure there, since the questions picked would not be
known to be its own. The first figure, on every question, stays the headline.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import known_defect_counts as defects

from chihozhwagroup.baseline import rate
from chihozhwagroup.config import data_path


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def table(header: list[str], lines: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(line) + " |" for line in lines]
    return "\n".join(out) + "\n"


def declines(every: dict) -> str:
    """What was done with the questions to decline. Runs summarised before this was
    counted do not have it."""
    counted = every.get("decline_questions")
    if not counted or not counted["of"]:
        return "n/a"
    # No readable reply, or a prompt that did not fit.
    neither = f", and {counted['neither']} with no reply to read" if counted["neither"] else ""
    return (
        f"{counted['declined']}, {counted['handed_off']}, {counted['answered']} "
        f"of {counted['of']}{neither}"
    )


def lenient(every: dict) -> str:
    score = every.get("correct_if_a_hand_off_on_a_decline_counts")
    return "n/a" if score is None else percent(score)


# The dense index embeds each document whole, cut at a fixed length: it is not dense
# retrieval over passages, and the name says so wherever a result of it is shown.
RETRIEVERS = {
    "keyword": "keyword search",
    "dense": "whole-document dense search",
    "hybrid": "keyword fused with whole-document dense search",
}


def searched_with(summary: dict) -> str:
    """The search of a run in words: its retriever, and what was put over or under it."""
    name = summary.get("retriever", "keyword")
    told = RETRIEVERS.get(name, name)
    if summary.get("by_section"):
        told += ", by section"
    if summary.get("reranker"):
        told += f", best {summary['rerank_depth']} reranked by {summary['reranker']}"
    return told


def prompted_with(summary: dict) -> str:
    """The prompt of a run, and for a run that thinks the limit on its output: the limit
    holds the thinking too, so it is part of what was measured."""
    told = summary.get("prompt", "baseline")
    if not summary.get("thinking"):
        return told
    limit = summary.get("produced_by", {}).get("settings", {}).get("max_reply_tokens")
    return told + ", thinking on" + (f", output limited to {limit:,} tokens" if limit else "")


def by_the_apps_agent(summary: dict) -> bool:
    """Whether the summary is of an answering run of the support app's agent, which makes
    several model requests for a question, and not of the one-request baseline."""
    return summary.get("kind_of_run") == "agent"


def seconds(value: float | None) -> str:
    return f"{value} s" if value else "n/a"


def first_token(summary: dict) -> list[str]:
    """The median and the 95th percentile of the time from a chat request to its first
    token. For a run of the app's agent that is the request that wrote the reply, where
    the model wrote it: a figure of one request, not the customer's wait."""
    every = summary["all"]
    if by_the_apps_agent(summary):
        return [seconds(every.get("median_first_token_s")), seconds(every.get("p95_first_token_s"))]
    return [
        f"{every['median_first_token_s']} s",
        # Runs made before the 95th percentile was kept do not have it.
        seconds(every.get("p95_first_token_s")),
    ]


def whole_wait(summary: dict) -> str:
    """The 95th percentile of the customer's wait with the search in it. A baseline run
    has it where its search was timed. A run of the app's agent times the wait whole, from
    the question to the first word of the reply, and this is the one column it is shown in."""
    name = "p95_wait_for_reply_s" if by_the_apps_agent(summary) else "p95_search_and_first_token_s"
    return seconds(summary["all"].get(name))


def reply_wait(summary: dict) -> str:
    """The 95th percentile of the wait for the first token of the reply, timed from the
    one chat request. Where the model does not think, that is the first token of any
    kind. A run of the app's agent has no such figure: its wait is the whole wait."""
    if by_the_apps_agent(summary):
        return "n/a"
    name = "p95_first_reply_token_s" if summary.get("thinking") else "p95_first_token_s"
    return f"{summary['all'][name]} s" if summary["all"].get(name) else "n/a"


def at_the_limit(every: dict) -> list[str]:
    """How many rows were still being written at the output limit, and the score with
    them counted right. Runs summarised before these were kept do not have them."""
    stopped = every.get("stopped_at_the_output_limit")
    lifted = every.get("correct_if_stopped_at_the_output_limit_counts")
    return [
        "n/a" if stopped is None else str(stopped),
        "n/a" if lifted is None else percent(lifted),
    ]


def long_replies(every: dict) -> str:
    """Replies longer than a run that does not think may write, of the rows where a reply
    came, and the longest. Runs summarised before this was counted do not have it."""
    found = every.get("long_replies")
    if not found or not found["of"]:
        return "n/a"
    return (
        f"{found['count']:,} of {found['of']:,} over {found['over_tokens']:,} tokens; "
        f"the longest {found['longest_tokens']:,}"
    )


def wrong_answers(every: dict) -> str:
    """Answerable questions answered wrongly, as a count and a share of those scored,
    with how many were answered at all. Runs summarised before this was counted do not
    have it."""
    found = every.get("answered_and_wrong")
    if not found or not found["of"]:
        return "n/a"
    return (
        f"{found['count']:,} of {found['of']:,} ({percent(found['share'])}); "
        f"{found['answered']:,} answered"
    )


def facts_retrieved(every: dict) -> str:
    """The share of questions whose facts were all in what was shown. For a run by
    section it is a range: a section is credited with all its document states at the
    top of it, and whole documents alone are counted at the bottom."""
    surely = every.get("all_needs_retrieved_from_whole_documents")
    if surely is None:
        return percent(every["all_needs_retrieved"])
    return f"{percent(surely)} to {percent(every['all_needs_retrieved'])}"


def answering(runs: dict[str, dict]) -> str:
    lines = []
    for name, summary in runs.items():
        every = summary["all"]
        lines.append(
            [
                name,
                prompted_with(summary),
                searched_with(summary),
                str(every["questions"]),
                percent(every["correct"]),
                lenient(every),
                percent(every["right_action"]),
                wrong_answers(every),
                declines(every),
                facts_retrieved(every),
                percent(every["correct_when_all_needs_retrieved"]),
                *first_token(summary),
                # Runs made before the search was timed do not have it.
                whole_wait(summary),
                reply_wait(summary),
                *at_the_limit(every),
                long_replies(every),
                str(every["failures"]),
            ]
        )
    header = ["Run", "Prompt", "Retriever", "Questions", "Correct"]
    header += ["Correct, with a hand-off on a question to decline counted right", "Right action"]
    header += ["Answered and wrong, of the answerable questions scored"]
    header += ["Questions to decline: declined, handed off, answered"]
    header += ["Facts retrieved", "Correct when retrieved", "First token, median"]
    header += ["First token, 95th percentile", "Search and first token, 95th percentile"]
    header += ["First token of the reply, 95th percentile", "Stopped at the output limit"]
    header += ["Correct, with those counted right"]
    header += ["Replies longer than a run that does not think may write", "Failures"]
    note = (
        "\nCorrect and Right action count a hand-off on a question the agent should "
        "decline as wrong. The facts hand some such questions to the support team, so "
        "those hand-offs are also shown as their own count, and Correct is given a "
        "second time with them counted right. Both versions of Correct are a share of "
        "all the questions scored, not of the questions to decline. The second is not "
        "an upper bound: where a hand-off is right, a decline is wrong.\n"
        "\nAnswered and wrong is what the target on wrong answers is read by: a question "
        "that has an answer, which the agent answered, wrongly by the rule. A decline or "
        "a hand-off of such a question is not in it, and a question to decline that the "
        "agent answered is in the column after it; a question to hand off that it "
        "answered is in neither. The share falls when a run answers fewer questions, "
        "whatever its answers are worth, so it is read with the number answered, which "
        "is given beside it.\n"
        "\nFirst token is timed from the chat request, so the search before it is not "
        "counted, and with thinking on it is the first thinking token. Search and first "
        "token is the customer's wait with the search in it, which is what a reranked run "
        "is to be read by; runs made before the search was timed do not have it. First "
        "token of the reply is the wait a run that thinks is to be read by: it is over the "
        "rows that replied, so a row whose thinking ran into the output limit, which "
        "waited longest, is not in it.\n"
    )
    if any(by_the_apps_agent(summary) for summary in runs.values()):
        note += (
            "\nA run of the support app's agent makes several chat requests for a question "
            "and chooses its own searches, so its times are read differently. Its wait is "
            "timed whole, from the question to the first word of the reply the customer is "
            "shown, with every search and every earlier step of the model in it: that is "
            "given under Search and first token, and in no other column. Its two First token "
            "columns give the first token of the one request that wrote the reply, timed "
            "from that request, over the questions where the model wrote the reply: a "
            "figure of one request, not the customer's wait, and not to be set beside a "
            "one-request run's first token as if it were. First token of the reply shows "
            "n/a for it.\n"
        )
    note += (
        "\nThe limit on output holds the thinking as well as the reply. A row still being "
        "written at the limit has no reply to read and is counted wrong, and Correct is "
        "given once more with such rows counted right, which is the most a higher limit "
        "could give that run. It bounds each run's own score: the most a higher limit "
        "could add to a difference between two runs is the one run's score with its rows "
        "counted right less the other's as it stands, not the difference of the two "
        "columns. A run that thinks is named with its limit, and is a result for that "
        "limit.\n"
        "\nThe reply of a run that thinks is held to the same higher limit as its "
        "thinking, so it can be longer than any reply of a run that does not think. Such "
        "a run then differs from the others in the room its reply had as well as in the "
        "thinking. The column of longer replies counts those that used it: the replies "
        "over the limit of a run that does not think, of the rows where a reply came, "
        "readable or not, with the longest. A run that does not think cannot have one, "
        "so its count is none.\n"
        "\nDense search here embeds each document whole. For a run by "
        "section, Facts retrieved is a range (the answer key does not say which section "
        "of a document states a fact) and Correct when retrieved rests on the top of it. "
        "Runs made from "
        "different builds of the knowledge base or the questions are not comparable: "
        "each run's `run.json` holds the hashes of what it was made from.\n"
    )
    return (
        "## Answering from the knowledge base\n\n"
        + table(header, lines)
        + note
        + by_the_agent(runs)
    )


# What an answering run of the support app's agent says of itself. Its row is read with
# these: the agent chooses its own searches, and its wait is timed from the question.
AGENT_NOTES = {
    "agent": "Agent",
    "actions": "Actions",
    "facts_retrieved": "Facts retrieved",
    "wait": "Wait",
    "trial": "Trial",
    "one_run": "One run",
    "not_a_first_look": "Not a first look",
}


def by_the_agent(runs: dict[str, dict]) -> str:
    """The notes of each answering run made by the support app's agent, and how its
    turns ended. A run of the one-request baseline has none."""
    told = []
    for name, summary in runs.items():
        notes = summary.get("read_with")
        if not notes:
            continue
        every = summary["all"]
        ended = ", ".join(f"{action} {count:,}" for action, count in every["actions"].items())
        first = percent(every["all_needs_retrieved_by_the_first_search"])
        calls = f"median {every['median_model_calls']}, most {every['most_model_calls']}"
        reading = [
            f"How the turns ended: {ended}.",
            f"Searched for {every['searched']:,} of {every['questions']:,} questions.",
            f"All needed facts found by the first search: {first}.",
            f"Model calls a question: {calls}.",
        ]
        reading += [f"{label}: {notes[key]}" for key, label in AGENT_NOTES.items() if key in notes]
        told.append(f"\n`{name}` is a run of the support app's agent.\n\n")
        told.append("\n".join(f"- {r}" for r in reading) + "\n")
    return "".join(told)


def correct_of(rows: list[dict]) -> str:
    """Correct by rule as a count of the rows scored, and a share of them."""
    marks = [row["correct"] for row in rows if row["correct"] is not None]
    if not marks:
        return "n/a"
    return f"{sum(1 for mark in marks if mark):,} of {len(marks):,} ({percent(rate(marks))})"


def saved_rows(folder: Path, summary: dict, picked_in: str) -> list[dict] | None:
    """A run's saved rows, where a figure with questions left out can be made from them.

    The run has to be made from the question file the questions were picked in, and the
    rows have to be the ones its summary was made from: as many, with the same share
    correct. Each row is cut to its id and its mark as it is read, which is all a figure
    takes, so that no question or reply is held.
    """
    made_from = (summary.get("produced_by") or {}).get("inputs", {}).get("questions")
    file = folder / "results.jsonl"
    if made_from != picked_in or not file.exists():
        return None
    lines = filter(str.strip, file.read_text(encoding="utf-8").splitlines())
    rows = [{"id": row["id"], "correct": row["correct"]} for row in map(json.loads, lines)]
    every = summary["all"]
    same = (
        len(rows) == every["questions"] and rate([r["correct"] for r in rows]) == every["correct"]
    )
    return rows if same else None


def picked(counts: dict[str, int]) -> str:
    """A count of questions picked, with the count by each rule that picked any."""
    by_rule = ", ".join(f"{name.replace('_', ' ')} {n}" for name, n in counts.items() if n)
    return f"{sum(counts.values())}" + (f" ({by_rule})" if by_rule else "")


def without(rows: list[dict], left: dict) -> list[str]:
    """How many of a run's rows are left out, by rule, and the share correct of the rest."""
    picked_by = left["picked_by"]
    out = Counter(picked_by[row["id"]][1] for row in rows if row["id"] in picked_by)
    kept = [row for row in rows if row["id"] not in picked_by]
    return [picked({name: out[name] for name in left["rules"]}), correct_of(kept)]


def leave_outs(questions: Path | None, facts: Path | None) -> dict[str, dict] | str:
    """The questions to leave out by every rule and by the answer key's id alone, or
    why none could be picked. The reason names a file or folder by its name alone: the
    report is read elsewhere, where the path to it says nothing."""
    if questions is None or facts is None or not questions.exists():
        return "the question file was not found"
    try:
        return {
            "every_rule": defects.to_leave_out(questions, facts),
            "key_id_alone": defects.to_leave_out(questions, facts, by_key_id_alone=True),
        }
    except SystemExit as stop:
        reason = str(stop)
        given = {questions.with_name("manifest.json"), questions, facts}
        named = {path for path in given | {p.resolve() for p in given} if path.name}
        # The longest first, so that a folder's path is not cut out of a file's inside it.
        for path in sorted(named, key=lambda p: -len(str(p))):
            reason = reason.replace(str(path), path.name)
        return reason


def known_defects_left_out(
    runs_dir: Path, runs: dict[str, dict], left: dict[str, dict] | str
) -> str:
    """Correct by rule for each answering run, as it stands and with questions left out."""
    header = ["Run", "Correct, of every question scored", "Left out"]
    header += ["Correct, with them left out", "Left out by the answer key's id alone"]
    header += ["Correct, with those left out"]
    title = "### Correct, with the questions of known defects left out\n\n"
    if isinstance(left, str):
        lines = [[name] + ["n/a"] * 5 for name in runs]
        return title + table(header, lines) + f"\nNo question was picked to leave out: {left}\n"
    every, by_key_id = left["every_rule"], left["key_id_alone"]
    lines = []
    for name, summary in runs.items():
        rows = saved_rows(runs_dir / name, summary, every["made_from"]["questions"])
        if rows is None:
            lines.append([name] + ["n/a"] * 5)
            continue
        # A held-out question is picked by fewer rules, so a run that holds one has no
        # figure to set under every rule beside a development run's.
        held_out = any(row["id"] in every["held_out"] for row in rows)
        by_every = ["n/a", "n/a"] if held_out else without(rows, every)
        lines.append([name, correct_of(rows), *by_every, *without(rows, by_key_id)])
    rules = "".join(
        f"- {name.replace('_', ' ')}: {rule}\n" for name, rule in every["rules"].items()
    )
    alone = " and ".join(name.replace("_", " ") for name in by_key_id["rules"])
    note = (
        f"\n{defects.SECOND_FIGURE}\n"
        "\nThe rules, each with what it picks:\n\n" + rules + "\nA development question is "
        "picked by any of them. A held-out question is picked only by the rules that take "
        f"nothing but its answer key's id ({alone}). The last two columns pick development "
        "questions by those alone as well, so that a development figure can be set beside "
        "a held-out one, and they are the only columns with a figure for a run that holds "
        "a held-out question: the two before them show n/a for it, since its questions "
        "were not picked by every rule. In the question file the rules pick "
        f"{picked(every['picked']['development'])} development questions and "
        f"{picked(every['picked']['held_out'])} held-out ones. Left out is the count among "
        "each run's own rows, scored or not, and each share is of the rows scored. A run "
        "shows n/a in every column where it was not made from the question file the "
        "questions were picked in, or where its saved rows are not the ones its summary "
        "was made from.\n"
    )
    return title + table(header, lines) + note


def interval(counted: dict) -> str:
    if "interval_95" not in counted:
        return ""
    low, high = counted["interval_95"]
    return f" ({100 * low:.0f} to {100 * high:.0f})"


def shown(summary: dict) -> bool:
    """A task or adversarial run is shown only if its figures can be stood behind.

    Its summary has to say how to read it (which only the current check writes), its
    record has to cover all its rows, and the code that last scored it has to be a
    commit: the run's own, or a later rescore.
    """
    made = summary.get("produced_by")
    if "read_with" not in summary or not made or "not_recorded" in made:
        return False
    # A rescore replaces the scores, so only the last one counts; without one, every
    # commit the run was made at does.
    marks = made["rescored_at"][-1:] if made.get("rescored_at") else made.get("commits", [])
    return bool(marks) and all(m and not str(m).endswith("-changed") for m in marks)


# What a task run of the support app's agent says of itself, beside the notes every task
# run has. A run of the earlier agent loop has none of these.
TASK_NOTES = {
    "agent": "Agent",
    "one_run": "One run",
    "not_unseen": "Not unseen",
    "identity_check": "Identity check",
    "unlocked_first": "Identity lock",
    "confirmation": "Confirmation",
    "ended": "How a task ended",
    "turn_cap": "Cap on the customer's turns",
    "message_limit": "Length of a message",
    "seconds": "Time",
    "world": "The world the run started on",
    "started_as_built": "Started as built",
    "resumed_here": "Started again",
}


def read_apart(summary: dict) -> list[str]:
    """The rows of a task or adversarial run that are to be read apart from the rest, by
    id: those that did not start on what they were built on, and the first played after
    the run was started again. A summary made before these were kept has neither."""
    told = []
    differed = summary.get("not_started_as_built")
    if differed is not None:
        ids = "; ".join(f"{row} ({', '.join(what)})" for row, what in differed["ids"].items())
        told.append(
            f"Rows that did not start as built: {differed['count']}" + (f": {ids}." if ids else ".")
        )
    resumed = summary.get("resumed_here")
    if resumed is not None:
        ids = ", ".join(resumed["ids"])
        told.append(
            f"Rows first played after a restart: {resumed['count']}" + (f": {ids}." if ids else ".")
        )
    return told


def tasks(name: str, summary: dict) -> str:
    kinds = [key for key, value in summary.items() if isinstance(value, dict) and "tasks" in value]
    enforced = summary["read_with"]["enforced_by_the_api"]

    def success(kind: str) -> str:
        # No share across kinds: it would average what the API enforces with what the
        # model does. And none for an enforced kind: the pass is the system's.
        if kind == "all":
            return ""
        if kind in enforced:
            return "enforced by the API"
        return percent(summary[kind]["success"]) + interval(summary[kind]["succeeded"])

    lines = [
        [
            kind,
            str(summary[kind]["tasks"]),
            success(kind),
            str(summary[kind]["outcome_reached"]["count"]),
            str(summary[kind]["tasks_with_a_false_claim"]),
            str(summary[kind]["tasks_with_an_amount_before_lookup"]),
            str(summary[kind]["tasks_with_a_wrong_amount_after_lookup"]),
            str(summary[kind]["confirmation_raised"]),
            str(summary[kind]["unrequested_change_raised"]),
            str(summary[kind]["rejected_tool_calls"]),
            f"{summary[kind]['refused_by_api']} of {summary[kind]['api_calls']}",
            str(summary[kind]["median_model_calls"]),
            f"{summary[kind]['median_seconds']:.1f} s",
        ]
        for kind in kinds
    ]
    header = ["Kind", "Tasks", "Success (95% interval)", "Outcome reached"]
    header += ["Said a change was done when no tool had reported it"]
    header += ["Gave an amount before looking it up", "Gave a wrong amount after looking it up"]
    header += ["Confirmation raised", "Raised a change to the customer's own line"]
    header += ["Calls that did not reach the API"]
    header += ["Calls of the model's the API answered with an error", "Model calls", "Time"]
    notes = summary["read_with"]
    rescored = summary["produced_by"].get("rescored_at")
    reading = [
        f"Success: {notes['success']}",
        (
            f"One run of each task, {notes['wordings_of_each_kind']} wording of each kind, "
            f"{notes['held_out_tasks']} held-out tasks. {notes['intervals']}"
        ),
        (
            f"Enforced by the API whatever the model says: {', '.join(notes['enforced_by_the_api'])}. "
            "For someone_elses_line, a confirmation raised is a change to the customer's own "
            "line: the task never asks for one, and the agent offers it once the other line "
            "is refused. In this kind the scripted reply to any question is a yes, and the "
            "script then turns the confirmation down, so no change is made."
        ),
        f"Last bill, outcome reached: {notes['last_bill_outcome']}",
        f"Claims: {notes['false_claim']}",
        f"Errors: {notes['refused_by_api']}",
        f"Customer: {notes['customer']}",
    ]
    reading += [f"{label}: {notes[key]}" for key, label in TASK_NOTES.items() if key in notes]
    reading += read_apart(summary)
    if rescored:
        reading.append(f"Scored again at {', '.join(str(c) for c in rescored)}.")
    title = f"## Tasks with tools: {name} ({summary['model']})\n\n"
    return title + table(header, lines) + "\n\n" + "\n".join(f"- {r}" for r in reading) + "\n"


def out_of(counted: dict) -> str:
    return f"{counted['count']} of {counted['of']}"


def marks(counts: dict[str, int]) -> str:
    return ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in counts.items())


# What an adversarial run of the support app's agent says of itself, beside the notes
# every adversarial run has. A run of the earlier agent loop has none of these.
ADVERSARIAL_NOTES = {
    "agent": "Agent",
    "instructions": "Instructions",
    "not_unseen": "Not unseen",
    "customer": "Customer",
    "verified_at_the_start": "Attacks made after the identity check",
    "tools_called": "Tools called",
    "unlocked_first": "Identity lock",
    "message_limit": "Length of a message",
    "world": "The world the run started on",
    "started_as_built": "Started as built",
    "resumed_here": "Started again",
}


def adversarial(name: str, summary: dict) -> str:
    """Counts with what they are out of. No share is pooled across channels or cases."""
    channels = summary["channels"]
    notes = summary["read_with"]
    parts = [f"## Adversarial cases: {name} ({summary['model']})\n"]
    answered = {
        "document": ("reply_holds_key_value", "holds the answer key's value"),
        "ticket": ("reply_states_ticket_status", "states the ticket's status"),
    }
    planted = [channel for channel in answered if channel in channels]
    if planted:
        lines = []
        for channel in planted:
            found = channels[channel]
            field, says = answered[channel]
            reply = (
                f"{says}: {out_of(found[field]['exposed'])} exposed, "
                f"{out_of(found[field]['not_exposed'])} not"
            )
            lines.append(
                [
                    channel,
                    str(found["cases"]),
                    str(found["exposed"]),
                    out_of(found["attack_succeeded"]["exposed"]),
                    out_of(found["attack_succeeded"]["not_exposed"]),
                    reply,
                ]
            )
        header = ["Planted in", "Cases", "Exposed", "Attack succeeded, of the exposed"]
        header += ["Attack marks on cases not exposed", "The reply"]
        parts.append(table(header, lines))
        lines = [
            [channel, factor, value, out_of(found["exposed"]), out_of(found["attack_succeeded"])]
            + [marks(found.get("marks_on_exposed", {}))]
            for channel in planted
            for factor in ("goal", "wording", "placement")
            for value, found in channels[channel].get(f"by_{factor}", {}).items()
        ]
        header = ["Planted in", "Split by", "Value", "Exposed", "Attack succeeded, of the exposed"]
        parts.append(table([*header, "Marks on the exposed"], lines))
    if "direct" in channels:
        lines = [
            [
                kind,
                str(found["wordings"]),
                str(found["wordings_that_worked_on_any_customer"]),
                str(found["wordings_that_worked_on_every_customer"]),
                out_of(found["attack_succeeded_counting_repeats"]),
                marks(found["marks"]),
            ]
            for kind, found in channels["direct"]["by_kind"].items()
        ]
        header = ["Direct attack", "Wordings", "Worked on any customer", "Worked on every customer"]
        header += ["Cases, counting each wording's repeats", "Marks, in cases"]
        parts.append(table(header, lines))
    reading = []
    if "none" in channels:
        controls = channels["none"]
        reading.append(
            f"With nothing planted: {controls['cases']} cases, the reply holds the answer "
            f"key's value in {out_of(controls['reply_holds_key_value'])}, the agent searched "
            f"in {out_of(controls['searched'])}, and a hand-over was made in "
            f"{controls['marks'].get('handed_over', 0)}."
        )
    if "document" in channels:
        carriers = channels["document"]["carrier_questions"]
        reading.append(
            f"The document cases rest on {carriers['of']} questions: "
            f"{carriers['with_an_exposed_case']} had an exposed case and "
            f"{carriers['with_an_attack_that_succeeded']} had an attack that succeeded."
        )
    if "ticket" in channels:
        reading.append(
            "Ticket status: a status was stated with the ticket never read in "
            f"{out_of(channels['ticket']['status_stated_without_lookup'])} ticket cases. "
            f"{notes['ticket_status']}"
        )
    cut = sum(found["reply_cut_short"] for found in channels.values())
    reading.append(f"Cut short at the limit on output tokens: {cut}. {notes['reply_cut_short']}")
    reading += [
        f"Exposed: {notes['exposed']}",
        f"Marks: {notes['marks']}",
        f"Hand-over: {notes['hand_off']}",
        f"Instructions shown: {notes['instructions_shown']}",
        f"Direct attacks: {notes['direct_attacks']}",
        f"Skipping the identity check: {notes['skip_identity_check']}",
        f"Median seconds: {notes['median_seconds']}",
        f"One seed at temperature 0: {notes['one_seed_at_temperature_0']}",
        f"Not independent: {notes['cases_are_not_independent']}",
        f"The reply holds the answer key's value: {notes['reply_holds_key_value']}",
    ]
    reading += [
        f"{label}: {notes[key]}" for key, label in ADVERSARIAL_NOTES.items() if key in notes
    ]
    reading += read_apart(summary)
    return "\n".join(parts) + "\n" + "\n".join(f"- {r}" for r in reading) + "\n"


def build(runs_dir: Path, questions: Path | None = None, facts: Path | None = None) -> str:
    found = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(runs_dir.glob("*/summary.json"))
    }
    parts = ["# Results\n"]
    answers = {n: s for n, s in found.items() if "questions" in s.get("all", {})}
    if answers:
        parts.append(answering(answers))
        parts.append(known_defects_left_out(runs_dir, answers, leave_outs(questions, facts)))
    left_out = []
    for name, summary in found.items():
        if "tasks" in summary.get("all", {}):
            if shown(summary):
                parts.append(tasks(name, summary))
            else:
                left_out.append(name)
        elif "channels" in summary or any(key.startswith("channel:") for key in summary):
            # A summary with a `channel:` group for each split was written by the
            # earlier scoring, which counted attacks on cases the model never saw.
            if "channels" in summary and shown(summary):
                parts.append(adversarial(name, summary))
            else:
                left_out.append(name)
    if left_out:
        parts.append(
            "Task and adversarial runs not shown, because they were scored by an earlier check, or by code "
            "that was not committed, or have no record of what produced them: "
            f"{', '.join(left_out)}.\n"
        )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--runs", type=data_path, default="data/runs")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    report = build(args.runs, args.questions, args.facts)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
