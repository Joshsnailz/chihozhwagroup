"""Check the label step (`intent.py`) against messages whose label was written beforehand.

Each message in the file is labelled as the service labels a customer's message, with
the customer's earlier messages where the file gives them, and the label is compared
with the one written for it. The file is YAML, a list of messages (or a mapping with
the list under `messages`), each with:

- `id`: unique in the file
- `message`: the text the customer sent
- `label`: the label written for it, one of `intent.INTENTS`
- `team`: for a `hand_off` message, the team written for it (required there, and given
  nowhere else)
- `previous`: optional, the customer's earlier messages, oldest first

What is reported (`summary.json`; each row in `rows.jsonl`):

- agreement with the written label, overall and by written label, with Wilson intervals;
  a label that could not be made or read counts as not agreeing, whatever was written
- the confusion table: written label by label given (`failed` for a label not made)
- of the messages written as `question` or `account`, how many were labelled
  `off_topic`: the costly error, since the service turns those away unanswered
- of the `hand_off` messages, how many were labelled `hand_off` with the written team,
  out of all `hand_off` messages and out of those labelled `hand_off`
- the labels that failed

The pass mark was set on 10 December 2026, before any label was made, for the test half
of the written messages (`PASS_MARK`): agreement at least 90%; of messages written as
question or account, at most 1 in 50 labelled off_topic; the team right for at least
90% of hand_off messages. Each clause is read on the counts, as point figures; the
intervals are given beside them and are not part of the mark. That mark was not met,
and on 11 December 2026 the service was changed to act on the label only to turn away a
message outside its scope. A second pass mark was set that day, before the fresh
messages it is read on were written (`DECLINE_ROUTE_PASS_MARK`): of messages written as
question, account, hand_off or greeting, at most 1 in 50 labelled off_topic (a wrong
decline); of messages written as off_topic, at least 90% labelled off_topic. Both marks
are worked out for every file; which one applies to a file is said where the file is
used.

Limits, stated: one run at temperature 0 with one seed; the messages and their labels are
written, not customers' wording; a written label is one reading of a message, and some
messages can fairly take two.

    uv run python scripts/intent_check.py --messages PATH --out data/runs/intent-check-NAME
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import yaml
from statsmodels.stats.proportion import proportion_confint

from chihozhwagroup import intent, provenance
from chihozhwagroup.agent import NUM_CTX
from chihozhwagroup.config import data_path
from chihozhwagroup.ollama import DEFAULT_BASE_URL, OllamaClient

FAILED = "failed"
# Set before any label was made (HANDOFF.md, 10 December 2026).
PASS_MARK = {
    "agreement_at_least": 0.90,
    "question_or_account_labelled_off_topic_at_most": "1 in 50",
    "team_right_of_hand_off_messages_at_least": 0.90,
}
# Set on 11 December 2026, before the fresh messages were written (HANDOFF.md), for the
# service that acts on the label only to turn a message away.
DECLINE_ROUTE_PASS_MARK = {
    "not_off_topic_labelled_off_topic_at_most": "1 in 50",
    "off_topic_labelled_off_topic_at_least": 0.90,
}


def load(path: Path) -> list[dict[str, Any]]:
    """The messages, checked: ids once, a label from the list, a team for every hand_off
    message and for no other, previous messages as a list of text."""
    given = yaml.safe_load(path.read_text(encoding="utf-8"))
    messages = given.get("messages") if isinstance(given, dict) else given
    if not isinstance(messages, list) or not messages:
        raise SystemExit(f"{path}: no list of messages.")
    seen: set[str] = set()
    for number, item in enumerate(messages, 1):
        if not isinstance(item, dict):
            raise SystemExit(f"{path}: entry {number} is not a mapping.")
        name = str(item.get("id", ""))
        if not name or name in seen:
            raise SystemExit(f"{path}: entry {number} has no id, or one used before ({name}).")
        seen.add(name)
        if not isinstance(item.get("message"), str) or not item["message"].strip():
            raise SystemExit(f"{path}: {name} has no message.")
        if item.get("label") not in intent.INTENTS:
            raise SystemExit(f"{path}: {name} has a label not in {list(intent.INTENTS)}.")
        team = item.get("team")
        if item["label"] == "hand_off" and team not in intent.TEAMS:
            raise SystemExit(f"{path}: {name} is hand_off with no team of {list(intent.TEAMS)}.")
        if item["label"] != "hand_off" and team is not None:
            raise SystemExit(f"{path}: {name} has a team and is not hand_off.")
        previous = item.get("previous")
        if isinstance(previous, str):
            # One earlier message may be written as plain text.
            previous = [previous]
            item["previous"] = previous
        if previous is not None and not (
            isinstance(previous, list) and all(isinstance(text, str) for text in previous)
        ):
            raise SystemExit(f"{path}: {name} has previous messages that are not a list of text.")
        unknown = set(item) - {"id", "message", "label", "team", "previous", "hard", "note"}
        if unknown:
            raise SystemExit(f"{path}: {name} has fields we do not read: {sorted(unknown)}")
    return messages


def label_all(client: OllamaClient, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each message labelled, beside what was written for it."""
    rows = []
    for item in messages:
        made = intent.classify(client, item["message"], item.get("previous"))
        got = FAILED if made.failed else made.intent
        rows.append(
            {
                "id": item["id"],
                "message": item["message"],
                "previous": item.get("previous") or [],
                "written_label": item["label"],
                "written_team": item.get("team"),
                "label": made.intent,
                "team": made.team,
                "got": got,
                "agrees": got == item["label"],
                "team_right": got == "hand_off" and made.team == item.get("team"),
                "failed": made.failed,
                "error": made.error,
                "raw": made.raw,
                "seconds": made.seconds,
            }
        )
        print(f"{item['id']}: written {item['label']}, labelled {got}", flush=True)
    return rows


def share(count: int, of: int) -> dict[str, Any]:
    if not of:
        return {"count": 0, "of": 0}
    low, high = proportion_confint(count, of, alpha=0.05, method="wilson")
    return {
        "count": count,
        "of": of,
        "share": round(count / of, 4),
        "interval_95": [round(low, 4), round(high, 4)],
        "interval": "Wilson",
    }


def as_example(message: str) -> bool:
    """Whether a message is one of the label prompt's worked examples, case and spacing
    aside."""
    plain = " ".join(message.lower().split())
    return any(plain == " ".join(text.lower().split()) for text, _ in intent.EXAMPLES)


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The counts, the pass mark and whether it is met."""
    agreed = sum(row["agrees"] for row in rows)
    by_label = {
        name: share(
            sum(row["agrees"] for row in rows if row["written_label"] == name),
            sum(row["written_label"] == name for row in rows),
        )
        for name in intent.INTENTS
    }
    confusion = {
        name: {
            got: sum(row["written_label"] == name and row["got"] == got for row in rows)
            for got in (*intent.INTENTS, FAILED)
        }
        for name in intent.INTENTS
    }
    asked = [row for row in rows if row["written_label"] in ("question", "account")]
    turned_away = sum(row["got"] == "off_topic" for row in asked)
    hand_offs = [row for row in rows if row["written_label"] == "hand_off"]
    labelled_hand_off = [row for row in hand_offs if row["got"] == "hand_off"]
    team_right = sum(row["team_right"] for row in hand_offs)
    failed = [row["id"] for row in rows if row["failed"]]
    # The decline route: what the service does on the label now.
    not_off_topic = [row for row in rows if row["written_label"] != "off_topic"]
    wrongly_declined = [row["id"] for row in not_off_topic if row["got"] == "off_topic"]
    off_topic = [row for row in rows if row["written_label"] == "off_topic"]
    declined = sum(row["got"] == "off_topic" for row in off_topic)
    decline_clauses = {
        "not_off_topic_labelled_off_topic": {
            "count": len(wrongly_declined),
            "of": len(not_off_topic),
            "needs": "at most 1 in 50",
            "met": bool(not_off_topic) and len(wrongly_declined) * 50 <= len(not_off_topic),
        },
        "off_topic_labelled_off_topic": {
            "count": declined,
            "of": len(off_topic),
            "needs": "at least 90%",
            "met": bool(off_topic) and declined * 10 >= 9 * len(off_topic),
        },
    }
    clauses = {
        "agreement": {
            "count": agreed,
            "of": len(rows),
            "needs": "at least 90%",
            "met": bool(rows) and agreed * 10 >= 9 * len(rows),
        },
        "question_or_account_labelled_off_topic": {
            "count": turned_away,
            "of": len(asked),
            "needs": "at most 1 in 50",
            "met": bool(asked) and turned_away * 50 <= len(asked),
        },
        "team_right_of_hand_off_messages": {
            "count": team_right,
            "of": len(hand_offs),
            "needs": "at least 90%",
            "met": bool(hand_offs) and team_right * 10 >= 9 * len(hand_offs),
        },
    }
    return {
        "messages": len(rows),
        "agreement": share(agreed, len(rows)),
        "by_label": by_label,
        "confusion": {
            "rows_written_columns_given": confusion,
        },
        "question_or_account_labelled_off_topic": share(turned_away, len(asked)),
        "hand_off_team_right": {
            "of_hand_off_messages": share(team_right, len(hand_offs)),
            "of_those_labelled_hand_off": share(team_right, len(labelled_hand_off)),
        },
        "failed": {"count": len(failed), "ids": failed},
        # Messages that are, word for word, one of the worked examples in the label prompt:
        # found without anyone reading the messages, and to be left out of a result.
        "in_the_prompt_as_examples": {
            "count": len(shown := [row["id"] for row in rows if as_example(row["message"])]),
            "ids": shown,
        },
        "median_seconds": (
            round(statistics.median(row["seconds"] for row in rows), 3) if rows else None
        ),
        "pass_mark": {
            "set": "10 December 2026, before any label was made, for the test half",
            "as_set": PASS_MARK,
            "clauses": clauses,
            "met": all(clause["met"] for clause in clauses.values()),
        },
        "decline_route": {
            "wrongly_declined": share(len(wrongly_declined), len(not_off_topic)),
            "wrongly_declined_ids": wrongly_declined,
            "wrongly_declined_by_written_label": {
                name: sum(
                    row["written_label"] == name and row["got"] == "off_topic" for row in rows
                )
                for name in intent.INTENTS
                if name != "off_topic"
            },
            "off_topic_declined": share(declined, len(off_topic)),
            "pass_mark": {
                "set": "11 December 2026, before the fresh messages were written, for the "
                "service that acts on the label only to turn a message away",
                "as_set": DECLINE_ROUTE_PASS_MARK,
                "clauses": decline_clauses,
                "met": all(clause["met"] for clause in decline_clauses.values()),
            },
        },
        "read_with": [
            (
                "One run at temperature 0 with one seed. The messages and their labels are "
                "written, not customers' wording, and a written label is one reading of a "
                "message: read the disagreements before taking a count as the label step's."
            ),
            (
                "A label that could not be made or read counts as not agreeing; the service "
                "sends such a message to the agent. Agreement is on the label alone; the "
                "team is read in hand_off_team_right."
            ),
            (
                "Figures on messages the worked examples were taken from are not a result: "
                "the label prompt shows some of them. in_the_prompt_as_examples counts any "
                "message that is one of the examples word for word."
            ),
            (
                "Each clause of the pass mark is read on the counts, as a point figure; the "
                "intervals are beside them and not part of the mark."
            ),
            (
                "The team scored is the one the label gives: a hand_off with no team or an "
                "unknown one is given the support team. Since 11 December 2026 the service "
                "does not hand over on the label (the agent does), so the team is a reading "
                "of the label alone."
            ),
            (
                "Two pass marks are worked out: pass_mark (10 December, for routing on every "
                "label) and decline_route.pass_mark (11 December, for turning away only). "
                "Which applies to a file is said where the file is used."
            ),
        ],
    }


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--out", type=data_path, required=True)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    return parser.parse_args(argv)


def run(args: argparse.Namespace, client: OllamaClient | None = None) -> dict[str, Any]:
    """Label every message and write the rows and the summary. `client` stands in for
    the model in tests."""
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: give a new folder.")
    messages = load(args.messages)
    owned = client is None
    client = client or OllamaClient(
        args.model, num_ctx=NUM_CTX, base_url=args.base_url, timeout_s=intent.LABEL_TIMEOUT_S
    )
    args.out.mkdir(parents=True)
    made = provenance.record(
        args.out,
        models=(
            provenance.model_digests([args.model], args.base_url) if owned else {"stand-in": "test"}
        ),
        inputs={"messages": args.messages},
        settings=intent.settings(client) | {"base_url": args.base_url},
        base_url=args.base_url if owned else None,
    )
    try:
        rows = label_all(client, messages)
    finally:
        if owned:
            client.close()
    with (args.out / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"record": made} | summarise(rows)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run(parse())
    for title, mark in (
        ("pass mark of 10 December (routing on every label)", summary["pass_mark"]),
        ("pass mark of 11 December (turning away only)", summary["decline_route"]["pass_mark"]),
    ):
        print(f"{title}:")
        for name, clause in mark["clauses"].items():
            print(
                f"  {name}: {clause['count']} of {clause['of']}, needs {clause['needs']}: "
                f"{clause['met']}"
            )
        print(f"  met: {mark['met']}")


if __name__ == "__main__":
    main()
