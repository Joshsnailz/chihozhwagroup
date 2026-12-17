"""Reword the questions the way customers write, and keep only rewordings that still ask the same thing.

The questions are built from templates, and the documents from the same facts, so the
two share their words. Keyword search then finds the right document from the wording
alone (`scripts/check_question_sets.py`), and the set cannot tell one retriever from
another. Here a language model rewrites each question in a customer's voice. It is a
different model family from the one being tested and from the one that judges answers.
It is never shown a document.

A rewording is only useful if it still asks for the same thing, because the answer key
stays as it was. Two checks decide that:

1. Slots, in code. The product names, place names and numbers of the original must all
   be in the rewording, and it must not name a product the original does not.
2. Round trip, with a second model. The rewording is shown with five plain questions:
   the original and four near misses about the same product or of the same kind, one
   of them the original turned round ("before" for "after") where that can be done.
   The model has to pick the original. The same test on the unchanged original measures how
   often the checker is wrong by itself.

Every result is appended to a file as it is made, so a run can be stopped and resumed,
and the question sets can be rebuilt from that file without a model.

    uv run python -m chihozhwagroup.rewording write --sample 200
    uv run python -m chihozhwagroup.rewording check
    uv run python -m chihozhwagroup.rewording apply

The questions to decline are only in the generation set, so they are reworded apart
from the retrieval set. Every step is given the set, because the default is the
retrieval set, which holds none of them:

    uv run python -m chihozhwagroup.rewording write --set generation.jsonl --expected decline --out data/rewording-declines
    uv run python -m chihozhwagroup.rewording check --set generation.jsonl --out data/rewording-declines
    uv run python -m chihozhwagroup.rewording apply --set generation.jsonl --out data/rewording-declines
"""

import argparse
import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

from chihozhwagroup import provenance
from chihozhwagroup.config import data_path
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.questions import Bank, Question, family, small

WRITER = "granite3.3:8b"
CHECKER = "mistral-nemo:12b"
NUM_CTX = 4096
TEMPERATURE = 0.7
# The checker answers with one number.
CHECKER_REPLY_TOKENS = 20
ATTEMPTS = 3
OPTIONS = 5
# Hand-off requests are already written by hand in a customer's words.
LEFT_AS_WRITTEN = ("hand_off",)
PILOT_MIX = {
    "lookup": 80,
    "compute": 30,
    "compare": 30,
    "eligibility": 30,
    "procedure": 15,
    "history": 15,
}

VOICES = (
    "in a hurry, typing on a phone, all lower case, no greeting",
    "polite and slightly formal, full sentences",
    "explains their own situation in one sentence first, then asks",
    "irritated after a bad experience, but not rude",
    "not technical, unsure of the proper terms, uses everyday words",
    "chatty and friendly, British English",
    "writes like a text message, as short as it can be",
    "asking on behalf of a parent or partner",
    "businesslike, comparing providers before deciding",
    "speaks English as a second language: simple, slightly unidiomatic sentences",
)

WRITER_SYSTEM = """\
You write the messages customers send to the support chat of Chihozhwa Group, a UK \
mobile and broadband provider.

You are given what one customer wants to know, stated plainly, and a description of \
that customer. Write the single message this customer would send.

Rules:
- Ask for exactly the same thing. Add nothing and drop nothing.
- Copy every item under "Keep exactly" into the message, spelled as given.
- Everything else is in your own words. Do not reuse the phrasing of the plain \
statement. Customers do not use the company's terms.
- Keep the direction of the question: "before" stays before, "cheaper" stays cheaper.
- The message must still pin down the one thing asked for. Do not make it vaguer.
- Name no product, place or company that is not in the plain statement. No square \
brackets and no placeholders.
- One message of at most 45 words. Do not answer it.
"""

# Invented products, none of which is in the facts. A rewording that repeats one of these
# names has copied an example, and is turned down.
EXAMPLE_NAMES = ("Orbit", "Screen Cover", "Peru")
# Other ways customers write a name or a number, accepted in place of it.
SHORT_FORMS = {
    "united arab emirates": ("uae", "the emirates"),
    "united states": ("usa", "us", "the states", "america"),
    "united kingdom": ("uk",),
}
NUMBER_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
OPPOSITES = (
    ("before", "after"),
    ("change from", "change to"),
    ("cheaper", "dearer"),
    ("costs less", "costs more"),
    ("more", "less"),
    ("faster", "slower"),
    ("shorter", "longer"),
    ("lower", "higher"),
    ("better", "worse"),
    ("earliest", "latest"),
    ("smallest", "largest"),
    ("most", "fewest"),
    ("first", "last"),
)
EXAMPLES = (
    (
        "What is the monthly price of Orbit Max?",
        ["Orbit Max"],
        VOICES[0],
        "how much would orbit max set me back each month",
    ),
    (
        "Which gives more data, Orbit Max or Orbit Lite?",
        ["Orbit Max", "Orbit Lite"],
        VOICES[2],
        (
            "I stream a lot on the train so I burn through my allowance. Between Orbit Max "
            "and Orbit Lite, which one lets me use more before I run out?"
        ),
    ),
    (
        "Can I add Screen Cover to Orbit Lite?",
        ["Screen Cover", "Orbit Lite"],
        VOICES[7],
        (
            "My mum's on Orbit Lite and keeps dropping her phone. Is she allowed to put "
            "Screen Cover on that?"
        ),
    ),
    (
        "What do 3 days in Peru cost on Orbit Max?",
        ["Peru", "Orbit Max", "3"],
        VOICES[4],
        (
            "I'm off to Peru for 3 days and I'm on Orbit Max. If I use my phone there like "
            "normal, what will it come to altogether?"
        ),
    ),
)

CHECKER_SYSTEM = """\
You check whether a customer's message asks the same thing as a plain question.

You are given the message and five numbered plain questions. Exactly one of them may \
ask for what the message asks for. Answer with its number. Answer 0 if none of them \
does, or if the message asks for something more, less or different, or the opposite \
way round, or is too vague to tell which one it means.
"""


def request_json(rows: Iterable[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def stable(*parts: Any) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


class Catalogue:
    """The names in the facts, and the plain form of every question that can be asked."""

    def __init__(self, facts_dir: Path) -> None:
        bank = Bank(load_all(facts_dir))
        self.names = {f"{kind}.{entity.id}": entity.name for _, kind, entity in bank.site.entities}
        # Names that are only ever a product: several words, or a word with a digit.
        self.products = sorted(
            name
            for ref, name in self.names.items()
            if name == small(name)
            and not ref.startswith(("coverage-area.", "policy.", "procedure."))
            and (" " in name or any(c.isdigit() for c in name))
        )
        self.plain: dict[str, Question] = {}
        for question in bank.answerable() + bank.to_decline():
            self.plain.setdefault(question.key, question)

    def slots(self, row: dict) -> list[str]:
        """What a rewording has to keep: the names and numbers the original states."""
        plain = row["plain"]
        found = [
            name
            for name in (self.names.get(ref, "") for ref in row["entities"])
            # A product or a place, which keeps its capitals inside a sentence. The name
            # of a policy or a procedure is a description, and may be put another way.
            if name and name == small(name) and name in plain
        ]
        # A question to decline because it names something the company does not sell or
        # serve has no entity: the name is in its key, and it is what makes the question
        # one to decline, so a rewording has to keep it.
        if row["type"] == "unknown_product":
            unknown = row["key"].partition(":")[2]
            if unknown and unknown in plain:
                found.append(unknown)
        for need in row["needs"]:
            item = need.get("item")
            if isinstance(item, str) and item.lower() in plain.lower() and item not in found:
                found.append(item)
        # A name inside a longer kept name is covered by it, and so are its digits.
        found = [n for n in found if not any(n != m and n.lower() in m.lower() for m in found)]
        rest = plain.lower()
        for name in found:
            rest = rest.replace(name.lower(), " ")
        return found + sorted(set(re.findall(r"\d+(?:\.\d+)?", rest)))

    def intruders(self, text: str, row: dict) -> list[str]:
        """Names and marks in a rewording that the original gives it no reason to have."""
        plain, found = row["plain"].lower(), []
        found += [mark for mark in "[{}" if mark in text or (mark == "[" and "]" in text)]
        for name in (*EXAMPLE_NAMES, *self.products):
            if name.lower() not in plain and re.search(
                rf"\b{re.escape(name)}\b", text, re.IGNORECASE
            ):
                found.append(name)
        return found

    def near_misses(self, row: dict, count: int = OPTIONS - 1) -> list[str]:
        """Plain questions closest to this one that ask for something else."""
        truth = self.plain.get(row["key"])
        kind = family(truth) if truth else row["type"]
        refs = set(row["entities"])
        ranked = []
        for key, other in self.plain.items():
            if key == row["key"] or other.text == row["plain"]:
                continue
            shared = len(refs & set(other.entities))
            same = family(other) == kind
            if shared or same:
                # The same products asked about differently come first, then other
                # products asked about the same way. The hash only breaks ties.
                ranked.append((-(2 * shared + same), stable(row["id"], key), other.text))
        ranked.sort()
        turned = opposite(row["plain"])
        texts: list[str] = [turned] if turned and turned != row["plain"] else []
        for _, _, text in ranked:
            if text not in texts:
                texts.append(text)
            if len(texts) == count:
                break
        return texts


def opposite(plain: str) -> str | None:
    """The question turned round, when it has a word with an opposite."""
    for pair in OPPOSITES:
        for word, other in (pair, pair[::-1]):
            turned, count = re.subn(rf"\b{word}\b", other, plain, count=1)
            if count:
                return turned
    return None


def normal(text: str) -> str:
    """Lower case, with `20 GB` and `20GB` written the same way."""
    return re.sub(r"(\d)\s+(gb|mb|g)\b", r"\1\2", text.lower())


def has_slot(text: str, slot: str) -> bool:
    lowered = normal(text)
    words = set(re.findall(r"[a-z0-9.]+", lowered))
    if re.fullmatch(r"\d+(?:\.\d+)?", slot):
        spelled = NUMBER_WORDS[int(slot)] if slot.isdigit() and int(slot) < 21 else None
        return slot in re.findall(r"\d+(?:\.\d+)?", lowered) or spelled in words
    wanted = normal(slot)
    if wanted in lowered or any(
        re.search(rf"\b{re.escape(short)}\b", lowered) for short in SHORT_FORMS.get(wanted, ())
    ):
        return True
    # The words of the name in another order: "20GB Data Boost" for "Data Boost 20 GB".
    return set(re.findall(r"[a-z0-9.]+", wanted)) <= words


def missing_slots(text: str, slots: list[str]) -> list[str]:
    return [slot for slot in slots if not has_slot(text, slot)]


def writer_messages(plain: str, slots: list[str], voice: str) -> list[dict[str, str]]:
    def brief(plain: str, slots: list[str], voice: str) -> str:
        kept = "; ".join(slots) if slots else "(nothing)"
        return f"Wants to know: {plain}\nKeep exactly: {kept}\nCustomer: {voice}"

    messages = [{"role": "system", "content": WRITER_SYSTEM}]
    for example_plain, example_slots, example_voice, message in EXAMPLES:
        messages.append(
            {"role": "user", "content": brief(example_plain, example_slots, example_voice)}
        )
        messages.append({"role": "assistant", "content": json.dumps({"message": message})})
    messages.append({"role": "user", "content": brief(plain, slots, voice)})
    return messages


def prompt_hash() -> str:
    text = json.dumps([WRITER_SYSTEM, EXAMPLES, VOICES, TEMPERATURE], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def reword(client: OllamaClient, catalogue: Catalogue, row: dict) -> dict:
    """One rewording, tried again with another seed while it loses a name or a number."""
    slots = catalogue.slots(row)
    voice = VOICES[stable(row["id"], "voice") % len(VOICES)]
    schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }
    text, missing, seconds = "", slots, 0.0
    added: list[str] = []
    for attempt in range(1, ATTEMPTS + 1):
        result = client.chat(
            writer_messages(row["plain"], slots, voice),
            max_tokens=120,
            response_schema=schema,
            seed=stable(row["id"], attempt) % 2**31,
        )
        seconds += result.total_s
        try:
            text = " ".join(str(json.loads(result.content)["message"]).split())
        except json.JSONDecodeError, KeyError, TypeError:
            text = ""
        missing = missing_slots(text, slots) if text else slots
        added = catalogue.intruders(text, row)
        if text and not missing and not added:
            break
    return {
        "id": row["id"],
        "key": row["key"],
        "type": row["type"],
        "split": row["split"],
        "plain": row["plain"],
        "voice": voice,
        "slots": slots,
        "text": text,
        "missing_slots": missing,
        "added": added,
        "attempts": attempt,
        "seconds": round(seconds, 2),
    }


def options_for(catalogue: Catalogue, row: dict) -> tuple[list[str], int]:
    """The five plain questions in a fixed shuffled order, and the position of the original."""
    options = [row["plain"], *catalogue.near_misses(row)]
    random.Random(stable(row["id"], "options")).shuffle(options)
    return options, options.index(row["plain"]) + 1


def pick(client: OllamaClient, message: str, options: list[str]) -> int:
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "integer", "enum": list(range(len(options) + 1))}},
        "required": ["choice"],
    }
    numbered = "\n".join(f"{i}. {option}" for i, option in enumerate(options, 1))
    result = client.chat(
        [
            {"role": "system", "content": CHECKER_SYSTEM},
            {"role": "user", "content": f"Message: {message}\n\nPlain questions:\n{numbered}"},
        ],
        max_tokens=CHECKER_REPLY_TOKENS,
        response_schema=schema,
    )
    try:
        return int(json.loads(result.content)["choice"])
    except json.JSONDecodeError, KeyError, TypeError, ValueError:
        return -1


def sample(rows: list[dict], total: int, seed: int) -> list[dict]:
    """A pilot sample: a fixed number of each type, split 70 to 30 as the full set is."""
    rng = random.Random(seed)
    scale = total / sum(PILOT_MIX.values())
    chosen: list[dict] = []
    for kind, wanted in PILOT_MIX.items():
        for split, share in (("development", 0.7), ("held_out", 0.3)):
            pool = [r for r in rows if r["type"] == kind and r["split"] == split]
            chosen += rng.sample(pool, min(len(pool), round(wanted * scale * share)))
    return chosen


def digest_of(model: str, base_url: str) -> str:
    tags = httpx.get(f"{base_url}/api/tags", timeout=30).json()["models"]
    return next(m["digest"] for m in tags if m["name"] == model)


def to_reword(args: argparse.Namespace) -> list[dict]:
    """The questions the write step is asked for. Requests for a person stay as written."""
    rows = [r for r in read_rows(args.questions / args.set) if r["type"] not in LEFT_AS_WRITTEN]
    if args.subset:
        rows = [r for r in rows if args.subset in r.get("subsets", [])]
    if args.expected:
        rows = [r for r in rows if r["expected"] == args.expected]
    if args.sample:
        rows = sample(rows, args.sample, args.seed)
    if not rows:
        raise SystemExit(
            f"No question in {args.set} is left to reword with these options. The questions "
            "to decline are in generation.jsonl only, and a pilot sample holds none of them."
        )
    return rows


def questions_of(args: argparse.Namespace, rewordings: list[dict]) -> dict[str, dict]:
    """The questions the rewordings were made from, by id.

    The check and apply steps read the question set again. Given another set than the
    write step was, they would find none of the questions and write nothing, so that stops.
    """
    by_id = {r["id"]: r for r in read_rows(args.questions / args.set)}
    missing = sum(1 for r in rewordings if r["id"] not in by_id)
    if missing:
        raise SystemExit(
            f"{missing} of the {len(rewordings)} rewordings in {args.out} are of questions "
            f"that are not in {args.set}. Give --set the file the write step was given."
        )
    return by_id


def write(args: argparse.Namespace) -> None:
    catalogue = Catalogue(args.facts)
    rows = to_reword(args)
    out = args.out / "rewordings.jsonl"
    done = {r["id"] for r in read_rows(out)}
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = {
        "writer": args.writer,
        "writer_digest": digest_of(args.writer, args.base_url),
        "prompt": prompt_hash(),
    }
    provenance.record(
        args.out,
        models={args.writer: stamp["writer_digest"]},
        # The names and numbers a rewording must keep are read from the facts.
        inputs={"questions": args.questions / args.set, "facts": args.facts},
        settings={
            "subset": args.subset,
            "sample": args.sample,
            # The seed the pilot sample is drawn with. Each request's own seed comes
            # from the question's id and the attempt, so it needs no record.
            "seed": args.seed,
            "prompt": stamp["prompt"],
            "num_ctx": NUM_CTX,
            "temperature": TEMPERATURE,
        }
        # Recorded only when asked for, so a record made before the option still matches.
        | ({"expected": args.expected} if args.expected else {}),
        rows_already=len(done),
        name="write.json",
        base_url=args.base_url,
    )
    client = OllamaClient(
        args.writer, num_ctx=NUM_CTX, temperature=TEMPERATURE, base_url=args.base_url
    )
    with out.open("a", encoding="utf-8") as handle:
        for position, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            record = reword(client, catalogue, row) | stamp
            handle.write(request_json([record]))
            handle.flush()
            print(f"{position}/{len(rows)} [{record['type']}] {record['text']}", flush=True)
    client.close()


def check(args: argparse.Namespace) -> None:
    rewordings = read_rows(args.out / "rewordings.jsonl")
    by_id = questions_of(args, rewordings)
    catalogue = Catalogue(args.facts)
    out = args.out / "checks.jsonl"
    done = {r["id"] for r in read_rows(out)}
    stamp = {"checker": args.checker, "checker_digest": digest_of(args.checker, args.base_url)}
    client = OllamaClient(args.checker, num_ctx=NUM_CTX, base_url=args.base_url)
    provenance.record(
        args.out,
        models={args.checker: stamp["checker_digest"]},
        # The near misses a rewording is told apart from are built from the facts.
        inputs={"questions": args.questions / args.set, "facts": args.facts},
        settings={
            "num_ctx": NUM_CTX,
            "temperature": client.temperature,
            "seed": client.seed,
            "max_reply_tokens": CHECKER_REPLY_TOKENS,
            "system_prompt_sha256": hashlib.sha256(CHECKER_SYSTEM.encode()).hexdigest(),
        },
        rows_already=len(done),
        name="check.json",
        base_url=args.base_url,
    )
    with out.open("a", encoding="utf-8") as handle:
        for record in rewordings:
            if record["id"] in done or not record["text"]:
                continue
            if record["missing_slots"] or record["added"]:
                continue
            options, truth = options_for(catalogue, by_id[record["id"]])
            result = {
                "id": record["id"],
                "options": options,
                "original": truth,
                "picked": pick(client, record["text"], options),
                # The same test on the unchanged original: the checker's own error.
                "picked_for_original": pick(client, record["plain"], options),
            } | stamp
            handle.write(request_json([result]))
            handle.flush()
            print(f"{result['picked'] == truth!s:5} {record['text']}", flush=True)
    client.close()


def summary(rewordings: list[dict], checks: list[dict]) -> dict:
    checked = {c["id"]: c for c in checks}

    def rate(count: int, of: int) -> float | None:
        return round(count / of, 4) if of else None

    def one(group: list[dict]) -> dict:
        kept_slots = [r for r in group if r["text"] and not r["missing_slots"] and not r["added"]]
        seen = [r for r in group if r["id"] in checked]
        same = [r for r in seen if checked[r["id"]]["picked"] == checked[r["id"]]["original"]]
        control = [
            r
            for r in seen
            if checked[r["id"]]["picked_for_original"] == checked[r["id"]]["original"]
        ]
        accepted = [r for r in same if not r["missing_slots"] and not r["added"]]
        return {
            "questions": len(group),
            "kept_every_slot": rate(len(kept_slots), len(group)),
            "first_attempt": rate(sum(1 for r in group if r["attempts"] == 1), len(group)),
            "round_trip_picked_the_original": rate(len(same), len(seen)),
            "round_trip_on_the_unchanged_original": rate(len(control), len(seen)),
            "accepted": rate(len(accepted), len(group)),
            "seconds_per_question": rate(round(sum(r["seconds"] for r in group)), len(group)),
        }

    groups: dict[str, list[dict]] = {"all": rewordings}
    for record in rewordings:
        groups.setdefault(record["split"], []).append(record)
        groups.setdefault(record["type"], []).append(record)
    return {name: one(group) for name, group in groups.items()}


def apply(args: argparse.Namespace) -> None:
    """Write the reworded questions that passed both checks, and the same ones as they were."""
    rewordings = read_rows(args.out / "rewordings.jsonl")
    checks = read_rows(args.out / "checks.jsonl")
    passed = {c["id"] for c in checks if c["picked"] == c["original"]}
    accepted = {
        r["id"]: r
        for r in rewordings
        if not r["missing_slots"] and not r["added"] and r["id"] in passed
    }
    rows = [r for r in questions_of(args, rewordings).values() if r["id"] in accepted]
    reworded = [
        r | {"text": accepted[r["id"]]["text"], "style": accepted[r["id"]]["voice"]} for r in rows
    ]
    # Applying again after the questions are rebuilt is expected (the answer keys ride
    # on the question rows), so the record is of the last time, not checked against an
    # earlier one. It is taken away first: if writing fails part way, no record is left
    # beside output it does not describe.
    (args.out / "apply.json").unlink(missing_ok=True)
    (args.out / "reworded.jsonl").write_text(request_json(reworded), encoding="utf-8")
    (args.out / "as-templates.jsonl").write_text(
        request_json(r | {"text": r["plain"], "style": "plain"} for r in rows), encoding="utf-8"
    )
    result = summary(rewordings, checks)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    provenance.record(
        args.out,
        models={},
        inputs={
            "questions": args.questions / args.set,
            "rewordings": args.out / "rewordings.jsonl",
            "checks": args.out / "checks.jsonl",
        },
        settings={"accepted": len(reworded)},
        name="apply.json",
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("step", choices=("write", "check", "apply"))
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--questions", type=data_path, default="data/questions")
    parser.add_argument("--set", default="retrieval.jsonl")
    parser.add_argument("--out", type=data_path, default="data/rewording")
    parser.add_argument("--sample", type=int, default=0, help="reword only a pilot sample")
    parser.add_argument("--subset", help="reword only this subset of the generation set")
    parser.add_argument(
        "--expected",
        choices=("answer", "decline"),
        help="reword only the questions of the generation set with this expected action",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--writer", default=WRITER)
    parser.add_argument("--checker", default=CHECKER)
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args()
    {"write": write, "check": check, "apply": apply}[args.step](args)


if __name__ == "__main__":
    main()
