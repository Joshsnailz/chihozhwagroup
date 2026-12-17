# Question sets

**Files:** [`src/chihozhwagroup/questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/questions.py),
[`src/chihozhwagroup/policy_questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/policy_questions.py),
[`src/chihozhwagroup/rewording.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/rewording.py),
and the labelling scripts in [`scripts/`](https://github.com/Joshsnailz/chihozhwagroup/tree/develop/scripts)

## Purpose

The questions every result is measured on, each with an answer key code can check. Every
question is written from the facts and carries its answer (as a value and as text), its
*needs* (the facts, with their values, an answer has to rest on), its *traps* (earlier
values that out-of-date pages still state), and what is expected: an answer, a hand-off
to a named team, or a decline because the facts do not hold the answer.

Two sets are written: a retrieval set of 10,000 questions the facts can answer (7,000
development, 3,000 held-out), and an answering set of 5,000 (3,500 and 1,500) that adds
questions to decline. Within them, nested subsets: a smoke set of 300 for catching
breakage, a nightly set of 1,400 that decides nothing, and 1,000 gold questions, 200 of
them labelled blind by hand.

## How they are made

```mermaid
flowchart TD
    F["facts/"] --> B["questions.Bank: question templates<br/>per kind (lookup, eligibility,<br/>compare, compute, procedure, history,<br/>hand-off) and questions to decline"]
    B --> SPLIT{"split_of: does it touch a<br/>held-out product or policy?"}
    SPLIT -->|yes| HO["held_out"]
    SPLIT -->|no| DEV["development"]
    HO --> R["rewording: a second model family<br/>writes each in a customer's voice"]
    DEV --> R
    R --> C1["Check 1, code: names and numbers kept"]
    C1 --> C2["Check 2, a third model: picks the<br/>original out of five near misses"]
    C2 --> OUT["reworded.jsonl: kept rewordings"]
```

## The code

The sizes were fixed by the power calculation before any run, and a test checks them:

[`src/chihozhwagroup/questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/questions.py) · `SIZES`

```python
HELD_OUT_PERCENT = 30
SIZES = {
    "retrieval": {"development": 7000, "held_out": 3000},
    "generation": {"development": 3500, "held_out": 1500},
}
DECLINE_SHARE = 0.08
SMOKE, NIGHTLY = 300, 1400
GOLD = {"development": 700, "held_out": 300}
BLIND = {"development": 140, "held_out": 60}
```

A page is relevant to a question when it states one of the question's needs with that
value. The retrieval answer key is derived from the knowledge base's manifest this way,
never written by hand:

[`src/chihozhwagroup/questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/questions.py) · `DocumentIndex.relevant`

```python
def relevant(self, needs: list[dict]) -> dict[str, set[int]]:
    found: dict[str, set[int]] = {}
    for index, need in enumerate(needs):
        key = (need["atom"], json.dumps(need["value"]))
        for doc_id in self.mentioned.get(key, []):
            found.setdefault(doc_id, set()).add(index)
        if need["announced"]:
            continue
        for doc_id, part in self.stated.get(key, []):
            if part is None or need["item"] in part:
                found.setdefault(doc_id, set()).add(index)
    return found
```

A rewording keeps the original's product names, place names and numbers, or it is
dropped. The first check is code:

[`src/chihozhwagroup/rewording.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/rewording.py) · `has_slot`

```python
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
```

The second is a model from a third family, `mistral-nemo:12b`, asked to pick the original
from five plain questions under a schema that allows only a number:

[`src/chihozhwagroup/rewording.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/rewording.py) · `pick`

```python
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
```

## How to run it

```bash
uv run python -m chihozhwagroup.questions --out data/questions
uv run python scripts/check_question_sets.py
uv run python scripts/known_defect_counts.py
```

The rewording commands are on [Running the evaluations](../getting-started/running-evaluations.md#before-the-first-run-reword-the-questions).
The hand-labelling sheets are written by `scripts/labelling_sheet.py` (blind labels),
`scripts/gold_key_sheet.py` (answer keys checked with the key in view), and read back by
`scripts/label_agreement.py` and `scripts/gold_key_counts.py`. A sheet that exists is
never written over.

## Settings

| Setting | Value | Where |
|---|---|---|
| Seed | 20261201 | `DEFAULT_SEED`, `--seed` |
| Held-out share of products and policies | 30% by a hash of each one's id | `HELD_OUT_PERCENT` |
| Share of questions to decline | 8% | `DECLINE_SHARE` |
| Writer model | `granite3.3:8b` | `rewording.WRITER`, `--writer` |
| Checker model | `mistral-nemo:12b` | `rewording.CHECKER`, `--checker` |

## Design decisions

- [5. One set of facts, templates for documents, a model only for question wording](../adr/0005-one-facts-file-templates-for-documents-a-model-for-wording.md)
- [11. Hold out by product and policy, and log every exception](../adr/0011-hold-out-by-product-and-policy-and-log-every-exception.md)
- [18. Known data defects are kept, counted by rule, and every result is given both ways](../adr/0018-known-data-defects-kept-and-reported-both-ways.md)

## Tests

`tests/test_questions.py` (for example `test_sizes_are_the_ones_the_power_calculation_fixed`
and `test_development_questions_never_touch_a_held_out_product_or_policy`),
`tests/test_rewording.py`, `tests/test_labelling.py`, `tests/test_gold_keys.py` and
`tests/test_known_defects.py`.

```bash
uv run pytest tests/test_questions.py tests/test_rewording.py tests/test_labelling.py tests/test_gold_keys.py tests/test_known_defects.py
```

## Limits

- A few hundred templates behave like far fewer questions than their count suggests, and
  all of the wording is synthetic: there is no cleared source of real customer language.
- The rewording is not clean: 9,209 of 9,902 retrieval rewordings passed both checks, and
  of 136 reworded questions I labelled blind, I marked 13 as asking something other than
  the original (9.6%, 95% interval 5.7 to 15.7). The share for the whole set is not
  measured.
- The split is by product and policy over one shared knowledge base, and 329 of the
  1,500 held-out questions need a fact a development question also needs (counted at the
  time; to regenerate).
- Held-out decline questions say less than the rest: 116 of 120 are a development wording
  with another product name (to regenerate).
