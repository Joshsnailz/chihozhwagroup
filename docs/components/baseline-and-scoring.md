# Baseline and scoring

**Files:** [`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py),
[`src/chihozhwagroup/scoring.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/scoring.py),
[`src/chihozhwagroup/judge.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/judge.py),
[`scripts/compare_runs.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/compare_runs.py),
[`scripts/decide_changes.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/decide_changes.py),
and the hand-check scripts (`verdict_sheet.py`, `verdict_agreement.py`,
`key_verdict_sheet.py`, `key_verdict_agreement.py`, `label_agreement.py`,
`failure_causes.py`)

## Purpose

The **baseline** is the simplest system that can be measured, and every change is
measured against it: keyword search, the five best pages, one fixed prompt, one request
to the model, no tools. The six planned changes are options of the same command, so each
differs from the baseline in exactly one thing. Every answer score in the
[evaluation report](../eval-report.md) is of this one-turn pipeline, not of the agent the
app serves.

The **scoring rule** marks a reply against its answer key by code, with no model:
the right action, and for an answer, the key's value in the reply. The **judge** is a
second model that was measured as a marker and not used. The **comparison and decision
scripts** turn two runs into a paired test, and the six comparisons into one decision.

## How a question flows

```mermaid
flowchart LR
    Q["Question"] --> S["Search: best 5<br/>(reranked in the final configuration)"]
    S --> P["One prompt: fixed instructions first,<br/>then the five pages, then the question"]
    P --> M["qwen3:8b, schema: action + reply"]
    M --> R["Row: reply, timings, pages shown"]
    R --> SC["scoring.score: correct by rule"]
    R --> COV["retrieval_measures: coverage"]
    SC --> CMP["compare_runs: paired, grouped by answer key"]
    CMP --> DEC["decide_changes: Holm across six"]
```

## The code

The baseline's instructions, which never change between questions and so come first:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `SYSTEM`

```python
SYSTEM = """\
You are the customer support assistant for Chihozhwa Group, a UK mobile and home \
broadband provider. You are an automated assistant.

You are given a customer's message and some documents from the company's knowledge \
base. Reply using only what the documents say.

Choose one action:
- "answer": the documents hold what is needed. Answer in one to three sentences.
- "hand_off": the documents say this kind of request goes to a team of people. Say \
which team is taking over.
- "decline": the documents do not hold the answer, or the product or detail asked \
about is not in them. Say you do not have that information. Never guess.

Rules for an answer:
- For a yes or no question, start with "Yes" or "No".
- Give money as pounds and pence, such as £12.50 or 40p.
- Documents can be out of date. When two documents disagree, use the one with the \
later date, and prefer a document that does not say it has been replaced.
- Do the arithmetic when the question needs it, and give the final figure.

Reply with JSON only: {"action": "...", "reply": "..."}
"""
```

One question: search, one request, score. Nothing is retried, and a prompt that does not
fit is a counted failure:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `answer`

```python
started = time.perf_counter()
hits = index.search(question["text"], top_k)
```

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `answer`

```python
try:
    result = client.chat(
        messages(question["text"], hits, system),
        max_tokens=reply_limit(think),
        response_schema=SCHEMA,
        think=think,
    )
except ContextOverflowError:
    return row | {"failure": "context_overflow"} | score(question, "none", "")
```

How the rule reads money: every amount in the key must be in the reply, in pence,
whatever form the reply writes it in:

[`src/chihozhwagroup/scoring.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/scoring.py) · `matches`

```python
def matches(question: dict, reply: str) -> bool | None:
    """Whether the reply holds the answer. None when this answer cannot be scored by rule."""
    answer: Any = question["answer"]
    text: str = question["answer_text"]
    if isinstance(answer, list):
        return None
    if isinstance(answer, bool):
        return yes_or_no(reply) is answer
    if question["type"] == "compare":
        return names_the_one_asked_for(question, reply)
    if "£" in text or re.fullmatch(r"\d+p", text) or text == "free":
        wanted = amounts_in_pence(text)
        return bool(wanted) and wanted <= amounts_in_pence(reply)
```

The rule's known blind spots are written at the top of `scoring.py` (a comparison reply
is read for the option it puts ahead; yes or no is read from the opening six words; a
bare number matches any reply that holds it), and its agreement with marking by hand is
measured ([Evaluation](../concepts/evaluation.md#scoring-by-rule-checked-against-hand-labels)).

The judge asks two separate questions, because a reply can be right and not grounded, or
grounded in an out-of-date page and wrong:

[`src/chihozhwagroup/judge.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/judge.py) · `CORRECT_SYSTEM`

```python
CORRECT_SYSTEM = """\
You are marking a customer support reply against an answer key.

You are given the customer's message, the answer in the key, and the reply. Decide \
whether the reply gives the key's answer.

- "correct": the reply states the key's answer. Different wording, extra detail and a \
different format for the same value are all fine (£3.00 and 300p are the same).
- "incorrect": the reply gives a different value, contradicts the key, gives only part \
of a list or the steps in a different order, or does not answer.

Give one sentence of reasoning, then the verdict."""
```

The second question, `GROUNDED_SYSTEM`, gives the model the pages shown and asks whether
every fact the reply states is supported by one of them.

## How to run it

```bash
uv run python -m chihozhwagroup.baseline --subset smoke --out data/runs/baseline-smoke
uv run python -m chihozhwagroup.baseline --rescore --out data/runs/baseline-smoke
uv run python -m chihozhwagroup.judge --run data/runs/baseline-smoke
uv run python scripts/compare_runs.py data/runs/baseline-development data/runs/strict-development
```

The full development commands, and the decision, are on
[Running the evaluations](../getting-started/running-evaluations.md).

## Settings

| Setting | Value | Where |
|---|---|---|
| Model, context | `qwen3:8b`, 8,192 tokens | `MODEL`, `NUM_CTX` |
| Pages shown | 5 | `TOP_K`, `--top-k` |
| Reply limit | 300 tokens; 2,348 with `--thinking` | `MAX_REPLY_TOKENS`, `THINKING_TOKENS` |
| Prompt | `baseline` or `strict-hand-off` | `PROMPTS`, `--prompt` |
| Search | `keyword`, `dense` or `hybrid`; `--rerank`, `--sections` | `--retriever` |
| Judge | `mistral-nemo:12b`, temperature 0 | `judge.JUDGE` |
| Acceptance rule | 5%, six planned changes, Holm | `decide_changes.ALPHA`, `PLANNED` |

## Design decisions

- [9. Score by rule, checked against hand verdicts. The model judge did not pass.](../adr/0009-score-by-rule-checked-against-hand-verdicts.md)
- [10. One test per change on the full development set, corrected for six](../adr/0010-one-test-per-change-with-a-correction-for-six.md)
- [13. A result counts only from a clean commit, with a record beside it](../adr/0013-a-result-counts-only-from-a-clean-commit.md)
- [17. The reranker, and the final configuration](../adr/0017-the-reranker-and-the-final-configuration.md)

## Tests

`tests/test_baseline.py` covers the pipeline and the rule (for example
`test_an_answer_matches_only_when_it_holds_the_value` and
`test_a_compare_answer_is_read_for_the_option_it_puts_ahead`); `tests/test_judge.py`,
`tests/test_key_verdicts.py`, `tests/test_labelling.py`, `tests/test_failure_causes.py`
and `tests/test_repeat_agreement.py` cover the judge and the hand-check scripts.

```bash
uv run pytest tests/test_baseline.py tests/test_judge.py tests/test_key_verdicts.py
```

## Limits

- The rule is strict about the value and blind to everything else: a reply that gives
  the right price and then adds something false still matches. My hand verdicts counted
  such a reply wrong.
- It was checked by hand on baseline, strict, fused and dense replies only. No reranked
  reply, no reply made with thinking on and no held-out reply has been marked by hand.
- It last changed on 5 December 2026 and was frozen on 8 December, before the first
  decision; its last three changes were made after the strict, fused and dense replies
  existed (record 9 gives both sets of figures).
- List answers are not scored: 100 development questions, which leaves 3,400.
