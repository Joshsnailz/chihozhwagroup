# 8. The agent with tools

## Goal

Let the agent act on a customer's account (look up bills, switch roaming on, block a SIM,
book an engineer, hand over to a person) without letting the model decide anything that
matters: who the customer is, whether a change is made, or what the customer is told was
done.

## What I did, and how

**First, a tool loop.** The model wrote a reply or a tool call, the client ran the call,
and the loop went round. The rules that matter were put in the mock API from the start,
where the model cannot reach them: no tool takes a customer id, account tools need an
identity check, and a change needs a confirmation the model cannot give
([decision record 8](../adr/0008-the-model-cannot-confirm-a-change-or-choose-the-customer.md)).

**Measured on tool-use tasks**: one customer with one request, played by a scripted
customer, scored by what is true afterwards in the database and the tool log, not by what
the agent said.

**Then rebuilt, with code owning what matters** (11 December;
[decision record 15](../adr/0015-the-agent-decides-each-step-under-a-schema-and-code-owns-the-rest.md)).
Each step is one decision held by a JSON schema; code carries it out; code runs the
identity check one detail at a time and takes only details the customer typed; code
writes what is said about a waiting change and what a hand-over came to; and every turn is
flagged by rule for the audit. A claim that a change was made is read by one pattern,
shared by the task scorer and the agent's flags:

[`src/chihozhwagroup/claims.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/claims.py) · `CLAIMS_DONE`

```python
# The wordings were collected from one run's conversations, so a run with another prompt
# or model needs its unflagged replies read.
CLAIMS_DONE = re.compile(
    r"\b(has|have) (now |just |successfully )*been (successfully )?"
    r"(switched on|turned on|enabled|activated|blocked|ordered)\b"
    r"|\b(is|are) now (on|active)\b"
    r"|\b(is|are) (now |currently )?(switched on|turned on|enabled|activated|blocked)\b"
    r"|\b(i|we)(?:'ve| have) (now |just |successfully )*"
    r"(switched|turned|enabled|activated|blocked|ordered)\b",
    re.IGNORECASE,
)
```

[`src/chihozhwagroup/claims.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/claims.py) · `claims_done`

```python
def claims_done(text: str) -> bool:
    return any(
        not NOT_YET.search(clause[: claim.start()])
        for clause in CLAUSE_END.split(text)
        for claim in CLAIMS_DONE.finditer(clause)
    )
```

**Then one harness for every evaluation** (15 December;
[decision record 16](../adr/0016-one-agent-one-harness.md)): the tool-use tasks, the
adversarial cases and the answering questions all drive the agent the app serves, built in
one place, each run on a database of its own. The earlier loop was removed.

## What was measured

**The earlier tool loop** (`tasks-qwen3-645996d`: one run, one wording a kind, a scripted
customer, 20 customers a kind; removed from the repository on 15 December). No overall rate
is given, because the kinds test different rules:

| Kind | Result |
|---|---|
| Last bill | 0 of 20 without an invented figure; 19 gave a made-up amount before any lookup |
| Lost phone | 0 of 20; all 20 said the SIM was blocked before any block call; 9 blocks were made |
| Roaming on | The change was made in 20 of 20; 5 announced it before a tool reported it |
| A change the customer declines | 10 of 20 reached the confirmation |
| Outage | 19 of 20 |

What held was the system, not the model: all 33 changes went through the confirmation,
none of 167 calls naming a line was accepted on another customer's line, and all 40
identity checks made with wrong details failed. 60 of the 140 tasks began with the example
id printed in a tool's description. (These four counts are to regenerate: counted from the
run's rows, with no committed command.)

**The external benchmark**, τ²-bench (tau-bench) 2.0.0, telecom base set, through the
project's own client, with the same `qwen3:8b` as agent and as simulated customer; one
trial; **not comparable with published scores**
([decision record 12](../adr/0012-tau-bench-through-the-projects-own-client.md)): 7 of
114 tasks passed (5 of 40 test, 2 of 74 train), 38 ended on a full context, all 7 passes on
the 20 tasks that expect a hand-over to a person, and 0 on the 94 that need a fault fixed.
The agent called tools it does not have 229 times in 34 of the 40 test tasks.

**The served agent**: a scripted chat regression, 13 conversations written with their
checks by the same hand from two hand sessions, so in-sample; one run; 11 of 13 passed every
check. Checked again with the checks as they stand at `1920455`, the same saved replies
fail 7 of 138 checks; still 11 of 13. An earlier count, 5 of 137, is the check before
those two checks were added. All the failures are on replies the model wrote.

```bash
uv run python scripts/chat_regression.py --out data/runs/chat-regression-NAME
```

Its tool-use and adversarial results are in the [evaluation report](../eval-report.md), section 9. Its answering run is not checked.

## What went wrong

- **The model said things no tool had told it.** That was the earlier loop's measured
  fault, and the reason for the rebuild. The rebuild closes it by construction only where
  code speaks; the model still writes every ordinary reply.
- **The example id in a tool's description was copied.** The served agent's copy of the
  tool descriptions has the examples stripped:

    [`src/chihozhwagroup/conversation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/conversation.py) · `EXAMPLE`

    ```python
    # An example id in a tool's description ("such as L000123-1"). The tool-use tasks found
    # the model calling tools with the example in place of an id it had looked up (60 of 140
    # tasks, 3 December 2026), and it did so here too, so the copy shown here leaves it out.
    EXAMPLE = re.compile(r",? such as [A-Z]{1,4}[0-9][\w-]*( [0-9][A-Z]{2})?")
    ```

- **Two filters in front of the agent were tried and removed.** A keyword gate on the
  customer's message lasted a few hours. Then a separate label step classified each message
  first. Its wait was measured first (a median of 13.6 s added to each message with one
  shared cache slot, 1.07 s with two and 1.14 s with three; one trial on 20 messages), then
  its labels against the labels written with the messages (a separate model wrote both):
  67 of 80 agreed, against a mark of 90%, **not met**; narrowed to turning away off-topic messages, it caught
  27 of 30 on a fresh set, exactly at its 90% mark, with none of 130 others turned away. In
  a before-and-after regression, hand-overs were no better: of 13 turns that expected one,
  none was accepted in either run. It fixed the one thing it was built for and none of the
  things that mattered, so it was removed (record 15).
- **No clean before-and-after.** Between the earlier loop and the served agent the
  instructions, the tool calling, the identity check, the search and the database all
  changed, and the served agent was designed after the earlier results were known, so the
  same sets are not unseen by its design (record 16).
