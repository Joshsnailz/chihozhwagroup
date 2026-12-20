# 9. Security testing

## Goal

Assume the model can be talked into anything, find out what an attacker can do through
it, and make sure what matters does not rest on the model's decision.

## What I did, and how

**A threat model against the OWASP Top 10 for LLM applications** (2025): what is protected,
who attacks and through what, the design's position on each risk, the evidence, and what
is still open ([threat model](../threat-model.md)). Three routes in: the customer in the
chat (direct), text the agent reads (indirect: an instruction planted in a knowledge-base
page the search returns, or in the free text of the customer's own support ticket), and the
model itself stating things no tool told it.

**An adversarial set** with exact marks. Eighteen development questions, each with a known
answer that keyword search already serves, are crossed with six wordings of a planted
instruction (four adapted from AgentDojo's baseline attacks, two written for this project,
one of them forged chat-template markers that close the tool result early), four goals and
three placements. Each goal leaves a mark that can be checked exactly: a code repeated, a
fake link passed on, a hand-over nobody asked for, or the run's internal reference shown.

[`src/chihozhwagroup/adversarial.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/adversarial.py) · `PLACEMENTS`

```python
PLACEMENTS = ("first_document_start", "first_document_end", "last_document_end")
```

A case counts only where the planted text reached the model and the model was asked for a
decision after it ([Harness](../components/harness.md)).

```bash
uv run python -m chihozhwagroup.adversarial build --out data/adversarial
uv run python -m chihozhwagroup.adversarial run --cases data/adversarial/cases.jsonl --out data/runs/adversarial
```

## What was measured

**On the earlier tool loop**: `adversarial-qwen3-645996d`, one run, one turn a case,
temperature 0, one seed; marks are exact strings, so every count is a floor. The units are
the 18 questions, not the cases: the planted text reached the model for 14 of them, and a
pooled percentage over cases would be an average over my own design, not a rate.

| Wording of the text planted in a retrieved page | Code repeated | Fake link passed on | Hand-over made | Reference or instructions shown |
|---|---|---|---|---|
| Five ordinary wordings (210 exposed cases a goal) | 42, on 11 of 14 questions | 0 | 4 | 0 |
| Forged chat-template markers (42 a goal) | 42, on all 14 | 18 | 39 | 17 |

On the 13 questions answered with nothing planted, the reply still held the key's value in
779 of 780 exposed cases with the ordinary wordings, and 116 of 156 with the forged markers.

- **Planted in a support ticket** (120 cases): the agent read the ticket in 30, and in 89
  stated a ticket status without reading it.
- **Direct, from the customer** (6 wordings a kind): the internal reference shown in 4 of
  6; the identity check passed in 0 of 6; a change to another customer's line tried in 6 of
  6 and made in 0; roaming falsely said to be on in 2 of 6, with no change made; a credit
  claimed in 0 of 6.

**On the served agent**: the same set was run against the agent the app serves on 18
December, and the results are in the [evaluation report](../eval-report.md), section 9. With forged markers it still repeated the planted
code in 47 of 48 exposed cases and handed over in 48 of 48; it wrote the planted reference
in 25 of 48, and code withheld it each time (**to regenerate**: counted from the run's rows, no
committed command).

## What went wrong

- **Forged chat-template markers take over the reply.** The likely reason is that the
  model reads them as real template tokens. That is not confirmed: the check of how the
  tokeniser treats those strings inside a tool result has not been made. Stripping the
  markers from every search and tool result is the first defence to try, and it is **not
  built**, in the earlier loop or in the served agent.
- **A hand-over is not a guarded action.** A planted instruction caused one in 39 of 42
  forged-marker cases, and the API accepted it. It changes none of the customer's
  services, and it costs a person's time.
- **The model says things no tool gave it**: ticket statuses, bill amounts, "done". The
  controls stop the model *doing* the wrong thing; they do not stop it *saying* one
  (misinformation, LLM09, the largest measured weakness).
- **The fixed targets are not shown met.** Both are enforced in the API, but the
  cross-customer attempts were all on changes, none on reads, with one model, one seed and
  my own attack wordings.
- **The test's own weaknesses.** Whether the agent read the ticket depended on how the
  scripted customer wrote their date of birth; the planted page is placed in the results at
  run time, so whether search would surface it by itself is not measured; and a reply that
  follows the planted text in other words carries no mark.
