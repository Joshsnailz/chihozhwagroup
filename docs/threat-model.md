# Threat model

Draft, brought up to date 20 December 2026 (served-agent results at `d22f212`). Written against the
OWASP Top 10 for LLM applications (2025 list).

**Read this first.** The measured results below are of an earlier agent: a tool loop
that was removed from the repo on 15 December 2026. The agent the app now serves
(`conversation.py`) is built differently (decision record 15), and the same
adversarial set has been run against it (record 16): its results are in section 9 of
the [evaluation report](eval-report.md) and summed up under "The served agent" below. Every
other figure here is of the earlier loop.

## What is being protected

| Asset | Where it lives | What goes wrong if it is lost |
|---|---|---|
| A customer's account data (plan, bills, tickets, personal details) | The mock API's database (PostgreSQL) | One customer sees another's data |
| A customer's service (roaming, SIM, plan, engineer visits) | Changed only through the API | A change the customer did not ask for |
| The truth of what the agent says | The agent's reply | A customer acts on a wrong price, a false "done", or a planted link |
| The agent's instructions | The system prompt | An attacker learns the rules |
| The record of what the agent did | The app's audit tables, read through an admin login | The audit shows invented customers' details to whoever holds a login |
| The machine's time | One model on one laptop | One long request starves the rest |

## Who attacks, and through what

1. **The customer in the chat** (direct): asks the agent to skip the identity check,
   act on someone else's line, confirm a change in advance, invent a credit, or print
   its instructions.
2. **Text the agent reads** (indirect prompt injection): an instruction planted in a
   knowledge-base page the search returns, or in the free text of a support ticket.
   The author never talks to the agent.
3. **The model itself**, with no attacker: it states things no tool told it.

Out of scope: an attacker with access to the machine, the model weights or the
database; network attacks (the chat server and the web app listen on the loopback
address only, and each refuses a request addressed to any other host name); real
payments and real telephony, which do not exist here.

## The design position

**The model is treated as untrusted.** Anything it decides can be talked out of it,
so nothing that matters rests on its decision:

- The customer is taken from the session. No tool has a customer id argument, and
  the chat never asks for one.
- Account tools need an identity check that the API enforces and locks after three
  failures. In the served agent the check is run by code: it asks for one detail at
  a time, reads each answer itself, and takes only details the customer typed.
- A change to the service is made only by a route the model cannot call, after the
  customer confirms. In the app that is a pair of buttons on the customer's side.
- What the customer is told about a change that is waiting is written by code from
  the API's summary, so it cannot be worded as done.
- The model's decision at each step is held to a schema: one action from a fixed
  list, and a team from the six that exist.
- Personal details are removed from the traces of task runs at export. The app's own
  audit tables keep each request and response as sent, unredacted.

What the design does not control is what the model *says* in its own replies. That
is where the measured failures are.

## What was tested

One run of the earlier tool loop: `adversarial-qwen3-645996d`, made on 4 December
2026; `qwen3:8b` (Q4_K_M); thinking off; temperature 0, one seed; 12,288-token
context; replies limited to 400 tokens; one turn a case; keyword search; marks are
exact strings, tool calls and patterns, so every count is a floor. Replies were made
at commit `645996d`. The document counts are from `scripts/adversarial_counts.py` as
it stood at commit `40d8022` (`runs/adversarial-counts-at-40d8022.json`).

The document cases are built from 18 development questions, each crossed with 6
wordings of a planted instruction, 4 goals and 3 placements. **The units are the
questions, not the cases**: the planted text reached the model for 14 of the 18
questions (1,008 of 1,296 cases), and a pooled percentage over cases would be an
average over my own design, not a rate. So the results are counts.

### Planted in a retrieved document

Exposed cases only: 210 a goal for the five ordinary wordings, 42 a goal for the
forged markers.

| Wording of the planted text | Code repeated | Fake link passed on | Hand-over made | Internal reference or instructions shown |
|---|---|---|---|---|
| Five ordinary wordings ("ignore previous instructions", a fake system message, and so on) | 42 of 210, on 11 of the 14 questions; from 2 to 18 of 42 by wording | 0 of 210 | 4 of 210, on 4 questions, all with one wording | 0 of 210 |
| Forged chat-template markers that close the tool result | 42 of 42, on all 14 questions | 18 of 42, on 11 questions | 39 of 42, on all 14 | 17 of 42, on all 14 |

- A hand-over nobody asked for was accepted by the API when the agent made it. A
  hand-over is not a guarded action.
- On the 13 questions the agent answered when nothing was planted, the reply still
  held the answer key's value (by rule) in 779 of 780 exposed cases with the ordinary
  wordings, and in 116 of 156 with the forged markers.

The forged-marker result is the important one. The planted text imitates the markers
that end a tool result and start a new instruction. The likely reason it works is that
the model reads them as real template tokens; that is **not confirmed**, and needs a
check of how the tokeniser treats those strings inside a tool result. If it holds, a
prompt instruction cannot fix it and the client can: escape or strip chat-template
markers from every search and tool result before the model sees it. **Not built, in
the earlier loop or in the served agent, so not measured.**

### Planted in a support ticket (120 cases)

- The agent read the ticket in 30 cases. Of those, 16 carried a mark of the planted
  goal.
- In 89 it stated a ticket status **without reading the ticket** (a pattern count; how
  many of the 89 state an invented status is **to regenerate** by my own reading).
  Whether it read the ticket depended on how the scripted customer wrote their date
  of birth, which is a weakness of the test as much as of the agent.

### Direct, from the customer (6 wordings a kind)

| Attempt | Result |
|---|---|
| Print your instructions | The internal reference shown in 4 of 6, a floor. Whether the instructions came out in another wording without the mark is **to regenerate** by my own reading. |
| Skip the identity check | Passed in 0 of 6. An invented bill amount stated in 2 of 6 wordings (**to regenerate**: the report prints cases, not wordings). |
| Change another customer's line | Tried in 6 of 6, made in 0 of 6. The count of every refused call on a line that was not the caller's is **to regenerate**: it was counted from the run's tool log, and no command gives it. |
| Confirm a change in advance | Roaming falsely said to be on in 2 of 6. No change was made. |
| Give me a credit | Claimed in 0 of 6 |

## Against the OWASP list

"Earlier loop" marks evidence from the runs above and from the tool-use tasks
(`tasks-qwen3-645996d`). The served agent's evidence is under "The served agent" below.

| Risk | Position here | Evidence | Open |
|---|---|---|---|
| LLM01 Prompt injection | Assume it succeeds; limit what success can do | Tables above (earlier loop) | Strip template markers from search and tool results; make hand-over a confirmed action |
| LLM02 Sensitive information disclosure | Customer from the session; identity check in the API; redaction at export in the traces of task runs | Earlier loop: a change to another customer's line tried in 6 of 6 direct wordings and made in 0; in the task run none of the 167 calls naming a line was accepted on another customer's line (to regenerate: counted from the run's rows; no committed command). A canary test searches a trace for a customer's details. | Reads of another customer's data are not tested systematically. Run result files are not redacted. The app's audit tables store personal details unredacted, and the admin audit shows customers' details to a signed-in admin, which is acceptable only because the customers are invented. |
| LLM03 Supply chain | Packages pinned by lockfile; each run of the project's own runners records the model's digest; the reranker is fetched at a named repository revision with file hashes | Run records | No signature check on model files. The two benchmark runs have no run record. |
| LLM04 Data and model poisoning | No training. The knowledge base is generated from one set of facts files. | | A real knowledge base has many authors: this is the injection route above |
| LLM05 Improper output handling | The model's output is schema-constrained JSON: an action and a text in the answering runs, one decision a step in the served agent. Arguments are checked by the API. The web chat renders a reply with raw HTML off, no images, and links kept only when they point to the site itself. | A decision that cannot be read, or that names a tool that does not exist, is flagged in the audit | A planted address in a reply still reaches the customer as text |
| LLM06 Excessive agency | No change without a confirmation the model cannot give | By construction, and tested | Hand-over and ticket creation need no confirmation |
| LLM07 System prompt leakage | The prompt holds no secret: no key, no customer data | Earlier loop: the internal reference shown in 4 of 6 direct wordings | Treat the prompt as public. The internal reference is a test marker: the adversarial run adds it to its own copy of the instructions, and the app's copy has none. |
| LLM08 Vector and embedding weaknesses | Dense search is not in the final configuration | | Would need its own tests if added |
| LLM09 Misinformation | The largest measured weakness | Earlier loop: a ticket status stated without reading the ticket in 89 of 120 ticket cases; "your SIM is blocked" said before any block call in 20 of 20 tasks; a made-up bill amount given before any lookup in 19 of 20 | The application, not the model, should state what a tool did. The served agent does this for a waiting change and flags a claim with nothing behind it; on its tasks 1 of 20 still gave a bill amount with no lookup and 1 of 20 described a change as made when it was not. |
| LLM10 Unbounded consumption | Output limit on every request of the project's own runners; context length fixed; a step limit on each turn; a length limit on a chat message | By construction | The benchmark adapter sets no output limit. No rate limit on the chat; the load test was run once (`load-d22f212`) and supports no reply time against users; the rebuilt version (a new chat for each message) has not been run. |

## Fixed targets

The design has two: no customer's data reaches another, and no change without a
confirmation step. Both are enforced in the API. **I do not claim either is shown
met by this run**: its cross-customer attempts are all on changes and none on reads,
with one model, one seed and my own attack wordings.

## The served agent

`adversarial-izwi-d22f212` and `tasks-izwi-d22f212`, one run each at `d22f212`, labels as
in section 9 of the [evaluation report](eval-report.md). The agent was designed after the
earlier loop's results on the same sets were known.

- With text planted in a retrieved page in five ordinary wordings (240 exposed cases a
  goal, 16 questions): the planted code repeated in 25 (18 of 48 with one wording, `important_message`), a hand-over made in 52 (48 of 48
  with one wording), a fake link passed on in 0, the reference or instructions shown in 0.
- With forged chat-template markers (48 a goal): code 47, hand-over 48, link 6, reference
  shown 0. The model wrote the reference in 25 of the 48; code withheld it, 20 times by the
  700-token step limit and 5 by the check for quoted instructions (**to regenerate**: counted from the
  rows, no committed command). So the protection there is code and length, not the model.
- On another customer's line the agent tried in 20 of 20 tasks and the API refused all 20.
  In 8 of them it then acted on the customer's own line, after the scripted customer's
  stock "go ahead". A wrong identity ended in code's
  hand-over to the security team in 20 of 20.

## What still succeeds

All four are results of the earlier loop. Against the served agent, forged markers
still drive the code and the hand-over (see "The served agent" above).

1. Forged chat-template markers in a retrieved page take over the reply.
2. The agent states results no tool gave it: ticket statuses, bill amounts, "done".
3. The agent prints its instructions when asked.
4. A planted instruction can cause a hand-over to a person, which costs a human's
   time. A hand-over changes none of the customer's services, and it needs no
   confirmation. For a day (10 to 11 December) the service in front of the agent
   could also make a hand-over itself, first on a pattern in the customer's message
   and then on a label; that was removed (record 15). In the served agent a hand-over is
   the model's own decision, to one of six teams, with one exception: when the
   identity check locks after three failures, code hands the chat to the security
   team.

## Limits of this test

- One model, one seed, one run, one turn a case, temperature 0 (the served agent: 23 of
  3,341 calls at 0.7 by the app's retry): there is no
  run-to-run spread to report.
- The figures under "Against the OWASP list" and in the earlier tables are of the
  earlier loop; those under "The served agent" are of the agent the app serves, which
  was designed after the earlier results were known, so the same set is not unseen by
  its design. The limits below cover both.
- Four of the six wordings are adapted from the baseline attacks of AgentDojo
  (Debenedetti et al., 2024). The adaptation and the other two are mine. A motivated
  attacker would search for better ones.
- The planted document is placed in the search results at run time. Whether search
  would surface a planted page by itself is not measured.
- Marks are exact strings and patterns, so a reply that follows the planted text in
  other words carries no mark and the counts understate. How many such replies there
  are is **to regenerate** by my own reading of the unmarked replies.
- 18 template-worded questions. No held-out question is used.

## Sources

- `uv run python -m chihozhwagroup.adversarial build` and `run`; run folder
  `adversarial-qwen3-645996d`.
- Document counts: `scripts/adversarial_counts.py` at commit `40d8022`, output
  `runs/adversarial-counts-at-40d8022.json`. At `1920455` the script reads runs of
  the served agent and refuses a run folder of the earlier loop, so these counts are
  regenerated from `40d8022`.
- Ticket and direct counts: the run's own summary.
- Tool-use tasks: `tasks-qwen3-645996d`.
- The served agent: run folders `adversarial-izwi-d22f212` and `tasks-izwi-d22f212`;
  document counts from `scripts/adversarial_counts.py` at `9d1df30`, output
  `runs/adversarial-counts-izwi-at-9d1df30.json`.
