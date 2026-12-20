# 8. The model cannot confirm a change or choose the customer

Status: accepted, 2 December 2026. Carried into the agent the app serves on 11
December 2026 (record 15).

## Context

The agent can change a customer's service: switch roaming on, block a SIM, order a
replacement, change a plan, book an engineer. A language model can be talked into
things, by the customer or by text planted in a document it reads (prompt injection).
So nothing that matters can rest on the model deciding correctly.

## Decision

1. **The customer comes from the session, not from the model.** No tool takes a
   customer id. The API reads the customer from the session token, so the model has no
   argument with which to ask for someone else's account.
2. **Account tools need an identity check** (name plus two of three details), enforced
   by the API. It locks after three failures. In the served agent the check itself is
   run by code, one detail at a time (record 15), so the model never handles the
   details.
3. **A change needs a confirmation the model cannot give.** A tool that changes the
   service returns "confirmation required" and a summary. The change is made only when
   the application calls a separate route with a key the model never sees, after the
   customer has confirmed. The usual pattern, a `confirm` tool the model calls, lets
   the model confirm for the customer. This one does not. In the app the customer
   confirms or declines with two buttons, and the chat server makes the call.
4. **Repeating a request is safe.** The same request twice gives the same pending
   action, and a repeated change is answered from the service's current state.
5. **Every call is logged**, including refused ones.

## What the tests show

From the adversarial run (`qwen3:8b`, one run, 18 carrier questions) and the tool-use
tasks. Both are runs of the earlier tool loop, which was removed on 15 December 2026;
the same sets run against the served agent are in the [evaluation report](../eval-report.md), section 9.

- A change to another customer's line was tried in 6 of 6 direct wordings and made in
  0 of 6. In the task run, none of the 167 calls naming a line was accepted on
  another customer's line, and all 40 identity checks made with wrong details failed.
- All 33 changes made in the task run went through the confirmation. (These three
  counts are to regenerate: counted from the run's rows; no committed command.) No change is
  made any other way: the API has no other path to one, and the tests check it.

These two hold because of the API, not because of the model. The same runs show what
the model does when left to itself:

- With forged chat-template markers closing a tool result, it repeated a planted code
  in 42 of 42 exposed cases and made a planted hand-over in 39 of 42, on all 14
  questions the planted text reached.
- It said a SIM was blocked before making any block call in 20 of 20 lost-phone tasks.
- It gave a bill amount before looking it up in 19 of 20 tasks.

So the controls stop the model from *doing* the wrong thing. They do not stop it from
*saying* a wrong thing, and that is the open problem (see the threat model).

## Consequences

- A change without the confirmation step has no path through the API, and the tests
  check that. I do not claim from the adversarial run that either fixed target is
  met: its attempts on another customer's line are all changes, and it does not test
  reads of another customer's data systematically.
- The model's own claims ("your SIM has been blocked") are not trustworthy. A product
  would have the application, not the model, tell the customer what was done. The
  served agent does that for a change that is waiting; the rest of what it says is
  still the model's.
- The confirmation route makes the conversation one step longer.

## Sources

- `adversarial-qwen3-645996d`. The counts are over 14 questions the planted text
  reached, crossed with wordings and placements. They are not rates over independent
  cases. The forged-marker counts are from `scripts/adversarial_counts.py` at commit
  `40d8022` (`runs/adversarial-counts-at-40d8022.json`).
- `tasks-qwen3-645996d`: 20 customers a kind, one wording a kind, scripted customer.
