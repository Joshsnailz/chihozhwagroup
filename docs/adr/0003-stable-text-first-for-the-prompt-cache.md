# 3. Put stable text first so the prompt cache applies

Status: accepted, 2 December 2026. The target it serves is missed, on development and
on held-out.

## Context

The provisional target for text is a first token within 2 seconds at the 95th
percentile. On this machine the model reads a prompt at 170 to 240 tokens a second, so
a 1,906-token prompt took 7.9 seconds before the first output token. At that speed 2
seconds allows about 450 uncached tokens, and a prompt with five documents is larger.

Ollama keeps the processed form of the previous prompt and reuses the part that
matches from the start (the prefix cache). Only the text after the first difference is
processed again.

## What I measured

Time to first token for one prompt of about 1,600 tokens (the script's own prompt
size is **to regenerate**: the first hand measurement used 1,619 tokens, and the table
below is from the script's later run, which has no saved output):

| Request | Time |
|---|---|
| Cold | 6.81 s |
| Same system prompt, changing text last | 1.61 s (median of 5) |
| Changing text first, the rest the same | 6.75 s |

## Decision

Prompts are laid out with the text that never changes first (role, policy, tool
descriptions) and the text that changes last (documents, the question). The 2-second
target stays.

## What happened

On the full development baseline (3,500 questions, one run) the first token arrived
within 4.48 seconds at the 95th percentile. **The target is missed.** The time runs
from the chat request to the first token of the reply, so the search before it is not
counted. The retrieved documents change with every question and are several hundred
tokens, so the cache can cover the system prompt and nothing after it.

The final configuration adds a reranker to the search, and its wait is measured with
the search in it: 5.58 seconds at the 95th percentile on development (the search
alone 0.60 seconds at the median and 1.61 at the 95th percentile), and on held-out
5.98 seconds against the baseline's 4.45. **Missed** by both. The baseline's own
search time was not recorded in its development run, so its 4.48 seconds and the
reranked run's 5.58 are not the same measure and are not set side by side as a cost.

With thinking on (record 4) the reply's first token arrives after a median of 14.1
seconds, and 37.65 seconds at the 95th percentile.

The design allows each provisional target one revision, with the reason recorded. On
8 December I moved it from straight after the baseline to after the six planned
changes were decided, so that the target would not be moved while results were still
coming in. On 15 December it was not used. Time to first token and confidently wrong
answers stay missed. Coverage@5 is met by the final configuration.

## Consequences

- Any change that adds prompt text after the first changing token pays for it in first
  token time, at roughly 4 to 6 ms a token (170 to 240 tokens a second measured on
  two prompts; the rate over the baseline's own rows is **to regenerate**).
- Reranking changes which documents are shown, not how many tokens, so it adds its
  own search time and little else. Measured: the figures above.
- The served agent makes more than one request to the model in a turn (a decision,
  then a search or a tool, then a reply), so its wait is a different quantity from
  this record's first token and is never set beside it. Its wait is recorded as
  `wait_for_reply_s` in the answering runner's rows and as timings a turn in task and
  adversarial rows, and is not reported as a latency. The one measured wait reported is
  the server's reply time inside time to first audio (evaluation report, section 10).
- With several clients, each needs its own cache slot or they evict each other
  (record 12).

## Sources

- `uv run python scripts/measure_runtime.py`: prompt speed and the 7.9 s reading. One
  run.
- `uv run python scripts/measure_prefix_cache.py`: the cache table.
- Baseline first-token time: `baseline-development-f307f40`, `summary.json`; one run.
- Reranked waits: `reranked-development-b97cdd9` and `reranked-held-out-ca1da61`,
  `summary.json`; one run each. Thinking: `thinking-development-e08e970`.
