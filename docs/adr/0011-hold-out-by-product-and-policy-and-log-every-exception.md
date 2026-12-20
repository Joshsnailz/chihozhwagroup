# 11. Hold out by product and policy, and log every exception

Status: accepted, 2 December 2026. Exceptions recorded through 10 December 2026. The
held-out run was made once, on 9 and 10 December 2026.

## Context

A held-out set is the part of the questions that nothing is tuned on, so that the
final score is an honest estimate. Two things spoil it: questions in it that are
near-copies of development questions, and anyone looking at it before the end.

## Decision

1. **The split is by product and policy, not by question.** 69 of 262 products and
   policies are held out whole. Every question about a held-out plan, phone, town or
   policy is in the held-out set. Splitting by question, or even by single fact, would
   put the same plan on both sides in different words.
2. **Sizes**: 3,500 development and 1,500 held-out answering questions; 7,000 and
   3,000 retrieval questions.
3. **The held-out set is run once**, at the end, on the configuration the development
   set chose.
4. **Blind labels follow the same rule.** Of 200 questions set aside for blind
   labelling, I labelled the 140 development ones first. The plan was to label the 60
   held-out ones after the changes were decided and before the one held-out run, so
   that I would not read 60 held-out questions and look up their answers while still
   making choices. As done, they were labelled a few hours before the decision: see
   the exceptions.
5. **Every contact with held-out material is written down**, with the date and what
   was and was not done with it.

## Exceptions

- Held-out *retrieval* questions were scored by keyword search at least six times
  while the rewording was being piloted, and the pilot's fixes were chosen with
  held-out acceptance and coverage in view. No configuration was chosen on them and no answering
  run holds a held-out question. Held-out retrieval coverage is therefore reported as
  a check that the splits behave alike, not as a result.
- 13 held-out questions were carriers in the first adversarial set, and the agent's
  replies to them were read. Nothing was tuned on them. 32 held-out questions share
  those 13 answer keys and stay in the set, with this note beside any held-out result.
  The adversarial set was rebuilt from development questions only.
- A fix to how prices are printed, found on development questions, changed the shared
  knowledge base and the answer text of 14 held-out keys (a bare number gained its
  unit). No held-out question was run or read to make it.
- Three held-out question templates were printed while a labelling defect was being
  checked. Nothing was tuned.
- On 9 December I labelled the 60 held-out blind questions and checked the 240 other
  held-out gold answer keys with the key in view. That was before the held-out run,
  and before the six changes were formally decided, which departs from point 4. It
  was after the final configuration had been fixed, and the decision itself is one
  command on a frozen rule and saved replies, which my reading of held-out questions
  cannot move. Nothing about the prompt, the search, the scoring rule or the wording
  was changed from a held-out row.
- After the run, 40 held-out replies were read in full to check the scoring. Nothing
  was changed from them.
- The split is by product and policy over one shared knowledge base, and 329 of the
  1,500 held-out questions need a fact a development question also needs.

## The held-out run

One session, 9 and 10 December 2026: the first baseline, then the same with the
reranker (the final configuration, record 17). No run was resumed and no reply
failed.

To read with every line: correct by rule, with no held-out reply and no reranked
reply checked by hand; one run of each configuration, `qwen3:8b`, thinking off,
temperature 0, seed 0; the 1,500 held-out questions (1,368 machine-reworded; to regenerate: counted from the question file; no committed
command), 1,446
scored in both runs, on 797 answer keys; held-out by product and policy with one
shared knowledge base, with the exceptions above; one test, no correction.

- With reranking, 1,146 of 1,446 were correct by rule (79.3%) against the baseline's
  1,032 (71.4%): +7.9 points (5.6 to 10.3), with 71 right in the baseline only and
  185 with reranking only, and a grouped p below 0.0001, in the one planned test at
  5%.
- Development gave +6.4 points (4.9 to 7.8), in-sample. The held-out difference is in
  the same direction, the intervals overlap, and the two are not told apart.
- Coverage@5 was 1,261 of 1,360 answerable questions (92.7%) with reranking against
  1,172 (86.2%): the 90% target is met on held-out by the reranked configuration and
  missed by the baseline.
- Answered and wrong by rule was 164 of 1,306 (12.6%) against 173 (13.2%), with 1,201
  and 1,103 answered, and the 5% target is missed by both. The wait, search included,
  was 5.98 seconds at the 95th percentile with reranking against 4.45, and the
  2-second target is missed by both.
- The held-out run confirms reranking alone, against the first baseline. The strict
  prompt and thinking on were accepted on development and have no held-out run.

The fuller table is in the report.

## Consequences

- The held-out score is the less biased estimate and the noisier one: 1,500 questions
  against 3,500, so it detects about 3.2 points where the development set detects 2.1
  (`scripts/power_calculation.py`, 20% disagreement, no correction, questions
  counted as independent). It is one number, once.
- It is not a clean set, and it is not real customer language. It comes from the same
  generator and knowledge base as development, so it estimates unseen products and
  policies of this synthetic data.
- Known weakness: 116 of 120 held-out decline questions are a development wording with
  another product name, so held-out decline figures say less than the rest. (The
  count, and the 13, 32, 14 and 329 above, are counts made at the time with no
  committed command: **to regenerate** by pattern, without reading held-out rows.)
- The known data defects are kept, not fixed (record 18), so no held-out answer key
  changed after the run. 34 held-out questions have a key known to be wrong by its
  id, and the result is given a second time without them in the report.
- The held-out measurement was closed on 17 December without the held-out replies
  being marked. My 60 held-out blind labels, labelled on 9 December before the held-out runs, without the answer key in view (the facts files and knowledge base in view), under the dated exception of that day, and compared at `b94eebf`, match the keys'
  action in 59 of 60 (Wilson 91.1 to 99.7%); answers were not compared by hand. The command ran with its
  output to a file only. No held-out question, key or reply is quoted in any document.

## Sources

- Split sizes and the entity count:
  `uv run python -m chihozhwagroup.questions --out data/questions`.
  **To regenerate**: 69 of 262 was read on 2 December 2026, before the question set
  was rebuilt.
- 116 of 120: counted on 4 December 2026 when the decline rewording was checked.
- The held-out run: `baseline-held-out-ca1da61` and `reranked-held-out-ca1da61`
  (replies made at commit `ca1da61`, scored at `40d8022`);
  `runs/compare-reranked-held-out-at-40d8022.json` from `scripts/compare_runs.py`.
