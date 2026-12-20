# 4. The question sets

## Goal

Questions with answers known to be right, enough of them to detect a small change, a part
kept back for one honest final run, and wording that does not hand the search the answer.

## What I did, and how

**Generated from the facts, with the key attached.** Each question carries its answer, the
facts with their values that an answer has to rest on (*needs*), the earlier values that
out-of-date pages still state (*traps*), and what is expected: answer, hand off to a named
team, or decline. A page is relevant when it states a need with its current value, so the
retrieval answer key is derived from the knowledge base's manifest, never typed:

[`src/chihozhwagroup/questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/questions.py) · `build`

```python
"needs": [
    {"atom": n.atom, "value": n.value, "item": n.item, "announced": n.announced}
    for n in question.needs
],
"traps": [
    {"atom": n.atom, "value": value}
    for n in question.needs
    for value in earlier.get(n.atom, [])
    if value != n.value
],
"entities": list(question.entities),
```

**Sizes from the power calculation**: 10,000 retrieval questions (7,000 development, 3,000
held-out) and 5,000 answering questions (3,500 and 1,500), with a smoke subset of 300 and
a nightly subset of 1,400 that decides nothing.

**Held out by product and policy, not by question.** Every plan, phone, town, fee and
policy belongs to one side, and a question is held out when it touches anything on the
held-out side, so the development set never asks about a held-out product in any wording
([decision record 11](../adr/0011-hold-out-by-product-and-policy-and-log-every-exception.md)).

**Reworded in a customer's voice.** Template questions repeat the pages' own words. A
second model family (`granite3.3:8b`) rewrites each one, never shown a page, and a
rewording is kept only if code finds the original's names and numbers in it and a third
model (`mistral-nemo:12b`) picks the original out of five near misses
([Question sets](../components/question-sets.md)).

**Labelled by hand.** 1,000 gold questions. I labelled 200 blind: I wrote the right action
and answer without seeing the key, with the facts files and the knowledge base in view. The
sheet gives nothing away:

[`scripts/labelling_sheet.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/labelling_sheet.py) · `labelling_sheet.py`

```python
"""Write the sheet the blind labels are entered in.

The answer keys of the question sets are worked out by code from the facts. Before a
score that rests on them is trusted, 200 of the questions are answered by hand without
sight of the key, and the two are compared. This writes those questions to a CSV file
with empty columns for the label. Nothing in it gives the key away: no answer, no
question type and no expected action.
```

The other 800 I checked with the key and the facts it was built from in view.

## What was measured

- **Why rewording matters.** On a 300-question subset, the five pages shown covered every
  needed fact for 94.4% of the 270 answerable questions in template wording and 80.4%
  reworded, and the answers were correct by rule for 251 of 288 against 210 of 288 (one
  run each). Template wording would have hidden most of the retrieval problem.
- **Rewording yield.** 9,209 of 9,902 retrieval questions were accepted by both checks.
- **Blind labels against the keys, development.** On the 140 development questions, my
  action agrees with the key's on 140 of 140 (95% interval 97.3 to 100%). I marked 13 of
  the 136 reworded ones as asking something other than the original (9.6%, 95% interval
  5.7 to 15.7).
- **Keys checked with the key in view.** Of 800, I marked 792 as following from their
  facts and 8 as wrong (seven trip keys and one call price to an unlisted country). This
  is one marking and not a blind check, and it cannot catch a key built from too few
  facts, which is the fault the wrong keys have.
- **Held-out blind labels.** The 60 were labelled on 9 December, before the held-out run.
  They match the keys' action in 59 of 60 (Wilson 91.1 to 99.7%; labelled before the held-out runs without the key in view, the facts files and
  knowledge base in view, under the dated exception of 9 December; compared at `b94eebf`); answers were not
  compared by hand, and the held-out replies were not marked.

## What went wrong

- **The rewording is not clean.** About one reworded question in ten in the blind sample
  is scored against the key of a different question. The share for the whole set is not
  measured; the same questions are on both sides of every comparison, and whether the
  damage falls equally on every configuration is not measured either.
- **The held-out set was touched, and every touch is logged.** Held-out retrieval
  questions were scored by keyword search at least six times while the rewording was
  piloted; 13 held-out questions were carriers in the first adversarial set; a price fix
  found on development questions changed the answer text of 14 held-out keys; three
  held-out templates were printed while a labelling defect was checked; the 60 held-out
  labels and 240 held-out key checks were made before the held-out run, after the final
  configuration was fixed; and 329 of the 1,500 held-out questions need a fact a
  development question also needs. Nothing about the agent, prompt, search, scoring rule
  or wording was changed from a held-out row. (The 13, 14 and 329 were counted at the
  time: to regenerate.)
- **Held-out decline questions say less than the rest**: 116 of 120 are a development
  wording with another product name (to regenerate).
- **The key check found defects the generator had**, which are kept and reported both
  ways (step 3).
