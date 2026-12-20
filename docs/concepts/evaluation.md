# Evaluation

The evaluation is the product of this project and the agent is its subject. This page
covers the ideas the evaluation rests on: golden and held-out question sets, the limits
of synthetic data, scoring by rule checked against hand labels with Cohen's kappa, why
an LLM judge was measured and not used, bootstrap intervals, paired tests, Holm's
correction, and statistical power.

## Golden and held-out sets

**In plain terms.** A *golden set* is a set of questions with answers known to be right,
against which a system's replies are scored. A *held-out set* is a part of it that
nothing is tuned on, kept back for one final run, so that the final score is not
flattered by choices made while looking at the same questions. The rest is the
*development set*: the questions the system is developed on, so its results are
*in-sample*.

**How this project does it.** Every question is generated from the facts with its answer
key, so most answers can be checked by code. The split is by product and policy, not by
question: a held-out plan, phone, town or policy is held out whole, so the development
set never asks about it in any wording
([decision record 11](../adr/0011-hold-out-by-product-and-policy-and-log-every-exception.md)).

[`src/chihozhwagroup/questions.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/questions.py) · `build`

```python
held_out = {
    f"{kind}.{entity.id}"
    for _, kind, entity in bank.site.entities
    if bucket(seed, f"{kind}.{entity.id}") < HELD_OUT_PERCENT
}

def split_of(question: Question) -> str:
    if question.entities:
        return "held_out" if held_out & set(question.entities) else "development"
    return "held_out" if bucket(seed, question.key) < HELD_OUT_PERCENT else "development"
```

The answering set is 5,000 questions (3,500 development, 1,500 held-out), and the
retrieval set 10,000 (7,000 and 3,000). Of 1,000 gold questions, I labelled 200 blind (the
answer written without seeing the key) and checked the other 800 with the key in view.
The held-out set was run once, on 9 and 10 December 2026, and every contact with held-out
material is logged as a dated exception in record 11.

## The limits of synthetic data

**In plain terms.** *Synthetic* data is made by code or by a model rather than collected
from real people. It makes an exact answer key possible, and it is not real customer
language.

**How this project does it.** All of it is synthetic, and the project says so beside
every result: the held-out set comes from the same generator and knowledge base as
development, so it estimates unseen products and policies of this synthetic data, not
real customers. Template questions repeat the pages' own words, which flatters keyword
search: on a 300-question subset, every needed fact was shown for 94.4% of answerable
questions in template wording and 80.4% reworded
([decision record 5](../adr/0005-one-facts-file-templates-for-documents-a-model-for-wording.md)).
So the questions are reworded by a second model family and checked by a third, and the
rewording is not clean either: of 136 reworded questions I labelled blind, I marked 13 as
asking something other than the original. The generators also had defects of their own,
which are counted by rule and kept, with every result given a second time without the
affected questions
([decision record 18](../adr/0018-known-data-defects-kept-and-reported-both-ways.md)).

## Scoring by rule, checked against hand labels

**In plain terms.** Three ways to mark a reply: a person reads it, code checks it against
the answer key (a *rule*), or a second model reads it (an *LLM judge*). A person does not
scale to thousands of replies a run, so an automatic marker is needed, and it is only as
good as its agreement with a person. *Cohen's kappa* measures that agreement corrected
for chance: 1 is perfect, 0 is what chance alone would give.

**How this project does it.** The deciding score is **correct by rule**: the right action
(answer, decline or hand off), and for an answer, the key's value in the reply. It is never
called accuracy.

[`src/chihozhwagroup/scoring.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/scoring.py) · `score`

```python
def score(question: dict, action: str, reply: str) -> dict:
    """What was expected, what was done, and whether an answer held the key's value."""
    expected = question["expected"]
    result: dict[str, Any] = {
        "expected": expected,
        "action": action,
        "right_action": action == expected,
        "answer_matches": None,
        "correct": None,
    }
    if expected == "answer":
        # A list answer cannot be scored by rule. It is left out whatever the model did:
        # were a decline counted wrong and an answer left out, the questions a score is
        # taken over would depend on the model's own action.
        if isinstance(question["answer"], list):
            held = None
        else:
            held = matches(question, reply) if action == "answer" else False
        result["answer_matches"] = held
        result["correct"] = held
    elif expected == "hand_off":
        team = str(question["answer"]).lower().removesuffix(" team")
        result["names_the_team"] = team in reply.lower()
        result["correct"] = action == "hand_off"
    else:
        result["correct"] = action == "decline"
    return result
```

Before the rule decided anything, I marked replies by hand against a pass mark set
beforehand: kappa of at least 0.80, the low end of its 95% interval at least 0.60, and
(on the first check) the rule's share right within 5 points of mine
([decision record 9](../adr/0009-score-by-rule-checked-against-hand-verdicts.md)):

[`scripts/verdict_agreement.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/verdict_agreement.py) · `PASS_MARK`

```python
PASS_MARK = {"kappa_at_least": 0.80, "interval_low_at_least": 0.60, "shares_within_points": 5.0}
```

| Check | Rows | Agrees with me | Kappa | Pass mark |
|---|---|---|---|---|
| Rule, on baseline replies to 140 questions I labelled blind; rows where the rewording still asks the same question | 121 | 115 (95.0%) | 0.88 (0.77 to 0.96) | Met |
| Rule, on 130 strict, fused and dense replies marked with the key in view; rows where the key fits the question | 126 | 116 (92.1%) | 0.82 (0.71 to 0.92) | Met |

The two checks are on different rows, made differently, and are not pooled. On answers
alone (the part of the score a change moves), the rule's kappa is 0.73 (0.49 to 0.91) on
87 rows. No reranked reply, no reply made with thinking on and no held-out reply has been
marked by hand; the 60-row sheet of held-out replies was closed unmarked.

## LLM-as-judge, and why it was not used

**In plain terms.** An *LLM judge* is a second model asked whether a reply is correct, or
whether everything it says is supported by the pages shown (*grounded*). It reads
meaning where a rule reads strings, and it can be wrong in ways that are hard to see.

**How this project does it.** A judge from another model family, `mistral-nemo:12b`, was
held to the same pass mark and did not meet it: on the 91 same-question answers it rules
on, it agreed with me on 83 (91.2%), kappa 0.71 (0.49 to 0.88). **Not met**, so it decides
nothing and is kept as a measured negative result (`chihozhwagroup.judge`,
[Baseline and scoring](../components/baseline-and-scoring.md)). Its "grounded" verdicts
have no hand label to be checked against, so the design's grounding target (95%) is **not
measured**. One departure, stated: the judge was picked for memory and speed, not by
comparing two candidates against my labels.

## Bootstrap intervals

**In plain terms.** A *confidence interval* says how far a measured number could be from
the true one by chance. The *bootstrap* works it out by resampling the data many times
and seeing how much the number moves. Here the same question appears in several
wordings that pass or fail together, so resampling single questions would make the
interval too narrow.

**How this project does it.** Every interval on a difference resamples whole groups of
questions that share an answer key:

[`scripts/compare_runs.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/compare_runs.py) · `compare`

```python
# One row per group of questions with the same key: the sum of (b - a), and the count.
groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
for i, (x, y) in zip(shared, pairs, strict=True):
    group = groups[(keys or {}).get(i, i)]
    group[0] += y - x
    group[1] += 1
gained = np.array([group[0] for group in groups.values()], dtype=float)
counted = np.array([group[1] for group in groups.values()], dtype=float)
```

and then resamples those groups:

[`scripts/compare_runs.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/compare_runs.py) · `compare`

```python
interval = bootstrap(
    (gained, counted),
    lambda g, n: g.sum() / n.sum(),
    paired=True,
    vectorized=False,
    n_resamples=draws,
    method="percentile",
    rng=np.random.default_rng(seed),
).confidence_interval
spread = [round(float(interval.low), 4), round(float(interval.high), 4)]
```

## Paired tests

**In plain terms.** When two configurations answer the same questions, only the questions
where one is right and the other wrong carry information. A *paired test* looks only at
those. *McNemar's test* is the classic one, and it treats every question as independent.

**How this project does it.** `compare_runs.py` gives the exact McNemar test, and beside
it a *sign-flip test* that keeps questions sharing a key together: if there is no real
difference, each group of questions is as likely to have gained as lost, so the sign of
each group's sum is flipped at random. The grouped test is the one that decides.

[`scripts/compare_runs.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/compare_runs.py) · `compare`

```python
# McNemar's test treats every question as independent. This one does not: under
# no real difference, each group of questions with one key is as likely to have
# gained as lost, so the sign of each group's sum is flipped at random.
grouped_p = float(
    permutation_test(
        (gained,),
        lambda x, axis: x.sum(axis=axis),
        permutation_type="samples",
        vectorized=True,
        n_resamples=FLIPS,
        batch=2000,
        alternative="two-sided",
        rng=np.random.default_rng(seed),
    ).pvalue
)
```

## Holm's correction

**In plain terms.** Test six changes at 5% each and the chance that at least one "wins"
by luck is about a quarter. *Holm's correction* tests the smallest p-value at 5% / 6, the
next at 5% / 5, and so on, stopping at the first that fails, so the chance of any false
win stays at 5%.

**How this project does it.** Six changes were planned before any was run, and each was
compared once with the baseline on the full development set. A planned change with no
comparison (search by section was not run) counts as a p-value of 1, which keeps the
correction as strict as if all six had been run. A change is accepted only if it passes
and is an improvement ([decision record 10](../adr/0010-one-test-per-change-with-a-correction-for-six.md)):

[`scripts/decide_changes.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/decide_changes.py) · `decide`

```python
p_values = [comparison["grouped_sign_flip_p"] for comparison in comparisons]
padded = p_values + [1.0] * (planned - len(names))
adjusted = multipletests(padded, alpha=ALPHA, method="holm")[1]
decided = {}
for name, comparison, p_adjusted in zip(names, comparisons, adjusted, strict=False):
    decided[name] = {
        "baseline": comparison["runs"]["a"],
        # The one commit whose scoring rule every score decided on is from.
        "scored_at_commit": at,
        "questions_scored_in_both": comparison["questions"],
        "difference_b_minus_a": comparison["difference_b_minus_a"],
        "difference_95_interval": comparison["difference_95_interval"],
        "grouped_sign_flip_p": comparison["grouped_sign_flip_p"],
        "holm_adjusted_p": float(p_adjusted),
        "accepted": bool(p_adjusted <= ALPHA and comparison["difference_b_minus_a"] > 0),
    }
return decided
```

## Power

**In plain terms.** *Power* is the chance a test finds a difference that is really there.
A *power calculation*, made before the runs, says how many questions are needed to find a
difference of a given size, or the smallest difference a set of a given size can find.

**How this project does it.** The sizes of the sets were fixed by a power calculation
assuming two configurations disagree on 20% of questions
([Statistical power](../power.md)). At that assumption the full development set detects
about 2.1 points with one test and about 2.6 at the first level of Holm's correction, for
McNemar's test with every question counted as independent. The deciding test is the
grouped one, and its power is **not calculated**.

[`scripts/power_calculation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/power_calculation.py) · `needed`

```python
def needed(discordance: float, change: float, alpha: float = ALPHA) -> int:
    """Questions needed to detect `change` (a proportion) at this discordance."""
    z_alpha = float(norm.ppf(1 - alpha / 2))
    top = z_alpha * math.sqrt(discordance) + Z_POWER * math.sqrt(discordance - change**2)
    return math.ceil(top**2 / change**2)
```

What the power note does not claim: that a comparison "had the power" to find the
difference it found. Power is worked out before a result, not read back from it.
