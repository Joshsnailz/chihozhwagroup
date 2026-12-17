# 3. Building the world

## Goal

An invented company complete enough to support customers against: products and prices,
policies, a knowledge base, and customer accounts, with an answer key for every question
that does not rest on anyone's opinion.

## What I did, and how

**One set of facts as the source of truth.** `facts/` holds the company as 1,199 small
facts in one YAML file for each of 13 areas. Each checkable value has a stable id (an
*atom*, such as `plan.mobile-core.monthly_price_pence`), and a change records an earlier
value and the day it stopped being true. Everything else is generated from these files by
code ([decision record 5](../adr/0005-one-facts-file-templates-for-documents-a-model-for-wording.md)):

[`src/chihozhwagroup/facts.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/facts.py) · `Atom`

```python
class Atom(Strict):
    """One checkable value."""

    id: str
    value: Value
```

[`src/chihozhwagroup/facts.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/facts.py) · `Change`

```python
class Change(Strict):
    """An earlier value of one field, and the date it stopped being true."""

    field: str
    previous_value: Value
    changed_on: dt.date
    reason: str
```

**A knowledge base that is messy on purpose**, because retrieval breaks on mess: the same
fact on many pages (a help article, an agent note, a one-line FAQ, a town page, a
comparison page, a price guide), four formats with price tables in PDF, near-duplicate
pages from one template, and out-of-date copies left in, written by rebuilding the site
as it stood the day before each recorded change. Pages are built from templates and never
rewritten by a model, because a rewrite could change a stated value and break the answer
key. Each page's record of the facts it states is that answer key:

[`src/chihozhwagroup/kb.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/kb.py) · `build`

```python
"status": "stale" if stale else "current",
"describes_day": day.isoformat(),
"shows_date": shown_date.isoformat() if note else None,
"states": [
    {
        "atom": atom,
        "value": value,
        "true_today": value == truth[atom],
        "part": part,
    }
    for atom, (value, part) in sorted(doc.stated.items())
],
```

**10,000 mock customers**, with their lines, broadband, bills, outages and tickets,
generated from the facts and one seed, in PostgreSQL behind a mock API of 16 tools. Each
bill item names the fact that fixes its amount, so an explanation of a bill can be checked
by code. Details that could belong to a real person are made impossible (phone numbers in
an unused range, postcodes in no UK area, emails at `example.com`). A test pins a hash of
the default generated world.

```bash
uv run python -m chihozhwagroup.kb --out data/kb
uv run python -m chihozhwagroup.seed
```

The components are described in [Knowledge base](../components/knowledge-base.md) and
[World and mock API](../components/world-and-api.md).

## What was measured

- 3,228 knowledge-base pages: 2,537 current and 691 out-of-date copies (the site as it
  stood the day before each of eight recorded changes), from
  `chihozhwagroup.kb`.
- 10,000 mock customers, from `chihozhwagroup.mockdata` and `seed`.
- The knowledge base is passage-sized: a median of 53 words a page, 99% under 130 (to
  regenerate: no committed command yet).

## What went wrong

- **A formatting defect forced a rebuild.** On 4 December, prices for calls, texts and
  daily charges were found printed with no unit. The fix changed 92 documents and the
  answer text of 39 answering-set keys and 95 retrieval-set keys (counted at the time; to
  regenerate). It was before any full run, so every figure from before the rebuild was set
  aside and the runs made again, and no figure from before it is shown beside one from
  after ([decision record 13](../adr/0013-a-result-counts-only-from-a-clean-commit.md)).
- **More defects were found after the full runs, and were kept.** Reading results by hand
  found faults in what the generators built: phone totals keyed as the upfront price plus
  the instalments, trip keys at the daily rate where an add-on costs less, call prices to
  unlisted countries labelled to decline, undated current pages beside dated out-of-date
  ones, and offers whose discount runs past their end date. A rebuild would have meant
  running every configuration again on a shared laptop, so each defect is counted by rule
  and every result is given a second time with the affected questions left out
  ([decision record 18](../adr/0018-known-data-defects-kept-and-reported-both-ways.md)).
  No comparison reads differently without them.
- **SQLite gave way to PostgreSQL.** The mock world began in a SQLite file, which suited an
  evaluation that ran one thing at a time. The web app needed several writers and readers
  at once, migrations and an audit, and a second database for the app would have made
  what is served differ from what is measured. On 11 December PostgreSQL became the only
  database, with a clone for each evaluation run
  ([decision record 14](../adr/0014-postgresql-only-with-a-clone-for-each-run.md)).
