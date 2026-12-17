# Knowledge base

**Files:** [`facts/`](https://github.com/Joshsnailz/chihozhwagroup/tree/develop/facts),
[`src/chihozhwagroup/facts.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/facts.py),
[`src/chihozhwagroup/kb.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/kb.py)

## Purpose

An evaluation needs an answer key that is right. If a model wrote both the documents and
the answers, a wrong answer and a wrong key would look the same. So one set of facts is the
source of truth: 1,199 small facts about the invented company, in one YAML file for each of
13 areas. The knowledge base the agent searches is generated from them by templates, never
rewritten by a model, and each page records which facts it states with which value. That
record (the *manifest*) is the answer key for retrieval.

The knowledge base is messy on purpose, because retrieval breaks on mess: 3,228 pages,
2,537 current and 691 out-of-date copies, in HTML, Markdown, plain text and PDF price
tables, with the same fact stated in many places.

## How it is built

```mermaid
flowchart LR
    Y["facts/*.yaml"] --> L["facts.load_all:<br/>strict Pydantic models"]
    L --> S["kb.Site for today"]
    L --> P["kb.Site for the day before<br/>each recorded change"]
    S --> D["Current pages"]
    P --> O["Out-of-date copies<br/>(where a page said something else then)"]
    D --> W["Files: HTML, Markdown, text, PDF"]
    O --> W
    W --> M["manifest.jsonl: the facts each page states<br/>(the answer key, never searched)"]
```

## The code

A fact file states a value and keeps its earlier values, each with the day it stopped
being true:

[`facts/mobile.yaml`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/facts/mobile.yaml) · `plans`

```yaml
- id: mobile-lite
  name: Mobile Lite
  monthly_price_pence: 900
  data_gb: 5
  contract_months: 12
  network: 4G
  included_roaming_zones: []
  open_to_new_customers: true
  changes:
    - field: monthly_price_pence
      previous_value: 750
      changed_on: 2026-04-01
      reason: Annual price rise
```

The loader is strict: an unknown field, or a change that names a field that does not
exist or changes nothing, stops the build.

[`src/chihozhwagroup/facts.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/facts.py) · `Entity`

```python
class Entity(Strict):
    id: Identifier
    name: str
    changes: list[Change] = []

    @model_validator(mode="after")
    def changes_refer_to_real_fields(self) -> Entity:
        for change in self.changes:
            if change.field in DESCRIPTIVE_FIELDS or change.field not in type(self).model_fields:
                raise ValueError(f"{self.id}: a change names the unknown field {change.field!r}")
            if change.previous_value == getattr(self, change.field):
                raise ValueError(f"{self.id}: the change to {change.field} changes nothing")
        return self

    def nested_values(self) -> dict[str, Value]:
        """Checkable values that are not plain fields. Empty for most kinds."""
        return {}
```

Out-of-date pages are written by rebuilding the site as it stood the day before each
recorded change and keeping every page that said something different then. The file
name does not say which copy is out of date:

[`src/chihozhwagroup/kb.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/kb.py) · `build`

```python
versions: list[tuple[Doc, dt.date, dt.date | None]] = [
    (doc, today, None) for doc in current_site.docs().values()
]
versions += [(doc, today, None) for doc in current_site.announcements()]
seen = {f"{doc.family}/{doc.slug}": {doc.fingerprint()} for doc, _, _ in versions}
for changed_on in reversed(change_days):
    day = changed_on - dt.timedelta(days=1)
    for key, doc in Site(areas, day).docs().items():
        if doc.fingerprint() not in seen.setdefault(key, set()):
            seen[key].add(doc.fingerprint())
            versions.append((doc, day, changed_on))
```

[`src/chihozhwagroup/kb.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/kb.py) · `build`

```python
# The suffix keeps versions of a page apart without the name saying which is stale.
version = hashlib.sha256(f"{doc.family}/{doc.slug}@{day}".encode()).hexdigest()[:6]
doc_id = f"{doc.family}/{doc.slug}-{version}"
rng = random.Random(f"{seed}:{doc_id}")
```

## How to run it

```bash
uv run python -m chihozhwagroup.kb --out data/kb
```

The same seed gives the same files. `chihozhwagroup.seed` writes the same pages into the
`kb` schema of the database, where the agent's search reads them; the tables that say
which page states which fact sit beside them and are never searched.

## Settings

| Setting | Default | What it does |
|---|---|---|
| `--facts` | `facts` | The facts folder |
| `--out` | `data/kb` | Where the pages and `manifest.jsonl` go |
| `--seed` | 20261201 | Small presentation choices (which pages show a date, the wording of some) |
| `SHARE_OF_STALE_PAGES_WITH_A_DATE` | 0.6 | How many out-of-date copies show a date |

## Design decisions

- [5. One set of facts, templates for documents, a model only for question wording](../adr/0005-one-facts-file-templates-for-documents-a-model-for-wording.md)
- [18. Known data defects are kept, counted by rule, and every result is given both ways](../adr/0018-known-data-defects-kept-and-reported-both-ways.md)

## Tests

`tests/test_facts.py` checks the facts' schema and their cross-references.
`tests/test_kb.py` checks the build, for example `test_same_seed_gives_the_same_files`,
`test_every_fact_is_stated_by_a_current_document` and
`test_a_current_document_states_nothing_out_of_date`.

```bash
uv run pytest tests/test_facts.py tests/test_kb.py
```

## Limits

Generating everything from the facts does not make the generators right. The known
defects, each counted by rule with `scripts/known_defect_counts.py` and kept as built
(record 18), include: phone-bundle pages that print both the upfront price and the
instalments (all 260 bundle pages); of the 343 pages with both a current and an
out-of-date copy, 179 with a dated out-of-date copy beside an undated current one, while
the prompt says to prefer the later date; and 53 of 64 offer pages that print a discount
running past the offer's end date.
