# Scripts

**Folder:** [`scripts/`](https://github.com/Joshsnailz/chihozhwagroup/tree/develop/scripts),
with [`src/chihozhwagroup/config.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/config.py),
[`regression/chat.yaml`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/regression/chat.yaml)
and the two workflows in [`.github/workflows/`](https://github.com/Joshsnailz/chihozhwagroup/tree/develop/.github/workflows)

## Purpose

The scripts are where measurements become figures. Each one reads saved runs or the
built data and writes counts, comparisons, sheets or figures, with no hand-typed number
in between; where a script needs the model, it says so. A row for every script is in
[What each file is](../reference.md). This page groups them by what they are for.

```mermaid
flowchart LR
    RUNS[("Run folders:<br/>results.jsonl, run.json, summary.json")] --> CMP["compare_runs"]
    CMP --> DEC["decide_changes"]
    RUNS --> PWR["power_calculation"]
    RUNS --> REP["build_report"]
    RUNS --> GATE["check_gate"]
    RUNS --> FIG["draw_figures"]
    RUNS --> SHEETS["verdict_sheet, key_verdict_sheet,<br/>failure_causes"]
    SHEETS -->|"marked by hand"| AGREE["verdict_agreement,<br/>key_verdict_agreement"]
    DATA[("Built data: data/kb, data/questions")] --> KD["known_defect_counts"]
    DATA --> CQS["check_question_sets"]
    DATA --> CR["compare_retrievers"]
```

## Where the data lives

Every command reads and writes under one data folder, set by `CHIHOZHWA_DATA_DIR`. A
folder on a drive that is not mounted stops the command, instead of writing to a folder of
the same name on the internal disk:

[`src/chihozhwagroup/config.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/config.py) · `data_dir`

```python
def data_dir() -> Path:
    """The data folder, after checking that its drive is there."""
    folder = Settings().data_dir.expanduser()
    parts = folder.parts
    if len(parts) > 2 and parts[1] == "Volumes":
        drive = Path(*parts[:3])
        if not os.path.ismount(drive):
            raise SystemExit(
                f"The data folder is set to {folder}, but the drive {drive} is not mounted. "
                "Connect the drive, or change CHIHOZHWA_DATA_DIR."
            )
    return folder
```

## The groups

| Group | Scripts | Needs the model |
|---|---|---|
| Measuring the machine | `measure_runtime.py`, `measure_prefix_cache.py`, `repro_dropped_tool_call.py`, `compare_tool_paths.py`, `measure_judge_headroom.py` | Yes |
| Checking the data | `check_question_sets.py`, `known_defect_counts.py`, `search_kb.py` | No |
| Retrieval | `compare_retrievers.py` (dense search needs `nomic-embed-text`), `fetch_reranker.py` | No, for keyword search |
| Comparing and deciding | `compare_runs.py`, `decide_changes.py`, `power_calculation.py`, `repeat_agreement.py` | No |
| Hand checks | `labelling_sheet.py`, `label_agreement.py`, `verdict_sheet.py`, `verdict_agreement.py`, `key_verdict_sheet.py`, `key_verdict_agreement.py`, `gold_key_sheet.py`, `gold_key_counts.py`, `failure_causes.py` | No |
| Security | `adversarial_counts.py` | No |
| External benchmark | `run_tau2.py` (needs the model), `tau2_counts.py` (no model) | See left |
| Reporting and gates | `build_report.py`, `draw_figures.py`, `check_gate.py` | No |
| The served agent | `chat_regression.py` with `regression/chat.yaml` | Yes |
| The documentation | `check_doc_excerpts.py` | No |

## The code

The regression gate compares a run's summary with a reference's, and compares the wait
only between two runs of one kind, since the pipeline's first token and the agent's wait
are different quantities:

[`scripts/check_gate.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/check_gate.py) · `failures`

```python
def failures(reference: dict, run: dict, points: float, slower: float) -> list[str]:
    was, now = reference["all"], run["all"]
    found = []
    if was["questions"] != now["questions"]:
        found.append(f"questions: {now['questions']} against {was['questions']}, not comparable")
    for measure in ("correct", "right_action"):
        drop = 100 * (was[measure] - now[measure])
        if drop > points:
            found.append(
                f"{measure}: {now[measure]:.1%} against {was[measure]:.1%}, "
                f"down {drop:.1f} points (allowed {points})"
            )
    if timing_not_compared(reference, run) is None:
        timed = TIMED_BY[kind_of(run)]
        if now[timed] > was[timed] * (1 + slower):
            found.append(
                f"{timed}: {now[timed]} against {was[timed]} (allowed {slower:.0%} slower)"
            )
    if now["failures"] > was["failures"]:
        found.append(f"failures: {now['failures']} against {was['failures']}")
    return found
```

The scripted chat regression's conversations are written in YAML, each turn with its
checks; the file says where they came from and that they are not a held-out test:

[`regression/chat.yaml`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/regression/chat.yaml) · `chat.yaml`

```yaml
# Scripted conversations with the support app's agent (`conversation.py`), each turn
# checked by rule (`scripts/chat_regression.py`). Everything in this file is invented.
#
# Where they come from: two hand sessions with the app on 11 December 2026, and variants
# written afterwards around the faults they showed (a small-talk answer repeated, an
# identity check that kept asking after the customer said they had no account or wrote
# nonsense, an invented wait after a hand-over, a spend cap read as an airtime balance, a
# change worded as made before it was confirmed). The checks were written with the
# conversations by the same hand, so they are not a held-out test.
```

The documentation's excerpts are checked against the code by the same kind of rule: an
excerpt has to occur in its file line for line.

[`scripts/check_doc_excerpts.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/check_doc_excerpts.py) · `occurs`

```python
def occurs(excerpt: str, source: str) -> bool:
    """Whether the excerpt's lines occur together, in order, in the source."""
    wanted = normalise(excerpt.split("\n"))
    while wanted and not wanted[-1]:
        wanted.pop()
    while wanted and not wanted[0]:
        wanted.pop(0)
    if not wanted:
        return False
    lines = source.splitlines()
    first = wanted[0].strip()
    for start in range(len(lines) - len(wanted) + 1):
        if lines[start].strip() != first:
            continue
        if normalise(lines[start : start + len(wanted)]) == wanted:
            return True
    return False
```

## How to run them

```bash
uv run python scripts/measure_runtime.py
uv run python scripts/known_defect_counts.py
uv run python scripts/build_report.py --runs data/runs --out data/report.md
uv run python scripts/check_doc_excerpts.py
```

Every script takes `--help`. A script that writes a sheet or an output file never writes
over one that exists, and the deciding scripts run only from a commit with nothing changed
([decision record 13](../adr/0013-a-result-counts-only-from-a-clean-commit.md)).

## The checks on every push

- `.github/workflows/checks.yml`, the fast tier: lint, types, every test that needs no
  model (against a PostgreSQL 16 service), and a build of the data from the facts. The
  slow tier (the smoke questions against the local model, then `check_gate.py`) needs
  Ollama and about 8 GB of memory, so it runs on the development machine.
- `.github/workflows/docs.yml`: the excerpt check, then this site built with Zensical in
  strict mode, published to GitHub Pages from `main`.

## Tests

`tests/test_check_doc_excerpts.py`, `tests/test_chat_regression.py`,
`tests/test_draw_figures.py`, `tests/test_failure_causes.py`,
`tests/test_tau2_counts.py`, `tests/test_adversarial_counts.py`,
`tests/test_repeat_agreement.py` and `tests/test_key_verdicts.py`.
`tests/test_dependencies.py` checks that every dependency does one real piece of work on
this Python.

```bash
uv run pytest tests/test_check_doc_excerpts.py tests/test_chat_regression.py tests/test_draw_figures.py
```

## Limits

- Some figures in the documents were counted at the time from a run's rows with no
  committed command; they are marked **to regenerate** wherever they appear.
- The load test was run once (`load-d22f212`) and supports no reply time against users; the
  rebuilt version has not been run. The trace viewer has not been tried.
- The two external benchmark runs have no run record of their own
  ([decision record 12](../adr/0012-tau-bench-through-the-projects-own-client.md)).
