"""Draw the figures of the write-up from result files that already exist.

Every figure is drawn from the output of another command in this folder: a comparison
of two runs, a count, an agreement. Nothing is measured here and no model is called. A
number printed on a figure is read from the file it is drawn from and shown as the file
holds it, so a figure cannot say something its file does not.

    uv run python scripts/draw_figures.py --out data/figures \
        --strict data/runs/compare-strict-development.json \
        --reranked data/runs/compare-reranked-development.json \
        --hybrid data/runs/compare-hybrid-development.json \
        --dense data/runs/compare-dense-development.json \
        --thinking data/runs/compare-thinking-development.json \
        --thinking-summary data/runs/thinking-development/summary.json \
        --coverage data/runs/keyword-by-section-development.json \
        --rule-verdicts data/labels/verdicts-development-agreement.json \
        --key-verdicts data/labels/key-verdicts-development-agreement.json \
        --judge-verdicts data/labels/verdicts-development-agreement-with-judge.json \
        --failure-causes data/labels/failure-causes-development-counts.json

The figures, each drawn when a file it needs is given, or only those named with
`--figures`:

- `changes` (`changes-against-the-baseline.png`): one row for each change compared with
  the baseline by `compare_runs.py --out`. The bar is the difference in points correct
  by rule and the whisker its 95% interval, beside the questions gained and lost. The
  interval is the percentile bootstrap `compare_runs.py` makes, which resamples answer
  keys, and the figure names it with the count of keys the files hold. One change can be
  many times further from the baseline than the rest. The first panel then has every
  change on one scale, and a second has the smaller ones again, drawn larger on a scale
  of narrower range, each panel with its own axis and a heading that says so. No axis is
  broken. A file is given under the name of its change (`--strict`, `--reranked`,
  `--hybrid`, `--dense`, `--thinking`), and the record of its second run has to show
  that change and none of the others: a comparison of the dense run given as `--strict`
  stops, and so does a run with the strict prompt and a reranker. Beyond what the change
  is made of, the two records of a file have to be the same in every setting, input and
  model that both hold: a second run with another chat model, seed, context length,
  number of pages shown, split, subset, knowledge base or wording file is not that
  change alone, and stops; so does one made with another Python, Ollama or quantisation
  of a model both use, as their environments record them, and one whose environments are
  not a list of records or leave out the Python, the Ollama or the quantisation of a
  model the first run's give. What one record alone holds is not compared with the
  other, since a record made earlier holds less: a setting the baseline's record lacks
  is held across the second runs instead, beyond what each change is made of, and the
  figure names a setting that only one run drawn holds outside its own change, with that
  run. Two files of one name stop, since every message names a file by its name. The
  record of the first run has to show the baseline configuration as far as it holds it
  (baseline prompt, keyword search, no reranker, thinking off). Every file has to hold
  the same record of that first run, scores from one commit
  (`answer_keys.scored_at_commit`), and one count of questions. The row for thinking on
  is named with its limit on output, and it needs `--thinking-summary`, the
  `summary.json` of the run that thinks: a note under the figure then gives the
  questions that reached the limit and the score with them counted right, which a
  comparison does not hold. The summary has to be of the run compared. The limit on
  output is higher for a run that thinks, so the same note says how many of its replies
  ran past what a run that does not think may write (`all.long_replies`), none included:
  each such reply differs from the baseline's in a second thing.
- `coverage` (`coverage-by-depth.png`): for keyword search over whole documents, the
  share of questions for which the pages found hold every fact the answer needs, by how
  many pages are kept, from `compare_retrievers.py --out`. `--by-section` adds the two
  bounds of search by section. The design's target is set for the best 5 pages and is
  marked at that depth alone, since there is no target for a deeper search. It is the
  one number on a figure that no file holds (`COVERAGE_TARGET`, `TARGET_DEPTH`); the
  record beside the figure says so, and the file has to hold that depth. The line under
  the title says which questions were measured, in the words of the file's record: the
  split, whether each was asked in the wording an answering run asks it in or as its
  question file words it, the question file, and whether they are a sample or had answer
  keys left out. The question file is named as the result's command was given it where
  that is a plain path such as `data/...`; of a path from the root, from a home folder
  or with `..` in it only the file's name is shown, so that no drive or user name is put
  on a figure. A result made before the file was named is shown with the start of the
  file's hash, which says nothing of what the questions are: for a figure that is to be
  read, measure again with the present `compare_retrievers.py`.
- `agreement` (`agreement-with-hand-verdicts.png`): a table of the scoring rule and the
  judge against verdicts marked by hand, from `verdict_agreement.py`,
  `key_verdict_agreement.py` and `verdict_agreement.py --judge`. The first line of each
  check is the rows its pass mark is read on, with whether the file says the mark was
  met; the second is every row. Where a file records no pass mark the table says none is
  recorded, and nothing is worked out in its place. With the judge's file, the rule and
  the judge are each given a third line over the answers both of them mark on rows that
  ask the same question as written (`on_the_same_question_answers_both_rule_on`), since
  the judge rules on answers alone and the other lines are not over the same rows.
- `facts-shown` (`marked-wrong-by-facts-shown.png`): the replies marked wrong by hand
  where the search showed every needed fact and where it did not, with the intervals the
  file gives, from `failure_causes.py --out`.
- `memory` (`memory-by-context-length.png`): the loaded size of the model at each
  context length, from the output of `measure_runtime.py`. That output is a measurement
  of one machine and is not among the result files in the data folder, so this figure is
  not asked of every run of the command: when `--figures` is not given and its file is
  not given, is not there or holds no sizes, it is left out and a line says why. Named
  with `--figures`, it stops the command like any other.

Beside each figure a `.json` of the same name says what it was drawn from: each input
file with its SHA-256, the options that shaped it, the commit of this code, the
versions of what drew it and the machine it was drawn on. On one machine the same
files, code and versions give the same bytes: the size, the resolution and the typeface
(DejaVu Sans, which comes with matplotlib) are fixed, and nothing in the image says
when it was made. That has been seen on one machine only. Whether another operating
system or processor draws the same bytes is not known, which is why the record names
the machine.

A file that lacks a field a figure needs stops the command with the field's name, and
then nothing at all is written. No figure is written over an earlier file. This code
has to be at a commit with nothing changed, so that a figure can be drawn again.

A share is held to four places in the files and shown to one place of a percentage.
Rounding a rounded number can land a tenth away from the truth, so where a file also
holds the count and what it is out of, the share shown is worked out from those two, and
the command stops if that is not the share the file holds, to the four places it is
held to. The end of an interval is held to four places alone and is rounded from them,
in decimal and not as a float.

A value is also held against the rest of its own file before it is drawn. The command
stops on an interval with its ends the wrong way round or with its own figure outside
it, on coverage or a score that is not between 0 and 1, on more questions stopped at
the limit than the run has, on a score with those counted right that differs where
none was stopped, on groups of verdict rows that do not come to the rows of the sheet,
and on a context length written two ways.
"""

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import matplotlib
from matplotlib import ft2font
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patheffects import withStroke
from matplotlib.textpath import text_to_path
from matplotlib.ticker import MaxNLocator

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit

# 1,400 pixels wide, the width of the column the figures are read in.
WIDTH = 7.0
DPI = 200
MARGIN = 0.35
FONT = "DejaVu Sans"
# In points. At 200 dots an inch these are still about 10 pixels and up when a figure
# is shown at half its width.
SIZES = {"title": 11.5, "text": 9.5, "small": 7.6}
LINE = 1.34
# One colour for what was measured and one for what it is set against. The pair keeps
# apart under the common kinds of colour blindness; text is never in either.
DATA = "#257de0"
ACCENT = "#f47230"
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#9a9a9a"
SURFACE = "#ffffff"
STYLE = {
    "font.family": FONT,
    "font.size": SIZES["text"],
    "axes.unicode_minus": True,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}

# The share of questions whose best 5 pages are to hold every needed fact: the design's
# target. It is a target and not a result, so no result file holds it.
COVERAGE_TARGET = 0.90
TARGET_DEPTH = 5

# Each change by the option its comparison is given under, with its plain name.
CHANGES: dict[str, str] = {
    "strict": "strict hand-off prompt",
    "reranked": "reranking over keyword search",
    "hybrid": "keyword fused with whole-document dense search",
    "dense": "whole-document dense search",
    "thinking": "thinking on",
}
# What the settings of a run's record say where nothing was changed, and the change each
# other value is. A setting an older record does not hold says nothing either way.
PROMPTS = {"baseline": None, "strict-hand-off": "strict"}
RETRIEVERS = {"keyword": None, "hybrid": "hybrid", "dense": "dense"}
# What each change is made of in a run's record. The second run of a comparison may
# differ from the first in these, and in nothing else that both records hold.
MADE_OF: dict[str, dict[str, tuple[str, ...]]] = {
    "strict": {"settings": ("prompt", "system_prompt_sha256")},
    "reranked": {
        "settings": ("reranker", "rerank_depth", "reranker_source", "reranker_tokens"),
        "inputs": ("reranker",),
    },
    "hybrid": {"settings": ("retriever",)},
    "dense": {"settings": ("retriever",)},
    "thinking": {"settings": ("thinking", "max_reply_tokens")},
}
# The parts of a record the two runs are held against each other in. The models are
# compared one by one and not as a whole: a run that searches by meaning has an
# embedding model the baseline has no use for.
COMPARED = ("settings", "inputs", "models")
# A change is left off the second panel when its interval reaches further from zero
# than this many times the middle one of the changes drawn.
FAR = 3
IN_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}

# The files each figure is drawn from, by option, and the name it is written under.
FIGURES: dict[str, tuple[str, tuple[str, ...]]] = {
    "changes": ("changes-against-the-baseline", (*CHANGES, "thinking_summary")),
    "coverage": ("coverage-by-depth", ("coverage",)),
    "agreement": (
        "agreement-with-hand-verdicts",
        ("rule_verdicts", "key_verdicts", "judge_verdicts"),
    ),
    "facts-shown": ("marked-wrong-by-facts-shown", ("failure_causes",)),
    "memory": ("memory-by-context-length", ("runtime",)),
}
# Left out with a line saying why, where another figure would stop the command.
OPTIONAL = ("memory",)


class Lacking(SystemExit):
    """A file does not hold what a figure needs of it."""


@dataclass(frozen=True)
class Source:
    """A result file as read: its name, for the source line and for messages, and what
    it holds."""

    name: str
    held: dict

    def need(self, *path: str) -> Any:
        """The value at a path of keys. A file without it stops the figure: nothing is
        drawn from a value that is not there."""
        at: Any = self.held
        for step, key in enumerate(path):
            if not isinstance(at, dict) or key not in at or at[key] is None:
                raise Lacking(
                    f"{self.name} has no `{'.'.join(path[: step + 1])}`, which this figure "
                    "needs. Nothing is drawn from a value the file does not hold."
                )
            at = at[key]
        return at

    def number(self, *path: str) -> float:
        value = self.need(*path)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise Lacking(f"{self.name} holds `{'.'.join(path)}` as {value!r}, not a number.")
        return value

    def interval(self, *path: str) -> tuple[float, float]:
        value = self.need(*path)
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(isinstance(end, bool) or not isinstance(end, int | float) for end in value)
        ):
            raise Lacking(f"{self.name} holds `{'.'.join(path)}` as {value!r}, not two numbers.")
        if value[0] > value[1]:
            raise Lacking(
                f"{self.name} holds `{'.'.join(path)}` as {value!r}, an interval with its ends "
                "the wrong way round."
            )
        return value[0], value[1]

    def share(self, *path: str) -> float:
        """A share of a whole: a number from 0 to 1."""
        value = self.number(*path)
        if not 0 <= value <= 1:
            raise Lacking(
                f"{self.name} holds `{'.'.join(path)}` as {value!r}, which is not a share "
                "between 0 and 1."
            )
        return value


def rounded(value: float | Decimal, places: int, times: int = 1) -> Decimal:
    """A number of the file to so many places, by its decimal digits and not its float."""
    return (Decimal(str(value)) * times).quantize(Decimal(1).scaleb(-places), ROUND_HALF_EVEN)


def share_of(part: float, whole: float, held: float, where: str) -> Decimal:
    """A count over what it is out of, exactly, once it is seen to be the share held.

    The share in a file is this one rounded to four places, so the two are never more
    than half a unit of the fourth place apart. Shown from those four places it can come
    out a tenth of a point from what the two counts give.
    """
    if part != int(part) or whole != int(whole) or whole <= 0:
        raise Lacking(f"{where} is not a count out of a count: {part!r} of {whole!r}.")
    exact = Decimal(int(part)) / Decimal(int(whole))
    if abs(exact - Decimal(str(held))) > Decimal("0.00005"):
        raise Lacking(
            f"{where} is held as {held!r}, which is not {int(part)} out of {int(whole)}. "
            "The file does not agree with itself, so nothing is drawn from it."
        )
    return exact


def signed(text: str) -> str:
    return text.replace("-", "\N{MINUS SIGN}")


def percent(share: float | Decimal, places: int = 1) -> str:
    return f"{rounded(share, places, 100)}%"


def points(share: float | Decimal, sign: bool = False) -> str:
    """A difference of two shares, in points."""
    value = rounded(share, 1, 100)
    return signed(f"{value:+}" if sign and value else f"{value}")


def to_two(value: float) -> str:
    return signed(f"{rounded(value, 2)}")


def count(value: float) -> str:
    if value != int(value):
        raise Lacking(f"A count is held as {value!r}, which is not a whole number.")
    return f"{int(value):,}"


def width_of(text: str, size: float, weight: str = "normal") -> float:
    """How wide a piece of text is drawn, in inches."""
    font = FontProperties(family=FONT, weight=weight, size=size)
    width, _, _ = text_to_path.get_text_width_height_descent(text, font, ismath=False)
    return float(width) / 72


def wrapped(text: str, size: float, width: float, weight: str = "normal") -> list[str]:
    """The text in lines no wider than a width, broken between words."""
    lines: list[str] = []
    for word in text.split():
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and width_of(longer, size, weight) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines or [""]


class Sheet:
    """A figure laid out in inches from its top left corner.

    Text and plots are placed by measure, top to bottom, and the figure is made once the
    height they come to is known. Nothing is cropped to fit afterwards, so the width in
    pixels is always the same.
    """

    def __init__(self) -> None:
        self.steps: list[Callable[[Figure, Axes, float], object]] = []

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: str = "text",
        color: str = INK,
        weight: str = "normal",
        ha: str = "left",
        va: str = "top",
    ) -> None:
        self.steps.append(
            lambda fig, page, height: page.text(
                x, y, text, fontsize=SIZES[size], color=color, fontweight=weight, ha=ha, va=va
            )
        )

    def paragraph(
        self,
        x: float,
        y: float,
        text: str,
        size: str = "text",
        color: str = INK,
        weight: str = "normal",
        width: float | None = None,
    ) -> float:
        """Text wrapped to a width, from `y` down. Returns where the next thing goes."""
        room = WIDTH - MARGIN - x if width is None else width
        for line in wrapped(text, SIZES[size], room, weight):
            self.text(x, y, line, size, color, weight)
            y += SIZES[size] * LINE / 72
        return y

    def rule(self, x0: float, x1: float, y: float, color: str = GRID, width: float = 0.6) -> None:
        self.steps.append(
            lambda fig, page, height: page.plot([x0, x1], [y, y], color=color, lw=width)
        )

    def plot(
        self, left: float, top: float, width: float, tall: float, draw: Callable[[Axes], None]
    ) -> None:
        def place(fig: Figure, page: Axes, height: float) -> None:
            axes = fig.add_axes(
                (left / WIDTH, 1 - (top + tall) / height, width / WIDTH, tall / height)
            )
            draw(axes)

        self.steps.append(place)

    def finish(self, height: float) -> Figure:
        with matplotlib.rc_context(STYLE):
            fig = Figure(figsize=(WIDTH, height), dpi=DPI, facecolor=SURFACE)
            FigureCanvasAgg(fig)
            page = fig.add_axes((0, 0, 1, 1))
            page.set_xlim(0, WIDTH)
            page.set_ylim(height, 0)
            page.axis("off")
            for step in self.steps:
                step(fig, page, height)
        return fig


def opened(title: str, subtitle: str) -> tuple[Sheet, float]:
    """A sheet with what is measured, and on what, at its top."""
    sheet = Sheet()
    y = sheet.paragraph(MARGIN, 0.26, title, "title", INK, "bold")
    y = sheet.paragraph(MARGIN, y + 0.07, subtitle, "text", SECONDARY)
    return sheet, y + 0.24


def closed(sheet: Sheet, y: float, notes: list[str], sources: list[Source]) -> Figure:
    """The notes and the source line at the foot, and the figure made."""
    for note in notes:
        y = sheet.paragraph(MARGIN, y, note, "small", SECONDARY) + 0.05
    names = ", ".join(dict.fromkeys(source.name for source in sources))
    y = sheet.paragraph(MARGIN, y + 0.03, f"Source: {names}", "small", SECONDARY)
    return sheet.finish(y + 0.2)


def plain(axes: Axes) -> None:
    """Axes with no box and no tick marks: the grid and the labels are enough."""
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0, labelsize=SIZES["small"] + 0.6, labelcolor=SECONDARY, pad=5)
    axes.set_axisbelow(True)
    axes.patch.set_alpha(0)


def whisker(axes: Axes, low: float, high: float, row: float, reach: float = 0.13) -> None:
    """An interval as a line with an end stop at each end."""
    axes.plot([low, high], [row, row], color=INK, lw=1.3, solid_capstyle="butt", zorder=4)
    for end in (low, high):
        axes.plot([end, end], [row - reach, row + reach], color=INK, lw=1.3, zorder=4)


@dataclass(frozen=True)
class Change:
    name: str
    difference: Decimal
    low: float
    high: float
    gained: float
    lost: float

    @property
    def reach(self) -> float:
        return max(abs(self.low), abs(self.high))


def listed(changes: set[str]) -> str:
    """Changes by their plain names, in the order the figure knows them."""
    names = [name for option, name in CHANGES.items() if option in changes]
    return " and ".join(names) or "no change from the baseline"


def changes_shown(source: Source, run: str) -> set[str]:
    """The changes from the baseline configuration that the record of one run shows."""
    settings = source.need("run_records", run, "settings")
    if not isinstance(settings, dict):
        raise Lacking(f"{source.name} holds `run_records.{run}.settings` as {settings!r}.")
    shown = set()
    unnamed = []
    for setting, means in (("prompt", PROMPTS), ("retriever", RETRIEVERS)):
        held = settings.get(setting)
        if held is None:
            continue
        if not isinstance(held, str) or held not in means:
            unnamed.append(f"{setting} {held!r}")
        elif means[held]:
            shown.add(str(means[held]))
    if settings.get("reranker"):
        shown.add("reranked")
    if settings.get("thinking"):
        shown.add("thinking")
    if settings.get("by_section"):
        unnamed.append("search by section")
    if unnamed:
        raise Lacking(
            f"The record of the {'first' if run == 'a' else 'second'} run in {source.name} "
            f"shows a setting this figure has no name for: {', '.join(unnamed)}."
        )
    return shown


def differs_beyond(option: str, source: Source) -> list[str]:
    """Where the record of the second run differs from that of the first, beyond what the
    change it is given as is made of.

    In settings, inputs and models only what both records hold is compared. A record can
    lack a setting or an input because it was made before that was recorded, so one held
    by a single record says nothing either way. The environments are the exception: the
    Python, the Ollama and the quantisation of each model the first record gives have to
    be given by the second too, and the same.
    """
    first, second = source.need("run_records", "a"), source.need("run_records", "b")
    found = []
    for part in COMPARED:
        a, b = first.get(part), second.get(part)
        if not isinstance(a, dict) or not isinstance(b, dict):
            continue
        made_of = MADE_OF[option].get(part, ())
        found += [
            f"{part}.{key}"
            for key in sorted(set(a) & set(b))
            if key not in made_of and a[key] != b[key]
        ]
    a_held = held_in(first.get("environments"), source.name, "first")
    b_held = held_in(second.get("environments"), source.name, "second")
    # The second run's record has to give what the first's gives: the Python, the Ollama,
    # and the quantisation of every model the first run used. It may give more (a model
    # only its change uses).
    found += [
        f"environments.{key} (the second run's record does not give it)"
        for key in sorted(a_held)
        if key not in b_held
    ]
    found += [
        f"environments.{key}"
        for key in sorted(set(a_held) & set(b_held))
        if a_held[key] != b_held[key]
    ]
    return found


def held_in(environments: Any, name: str, run: str) -> dict[str, set[str]]:
    """What a record's environments say of the things two runs have to share: the Python,
    the Ollama, and the quantisation of each model, with every value any of them gives.

    A record has one environment for each time its run was made or resumed. The packages
    are not compared: a run with a reranker has packages a run without one has no use for.
    A record that holds none says nothing either way; one that holds them, or a
    quantisation, in another shape stops, as any value at odds with its file does.
    """
    if environments is None:
        return {}
    if not isinstance(environments, list) or not all(
        isinstance(environment, dict) for environment in environments
    ):
        raise Lacking(
            f"{name} holds the environments of its {run} run as {environments!r}, not as a "
            "list of records."
        )
    held: dict[str, set[str]] = {}
    for environment in environments:
        for key in ("python", "ollama"):
            if key in environment:
                held.setdefault(key, set()).add(str(environment[key]))
        quantisation = environment.get("quantisation", {})
        if not isinstance(quantisation, dict):
            raise Lacking(
                f"{name} holds the quantisation of its {run} run as {quantisation!r}, not as "
                "a level for each model."
            )
        for model, level in quantisation.items():
            held.setdefault(f"quantisation.{model}", set()).add(str(level))
    return held


def second_runs_apart(
    comparisons: dict[str, Source],
) -> tuple[list[str], list[tuple[str, str]]]:
    """The settings the baseline's record does not hold, held across the second runs.

    The first record was made before some settings were recorded, so a second run cannot
    be held against it in those. It is held against the other second runs instead: beyond
    what its own change is made of, each such setting has to be the same in every second
    run that holds it outside its own change. Gives the settings that differ, and each
    setting that only one second run holds outside its own change, with that run's
    option: that run was held against nothing in it.
    """
    values: dict[str, dict[str, Any]] = {}
    for option, source in comparisons.items():
        first = source.need("run_records", "a").get("settings")
        second = source.need("run_records", "b").get("settings")
        if not isinstance(first, dict) or not isinstance(second, dict):
            continue
        made_of = MADE_OF[option].get("settings", ())
        for key in set(second) - set(first) - set(made_of):
            values.setdefault(key, {})[option] = second[key]
    differ = [
        f"settings.{key} ("
        + ", ".join(
            f"{comparisons[option].name}: {value!r}" for option, value in sorted(by_run.items())
        )
        + ")"
        for key, by_run in sorted(values.items())
        if len({json.dumps(value, sort_keys=True) for value in by_run.values()}) > 1
    ]
    alone = sorted((key, *by_run) for key, by_run in values.items() if len(by_run) == 1)
    return differ, alone


def change_of(option: str, source: Source) -> tuple[Change, dict[str, Any]]:
    """One comparison as a row, and what it says of the baseline it was made against."""
    name = CHANGES[option]
    first, second = changes_shown(source, "a"), changes_shown(source, "b")
    if first:
        raise Lacking(
            f"The first run of {source.name} is not the baseline configuration (baseline "
            "prompt, keyword search, no reranker, thinking off): its record shows "
            f"{listed(first)}."
        )
    if second != {option}:
        raise Lacking(
            f"{source.name} was given as --{option}, and the record of its second run does "
            f"not show that change alone ({name}): it shows {listed(second)}."
        )
    beyond = differs_beyond(option, source)
    if beyond:
        raise Lacking(
            f"{source.name} was given as --{option}, and its second run is not the first with "
            f"that change alone ({name}): the two records also differ in "
            f"{', '.join(beyond)}."
        )
    if option == "thinking":
        limit = source.number("run_records", "b", "settings", "max_reply_tokens")
        name = f"{name}, output limited to {count(limit)} tokens"
    low, high = source.interval("difference_95_interval")
    gained, lost = source.number("right_in_b_only"), source.number("right_in_a_only")
    # The difference in the two shares right is the questions gained less those lost,
    # over the questions scored in both runs.
    difference = share_of(
        gained - lost,
        source.number("questions"),
        source.number("difference_b_minus_a"),
        f"`difference_b_minus_a` of {source.name}",
    )
    if not low <= difference <= high:
        raise Lacking(f"{source.name} holds a difference outside its own interval.")
    change = Change(name, difference, low, high, gained, lost)
    against = {
        "commit": source.need("answer_keys", "scored_at_commit"),
        "record": source.need("run_records", "a"),
        "run": source.need("runs", "a"),
        "questions": source.number("questions"),
        "correct": source.share("correct_a"),
        "split": source.need("run_records", "b", "settings", "split"),
        "keys": source.number("groups_resampled"),
    }
    return change, against


# What every comparison drawn together has to hold the same, as a message names it.
AGAINST = {
    "commit": "commit the scores are from (`answer_keys.scored_at_commit`)",
    "record": "record of the first run (`run_records.a`)",
    "run": "first run (`runs.a`)",
    "questions": "count of questions scored in both runs (`questions`)",
    "correct": "share correct in the first run (`correct_a`)",
    "split": "split",
    "keys": "count of answer keys resampled (`groups_resampled`)",
}


def one_of(what: str, held: dict[str, Any]) -> Any:
    """What every comparison holds of the baseline, once it is seen to be one thing."""
    names = list(held)
    first = held[names[0]]
    apart = [name for name in names[1:] if held[name] != first]
    if not apart:
        return first
    if isinstance(first, dict):
        # A record is too long to print: the parts of it that differ are named.
        parts = sorted(
            {
                key
                for name in apart
                for key in {*first, *(held[name] if isinstance(held[name], dict) else {})}
                if not isinstance(held[name], dict) or first.get(key) != held[name].get(key)
            }
        )
        differ = "differs" if len(apart) == 1 else "differ"
        told = f"{', '.join(apart)} {differ} from {names[0]} in: {', '.join(parts)}"
    else:
        told = "; ".join(f"{name}: {held[name]!r}" for name in names)
    raise Lacking(
        f"The comparisons are not against one baseline: they do not hold one {what}. {told}."
    )


def limit_note(compared: Source, summary: Source) -> str:
    """What goes with the row of a run that thinks: the questions that reached the limit
    on output, the score with them counted right, and the replies longer than a run that
    does not think may write. From the run's own summary, once it is seen to be the
    summary of the run compared.

    The limit on output rises with thinking, and the reply is held to it as the thinking
    is. A reply that ran past what the other runs may write is a second difference from
    the baseline, so how many did is said beside the row, none included.
    """
    if summary.need("produced_by") != compared.need("run_records", "b"):
        raise Lacking(
            f"{summary.name} is not the summary of the run compared in {compared.name}: its "
            "`produced_by` is not that file's `run_records.b`."
        )
    scored = summary.share("all", "correct")
    if scored != compared.number("correct_b"):
        raise Lacking(
            f"{summary.name} is not of the scores compared in {compared.name}: its "
            f"`all.correct` is {scored!r} and that file's `correct_b` is "
            f"{compared.number('correct_b')!r}."
        )
    lifted = summary.share("all", "correct_if_stopped_at_the_output_limit_counts")
    if lifted < scored:
        raise Lacking(
            f"{summary.name} holds a score with the questions stopped at the limit counted "
            "right that is below the score as it stands."
        )
    questions = summary.number("all", "questions")
    stopped = summary.number("all", "stopped_at_the_output_limit")
    if stopped != int(stopped) or not 0 <= stopped <= questions:
        raise Lacking(
            f"{summary.name} holds {stopped!r} questions stopped at the limit on output, "
            f"which is not a count out of its {questions!r} questions."
        )
    if not stopped and lifted != scored:
        raise Lacking(
            f"{summary.name} holds no question stopped at the limit on output, and a score "
            "with such questions counted right that is not the score as it stands."
        )
    replies = summary.number("all", "long_replies", "of")
    longer = summary.number("all", "long_replies", "count")
    if longer != int(longer) or not 0 <= longer <= replies <= questions:
        raise Lacking(
            f"{summary.name} holds {longer!r} long replies of {replies!r}, which is not a "
            f"count out of a count of its {questions!r} questions."
        )
    allowed = count(summary.number("all", "long_replies", "over_tokens"))
    if longer:
        long = (
            f"{count(longer)} of its {count(replies)} replies ran past the {allowed} tokens a "
            "run that does not think may write, so the higher limit on output changed those "
            "replies as well as letting the model think."
        )
    else:
        long = (
            f"None of its {count(replies)} replies ran past the {allowed} tokens a run that "
            "does not think may write."
        )
    limit = compared.number("run_records", "b", "settings", "max_reply_tokens")
    return (
        f"Thinking on: {count(stopped)} of the run's {count(questions)} questions reached "
        f"the limit of {count(limit)} tokens on output while the model was still writing. As "
        f"scored, the run is {percent(scored)} correct by rule. With those of them that the "
        f"rule scores counted right it is {percent(lifted)}, the most a higher limit could "
        f"give. {long}"
    )


def changes_figure(
    comparisons: dict[str, Source], thinking_summary: Source | None = None
) -> Figure:
    """Each change against the baseline: the difference in points correct by rule."""
    if not comparisons:
        raise Lacking("No comparison was given, so there is no change to draw.")
    unknown = sorted(set(comparisons) - set(CHANGES))
    if unknown:
        raise Lacking(f"Not a change this figure has a name for: {', '.join(unknown)}.")
    if "thinking" in comparisons and thinking_summary is None:
        raise Lacking(
            "The row for thinking on needs --thinking-summary, the `summary.json` of the run "
            "that thinks. The row is always shown with the questions that reached the limit "
            "on output and the score with them counted right, and a comparison holds neither."
        )
    if thinking_summary is not None and "thinking" not in comparisons:
        raise Lacking(
            "--thinking-summary goes with the row for thinking on, and no comparison was "
            "given as --thinking."
        )
    names = [source.name for source in comparisons.values()]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise Lacking(
            f"Two of the comparisons given are files called {', '.join(twice)}. Every check "
            "and every message names a file by its name, so each has to have its own."
        )
    read = {option: change_of(option, source) for option, source in comparisons.items()}
    differ, alone = second_runs_apart(comparisons)
    if differ:
        raise Lacking(
            "The second runs differ in a setting the baseline's record does not hold, beyond "
            "what each change is made of, so they are not each the baseline with one change: "
            f"{'; '.join(differ)}."
        )
    one = {
        what: one_of(
            named, {comparisons[o].name: against[what] for o, (_, against) in read.items()}
        )
        for what, named in AGAINST.items()
    }
    questions, correct, split, keys = (
        one[what] for what in ("questions", "correct", "split", "keys")
    )
    rows = sorted((change for change, _ in read.values()), key=lambda c: -c.difference)
    middle = statistics.median(row.reach for row in rows)
    far = [row for row in rows if row.reach > FAR * middle]
    near = [row for row in rows if row not in far]

    sheet, y = opened(
        f"Correct by rule, {str(split).replace('_', '-')} questions, one run each: "
        "difference from the baseline",
        f"{count(questions)} questions scored in both runs. Baseline: {percent(correct)} correct "
        "by rule. Bar: the difference in points. Whisker: its 95% interval, a percentile "
        f"bootstrap that resamples the {count(keys)} answer keys those questions have.",
    )
    label_width, value_width, gap = 2.05, 1.5, 0.14
    plot_left = MARGIN + label_width + gap
    wide_plot = WIDTH - MARGIN - plot_left
    narrow_plot = wide_plot - value_width - gap

    def panel(heading: str, shown: list[Change], row: float, values: bool, y: float) -> float:
        y = sheet.paragraph(MARGIN, y, heading, "text", INK, "bold") + 0.1
        plot_width = narrow_plot if values else wide_plot
        tall = row * len(shown)
        low = min(0.0, *(100 * c.low for c in shown))
        high = max(0.0, *(100 * c.high for c in shown))
        pad = 0.07 * (high - low)

        def draw(axes: Axes) -> None:
            plain(axes)
            axes.set_xlim(low - pad, high + pad)
            axes.set_ylim(len(shown) - 0.5, -0.5)
            ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(low, high)
            ticks = [tick for tick in ticks if low - pad <= tick <= high + pad]
            axes.set_xticks(ticks)
            axes.set_xticklabels([signed(f"{tick:+g}") if tick else "0" for tick in ticks])
            axes.set_yticks([])
            axes.grid(axis="x", color=GRID, lw=0.6)
            axes.axvline(0, color=AXIS, lw=1.0, zorder=2)
            for index, change in enumerate(shown):
                axes.barh(index, float(100 * change.difference), height=0.3, color=DATA, zorder=3)
                whisker(axes, 100 * change.low, 100 * change.high, index)
            axes.set_xlabel(
                "difference in points correct by rule (the change minus the baseline)",
                fontsize=SIZES["small"] + 0.6,
                color=SECONDARY,
                labelpad=5,
            )

        sheet.plot(plot_left, y, plot_width, tall, draw)
        step = SIZES["text"] * LINE / 72
        for index, change in enumerate(shown):
            centre = y + row * (index + 0.5)
            lines = wrapped(change.name, SIZES["text"], label_width)
            for at, line in enumerate(lines):
                sheet.text(MARGIN, centre + (at - len(lines) / 2) * step, line)
            if values:
                x = plot_left + plot_width + gap
                sheet.text(
                    x, centre - 1.45 * step, f"{points(change.difference, sign=True)} points"
                )
                sheet.text(
                    x,
                    centre - 0.45 * step,
                    f"({points(change.low, sign=True)} to {points(change.high, sign=True)})",
                )
                sheet.text(
                    x,
                    centre + 0.62 * step,
                    f"{count(change.gained)} gained, {count(change.lost)} lost",
                    "small",
                    SECONDARY,
                )
        return y + tall + 0.62

    number = IN_WORDS.get(len(rows), str(len(rows)))
    first = f"All {number} changes on one scale" if len(rows) > 1 else "On one scale"
    y = panel(first if far and len(near) > 1 else "", rows, 0.56, True, y)
    if far and len(near) > 1:
        left_out = " and ".join(change.name for change in far)
        left_out += " is" if len(far) == 1 else " are"
        y = panel(
            f"The {IN_WORDS.get(len(near), str(len(near)))} smaller differences again, "
            f"drawn larger on a scale of narrower range ({left_out} off this scale)",
            near,
            0.42,
            False,
            y,
        )
    notes = [
        (
            "Gained: questions right with the change and wrong in the baseline. Lost: right in "
            "the baseline and wrong with the change. Each change is one run with that change "
            "alone, set against the same baseline run. No run combines two changes."
        ),
    ]
    if alone:
        named = [f"`{key}` (run: {CHANGES[option]})" for key, option in alone]
        listed_ = ", ".join(named[:-1]) + (" and " if len(named) > 1 else "") + named[-1]
        notes.append(
            "Each run named here holds the setting named with it, which the baseline's record "
            "does not hold and no other run drawn holds outside its own change, so that run "
            f"was held against nothing in that setting: {listed_}."
        )
    used = list(comparisons.values())
    if thinking_summary is not None:
        notes.append(limit_note(comparisons["thinking"], thinking_summary))
        used.append(thinking_summary)
    return closed(sheet, y, notes, used)


def file_named(given: str) -> str:
    """A file as a result names it, without where it is kept on one machine.

    A result holds the path as its command was given it. One inside the data folder is
    written `data/...` and says nothing of the machine. A path from the root, from a home
    folder or up out of the folder the command was run in can name a drive or a user, so
    of such a path the file's own name is given and no more.
    """
    path = PurePosixPath(given)
    plain_path = (
        not path.is_absolute()
        and ".." not in path.parts
        and not given.startswith("~")
        and "\\" not in given
        and ":" not in given
    )
    return path.as_posix() if plain_path else PureWindowsPath(given).name


def questions_measured(measured: Source) -> str:
    """Which questions a coverage file is on, in the words of its record.

    A search is measured on more than one set of questions: those an answering run asks,
    in the wording it asks them in, and others read as their own file words them. A
    figure that said only how many there were could be read as either. A sample, or a set
    with some answer keys left out, is said to be one.
    """
    on = measured.need("measured_on")
    if not isinstance(on, dict):
        raise Lacking(f"{measured.name} holds `measured_on` as {on!r}, not a record.")
    for said in ("sample", "answer_keys_left_out_from"):
        if said not in on:
            raise Lacking(
                f"{measured.name} has no `measured_on.{said}`, so it does not say whether "
                "its questions are all of a set or a part of one."
            )
    number = measured.number("measured_on", "questions_measured")
    split = str(measured.need("measured_on", "split")).replace("_", "-")
    expected = on.get("expected")
    kind = "" if expected is None else f" to {str(expected).replace('_', ' ')}"
    told = f"{count(number)} {split} questions{kind} that rest on a fact"
    if "wording_files" in on:
        each = measured.need("measured_on", "of_each_wording")
        if not isinstance(each, dict) or not each:
            raise Lacking(f"{measured.name} holds `measured_on.of_each_wording` as {each!r}.")
        if sum(measured.number("measured_on", "of_each_wording", w) for w in each) != number:
            raise Lacking(
                f"{measured.name} counts its wordings to another total than its questions."
            )
        wordings = ", ".join(f"{count(each[wording])} {wording}" for wording in each)
        told += f", each in the wording an answering run asks it in ({wordings})."
    else:
        named = measured.held.get("measured_with")
        for key in ("options", "questions"):
            named = named.get(key) if isinstance(named, dict) else None
        if isinstance(named, str) and file_named(named):
            named = file_named(named)
        else:
            # An older result names its question file by hash alone.
            begins = str(measured.need("measured_on", "questions"))[:12]
            named = f"the question file whose SHA-256 begins {begins}"
        told += (
            f", each as its own file words it ({named}) and not through the wording files "
            "of an answering run."
        )
    sample = on["sample"]
    if sample:
        if isinstance(sample, bool) or not isinstance(sample, int):
            raise Lacking(f"{measured.name} holds `measured_on.sample` as {sample!r}.")
        if sample <= number:
            told += (
                f" They are a sample drawn at random (seed {measured.need('measured_on', 'seed')})"
                ", not every such question."
            )
    if on["answer_keys_left_out_from"]:
        told += " Questions whose answer key a second question file holds were left out."
    return told


def coverage_figure(
    measured: Source, by_section: bool = False, target: float = COVERAGE_TARGET
) -> Figure:
    """Coverage of the needed facts by how many pages are kept, for keyword search."""
    depths = measured.need("measured_on", "depths")
    if (
        not isinstance(depths, list)
        or not depths
        or any(isinstance(depth, bool) or not isinstance(depth, int) for depth in depths)
        or depths != sorted(set(depths))
    ):
        raise Lacking(
            f"{measured.name} holds `measured_on.depths` as {depths!r}, not whole numbers "
            "in rising order."
        )
    if TARGET_DEPTH not in depths:
        raise Lacking(
            f"{measured.name} has no coverage for the best {TARGET_DEPTH} pages, which the "
            "target is set for."
        )
    questions = measured.number("measured_on", "questions_measured")
    if measured.number("searches", "keyword", "questions") != questions:
        raise Lacking(f"{measured.name} holds two counts of the questions keyword search was on.")
    asked = questions_measured(measured)
    whole = [measured.share("searches", "keyword", f"coverage_at_{depth}") for depth in depths]
    bounds = []
    if by_section:
        cut = ("searches", "keyword, by section")
        if measured.number(*cut, "questions") != questions:
            raise Lacking(f"{measured.name} has search by section on another count of questions.")
        bounds = [
            (
                measured.share(*cut, f"coverage_at_{depth}_from_whole_documents"),
                measured.share(*cut, f"coverage_at_{depth}"),
            )
            for depth in depths
        ]
        for depth, (low, high) in zip(depths, bounds, strict=True):
            if low > high:
                raise Lacking(
                    f"{measured.name} holds the two bounds of search by section the wrong "
                    f"way round for the best {depth}: {low!r} from whole documents alone and "
                    f"{high!r} with a section counted."
                )
    at_target = whole[depths.index(TARGET_DEPTH)]
    lowest = min([*whole, target, *(low for low, _ in bounds)])
    floor = int(lowest * 10 - 0.5) / 10

    sheet, y = opened(
        "Keyword search over whole documents: share of questions for which the pages "
        "found hold every fact the answer needs",
        f"{asked} No model answers here: the pages found are set against the facts each "
        "answer key lists.",
    )
    left, tall = MARGIN + 0.55, 3.1

    def draw(axes: Axes) -> None:
        plain(axes)
        axes.set_xscale("log")
        # Room on the left for a value that has to be written there (see below).
        axes.set_xlim(depths[0] / (1.25 if at_target <= target else 1.75), depths[-1] * 1.5)
        axes.set_ylim(100 * floor, 100.8)
        axes.set_xticks(depths)
        axes.set_xticklabels([count(depth) for depth in depths])
        axes.minorticks_off()
        steps = range(round(100 * floor), 101, 5)
        axes.set_yticks(list(steps))
        axes.set_yticklabels([f"{step}%" for step in steps])
        axes.grid(axis="y", color=GRID, lw=0.6)
        axes.axhline(100 * floor, color=AXIS, lw=0.8)
        if bounds:
            lows = [100 * low for low, _ in bounds]
            highs = [100 * high for _, high in bounds]
            # A wash with no edge, so a value printed over it can still be read.
            axes.fill_between(depths, lows, highs, color=SECONDARY, alpha=0.32, lw=0, zorder=2)
        # The target is set for one depth, so it is a mark at that depth and not a line
        # across the others, where a point above it would read as a target met. Its
        # label goes on the side away from the point it is set against.
        ends = [TARGET_DEPTH / 1.13, TARGET_DEPTH * 1.13]
        axes.plot(ends, [100 * target] * 2, color=ACCENT, lw=3, solid_capstyle="butt", zorder=3)
        axes.annotate(
            f"target, best {TARGET_DEPTH}",
            (ends[0], 100 * target),
            xytext=(0, 5 if at_target <= target else -5),
            textcoords="offset points",
            va="bottom" if at_target <= target else "top",
            fontsize=SIZES["text"],
            color=INK,
            path_effects=[withStroke(linewidth=2.6, foreground=SURFACE)],
            zorder=5,
        )
        axes.plot(depths, [100 * share for share in whole], color=DATA, lw=2, zorder=3)
        axes.plot(
            depths,
            [100 * share for share in whole],
            "o",
            color=DATA,
            ms=7.5,
            mec=SURFACE,
            mew=1.6,
            zorder=4,
        )
        # A value goes below and to the right of its point, where a rising line leaves
        # room. Where the point at the target's depth is above the target, the target's
        # mark and label are below it, so its value goes to the left.
        for depth, share in zip(depths, whole, strict=True):
            aside = depth == TARGET_DEPTH and share > target
            axes.annotate(
                percent(share),
                (depth, 100 * share),
                xytext=(-9, -4) if aside else (7, -13),
                textcoords="offset points",
                ha="right" if aside else "left",
                fontsize=SIZES["text"],
                color=INK,
                # Kept readable where it lies over the band of search by section.
                path_effects=[withStroke(linewidth=2.6, foreground=SURFACE)],
                zorder=5,
            )
        axes.set_xlabel(
            "pages kept from the top of the search (a logarithmic scale)",
            fontsize=SIZES["small"] + 0.6,
            color=SECONDARY,
            labelpad=6,
        )

    sheet.plot(left, y, WIDTH - MARGIN - left, tall, draw)
    y += tall + 0.62
    notes = [
        (
            f"The target of {percent(target, 0)} is the design's. It is set for the best "
            f"{TARGET_DEPTH} pages, which is what the agent is shown, and is marked at that "
            "depth alone: there is no target for a deeper search. The scale starts at "
            f"{percent(floor, 0)}, not at zero."
        )
    ]
    if bounds:
        low, high = bounds[depths.index(TARGET_DEPTH)]
        notes.append(
            "Grey band: search by section of the long pages. The answer key does not say "
            "which section states a fact, so it is known only between two bounds: "
            f"{percent(low)} to {percent(high)} in the best {TARGET_DEPTH}."
        )
    return closed(sheet, y, notes, [measured])


@dataclass(frozen=True)
class Check:
    """One marker set against the hand: where its figures are in a file.

    The title says who marked and what each of them saw. The person marking a verdict
    sheet does not see the answer key, and the one marking a key sheet does. The scoring
    rule and the judge model both mark against the key, so nothing in a title may read
    as the key being kept from either of them.
    """

    title: str
    source: Source
    # Each line: what it is over, and the block of the file that holds it.
    lines: list[tuple[str, tuple[str, ...]]]
    kappa: str
    pass_mark: str


def agreement_line(source: Source, block: tuple[str, ...], kappa: str) -> list[str]:
    """Rows, agreement and kappa of one block, as the cells of a table."""
    of = source.number(*block, "agreement", "of")
    if source.number(*block, "rows") != of:
        raise Lacking(f"{source.name} gives the agreement of `{'.'.join(block)}` over other rows.")
    low, high = source.interval(*block, kappa, "interval_95")
    value = source.number(*block, kappa, "kappa")
    if not low <= value <= high:
        raise Lacking(
            f"{source.name} holds a kappa outside its own interval in "
            f"`{'.'.join((*block, kappa))}`."
        )
    agree = source.number(*block, "agreement", "count")
    share = share_of(
        agree,
        of,
        source.number(*block, "agreement", "share"),
        f"`{'.'.join(block)}.agreement.share` of {source.name}",
    )
    return [
        count(of),
        f"{count(agree)} ({percent(share)})",
        f"{to_two(value)} ({to_two(low)} to {to_two(high)})",
    ]


def checks_given(rule: Source | None, key: Source | None, judge: Source | None) -> list[Check]:
    """The checks to show, in the order they were made."""
    checks = []
    both = ("on_the_same_question_answers_both_rule_on",)
    if rule:
        lines = [
            ("same question as written", ("rule_against_hand_on_the_same_question",)),
            ("all rows the rule scores", ("rule_against_hand",)),
        ]
        if judge:
            on_same = "rule_against_hand_on_the_same_question"
            if rule.need(on_same, "cohens_kappa") != judge.need(on_same, "cohens_kappa"):
                raise Lacking(
                    f"{rule.name} and {judge.name} do not hold the same figures for the "
                    "rule, so they are not of one set of verdicts."
                )
        checks.append(
            Check(
                f"Scoring rule against a person's verdicts on {count(rule.number('rows'))} "
                "replies. The person marked without the answer key in view.",
                rule,
                lines,
                "cohens_kappa",
                "pass_mark",
            )
        )
        if judge:
            checks.append(
                Check(
                    "",
                    judge,
                    [("same question, both mark", (*both, "rule_against_hand"))],
                    "cohens_kappa",
                    "",
                )
            )
    if key:
        checks.append(
            Check(
                f"Scoring rule against a person's verdicts on {count(key.number('rows'))} "
                "replies. The person marked with the answer key in view.",
                key,
                [
                    ("key fits the question asked", ("rule_against_hand_where_the_key_fits",)),
                    ("all rows", ("rule_against_hand",)),
                ],
                "cohens_kappa_resampled_by_answer_key",
                "pass_mark",
            )
        )
    if judge:
        models = judge.need("judge_made_from", "models")
        if not isinstance(models, dict) or len(models) != 1:
            raise Lacking(f"{judge.name} does not name one judge model.")
        ruled = judge.number("judge_made_from", "rows_the_judge_rules_on")
        checks.append(
            Check(
                f"Judge model {next(iter(models))} against a person's verdicts: it rules on "
                f"{count(ruled)} of the {count(judge.number('rows'))} replies. The person "
                "marked without the answer key in view; the judge is given the answer key.",
                judge,
                [
                    ("same question as written", ("judge_against_hand_on_the_same_question",)),
                    ("all answers it rules on", ("judge_against_hand",)),
                    ("same question, both mark", (*both, "judge_against_hand")),
                ],
                "cohens_kappa",
                "judge_pass_mark",
            )
        )
    return checks


def agreement_figure(
    rule: Source | None = None, key: Source | None = None, judge: Source | None = None
) -> Figure:
    """The scoring rule and the judge against verdicts marked by hand, as a table."""
    checks = checks_given(rule, key, judge)
    if not checks:
        raise Lacking("No agreement file was given, so there is no check to show.")
    sheet, y = opened(
        "The scoring rule and the judge model against verdicts marked by hand",
        "Replies of the agent marked right or wrong by a person, set beside the verdict of "
        "each marker on the same replies. First line of each check: the rows its pass mark "
        "is read on.",
    )
    # Where each column starts or, for the two columns of counts, ends. The pass mark
    # is set against the right edge.
    line_x, rows_x, agree_x, kappa_x = 0.12, 2.55, 3.6, 3.76
    right = WIDTH - MARGIN
    step = SIZES["text"] * LINE / 72
    heads = [
        (MARGIN + rows_x, "right", ["rows"]),
        (MARGIN + agree_x, "right", ["agree"]),
        (MARGIN + kappa_x, "left", ["Cohen's kappa", "(95% interval)"]),
        (right, "right", ["pass mark"]),
    ]
    for x, ha, words in heads:
        for at, word in enumerate(reversed(words)):
            sheet.text(x, y + (1 - at) * step, word, "text", SECONDARY, ha=ha)
    y += 2 * step + 0.07
    sheet.rule(MARGIN, right, y, AXIS, 0.8)

    marks: dict[tuple, list[str]] = {}
    intervals: dict[str, list[str]] = {}
    unmarked: list[str] = []
    numbered = 0
    method = ""
    for check in checks:
        source = check.source
        if check.title:
            numbered += 1
            y += 0.13
            y = sheet.paragraph(MARGIN, y, f"{numbered}. {check.title}", "text", INK, "bold")
            y += 0.03
        met = ""
        if check.pass_mark and check.pass_mark in source.held:
            mark = check.pass_mark
            if source.number(mark, "kappa") != source.number(
                *check.lines[0][1], check.kappa, "kappa"
            ):
                raise Lacking(
                    f"{source.name} reads its `{mark}` on another kappa than that of "
                    f"`{'.'.join(check.lines[0][1])}`, the first line shown."
                )
            held = source.need(mark, "met")
            if not isinstance(held, bool):
                raise Lacking(f"{source.name} holds `{mark}.met` as {held!r}, not true or false.")
            met = "met" if held else "not met"
            # A mark of two clauses (kappa and the low end of its interval) records no
            # distance between the shares; one of three does. A distance given beside a
            # mark of two decides nothing and is not shown as a clause.
            within = (
                source.number(mark, "shares_within_points")
                if "shares_within_points" in source.need(mark)
                else None
            )
            terms = (
                source.number(mark, "kappa_at_least"),
                source.number(mark, "interval_low_at_least"),
                within,
            )
            marks.setdefault(terms, []).append(str(numbered))
        elif check.pass_mark:
            met = "none recorded"
            unmarked.append(source.name)
        if check.title:
            method = str(source.need(*check.lines[0][1], check.kappa, "interval"))
            intervals.setdefault(method, []).append(str(numbered))
        for at, (over, block) in enumerate(check.lines):
            # The note under the table names one method for a check, so every line of
            # the check has to be by it.
            if str(source.need(*block, check.kappa, "interval")) != method:
                raise Lacking(
                    f"{source.name} gives the interval of `{'.'.join(block)}` by another "
                    f"method than the first line of check {numbered}, and the table names "
                    "one method for each check."
                )
            first = at == 0 and bool(check.title)
            color = INK if first else SECONDARY
            cells = agreement_line(source, block, check.kappa)
            sheet.text(MARGIN + line_x, y, over, "text", color)
            sheet.text(MARGIN + rows_x, y, cells[0], "text", color, ha="right")
            sheet.text(MARGIN + agree_x, y, cells[1], "text", color, ha="right")
            sheet.text(MARGIN + kappa_x, y, cells[2], "text", color)
            if first:
                sheet.text(right, y, met, "text", color, "bold", ha="right")
            y += step + 0.035
        if check is not checks[-1] and checks[checks.index(check) + 1].title:
            y += 0.09
            sheet.rule(MARGIN, right, y)
    y += 0.1
    sheet.rule(MARGIN, right, y, AXIS, 0.8)
    y += 0.16

    def named(numbers: list[str]) -> str:
        if len(numbers) == 1:
            return f"check {numbers[0]}"
        return f"checks {', '.join(numbers[:-1])} and {numbers[-1]}"

    notes = [
        f"Pass mark, {named(numbers)}: kappa at least {to_two(kappa)}"
        + (
            f", the low end of its interval at least {to_two(low)}, and the two shares "
            f"marked right within {within:g} points of each other."
            if within is not None
            else f" and the low end of its interval at least {to_two(low)}."
        )
        for (kappa, low, within), numbers in marks.items()
    ]
    notes += [f"{name} records no pass mark." for name in unmarked]
    notes += [
        f"Interval of kappa, {named(numbers)}: {described}."
        for described, numbers in intervals.items()
    ]
    if judge and rule:
        notes.append(
            "The judge rules on answers alone, so its lines and the rule's first two are "
            "not over the same rows. The grey third lines set each against the hand over "
            "the same-question answers both of them mark."
        )
    sources = [check.source for check in checks]
    return closed(sheet, y, notes, [s for s in (rule, key, judge) if s in sources])


def facts_shown_figure(counts: Source) -> Figure:
    """Replies marked wrong, by whether the search showed every needed fact."""
    block = "marked_wrong_by_facts_shown"
    groups = [
        ("yes", "the search showed every fact the answer needs"),
        ("no", "the search did not show every fact the answer needs"),
    ]
    rows = []
    kinds = set()
    for held, label in groups:
        low, high = counts.interval(block, held, "interval_95")
        kinds.add(str(counts.need(block, held, "interval")))
        wrong, of = counts.number(block, held, "count"), counts.number(block, held, "of")
        share = share_of(
            wrong,
            of,
            counts.number(block, held, "share"),
            f"`{block}.{held}.share` of {counts.name}",
        )
        rows.append((label, share, low, high, wrong, of))
    if len(kinds) != 1:
        raise Lacking(f"{counts.name} gives the two intervals by different methods.")
    kind = kinds.pop()
    for label, share, low, high, _, _ in rows:
        if not low <= share <= high:
            raise Lacking(f"{counts.name} holds a share outside its own interval where {label}.")
    # Every row of the sheet is in one group: the two drawn, and the questions whose
    # answer rests on no fact where the file holds them.
    verdict_rows = counts.number("verdict_rows")
    in_groups = sum(of for *_, of in rows)
    if "none needed" in counts.need(block):
        in_groups += counts.number(block, "none needed", "of")
    if in_groups != verdict_rows:
        raise Lacking(
            f"{counts.name} holds {verdict_rows!r} verdict rows, and the groups of `{block}` "
            f"come to {in_groups!r}."
        )
    sheet, y = opened(
        "Replies marked wrong by hand, by whether the search showed every fact the answer needs",
        f"{count(verdict_rows)} blind-labelled "
        f"{str(counts.need('split')).replace('_', '-')} questions, one run "
        f"({counts.need('run')}). Bar: the share marked wrong. Whisker: its {kind} 95% "
        "interval.",
    )
    label_width, value_width, gap, row = 2.2, 1.45, 0.14, 0.62
    plot_left = MARGIN + label_width + gap
    plot_width = WIDTH - MARGIN - plot_left - value_width - gap
    tall = row * len(rows)

    def draw(axes: Axes) -> None:
        plain(axes)
        axes.set_xlim(0, 100)
        axes.set_ylim(len(rows) - 0.5, -0.5)
        axes.set_xticks(range(0, 101, 25))
        axes.set_xticklabels([f"{tick}%" for tick in range(0, 101, 25)])
        axes.set_yticks([])
        axes.grid(axis="x", color=GRID, lw=0.6)
        axes.axvline(0, color=AXIS, lw=1.0, zorder=2)
        for index, (_, share, low, high, _, _) in enumerate(rows):
            axes.barh(index, float(100 * share), height=0.3, color=DATA, zorder=3)
            whisker(axes, 100 * low, 100 * high, index)
        axes.set_xlabel(
            "share of the replies marked wrong",
            fontsize=SIZES["small"] + 0.6,
            color=SECONDARY,
            labelpad=5,
        )

    sheet.plot(plot_left, y, plot_width, tall, draw)
    step = SIZES["text"] * LINE / 72
    for index, (label, share, low, high, wrong, of) in enumerate(rows):
        centre = y + row * (index + 0.5)
        lines = wrapped(label, SIZES["text"], label_width)
        for at, line in enumerate(lines):
            sheet.text(MARGIN, centre + (at - len(lines) / 2) * step, line)
        x = plot_left + plot_width + gap
        sheet.text(x, centre - 1.45 * step, f"{count(wrong)} of {count(of)}")
        sheet.text(x, centre - 0.45 * step, percent(share))
        sheet.text(
            x, centre + 0.62 * step, f"({percent(low)} to {percent(high)})", "small", SECONDARY
        )
    y += tall + 0.62
    notes = []
    if "none needed" in counts.held.get(block, {}):
        notes.append(
            "Not drawn: the questions whose answer rests on no fact, which are to decline "
            f"or hand off. {count(counts.number(block, 'none needed', 'count'))} of "
            f"{count(counts.number(block, 'none needed', 'of'))} were marked wrong."
        )
    notes.append(
        "Whether the facts were shown is worked out for the question as written, from the "
        "answer key's list of facts. These are counts of the replies read, not rates for "
        "the whole question set."
    )
    return closed(sheet, y, notes, [counts])


def memory_figure(runtime: Source) -> Figure:
    """The loaded size of the model at each context length."""
    by_context = runtime.need("by_context")
    if not isinstance(by_context, dict) or not by_context:
        raise Lacking(f"{runtime.name} holds no sizes by context length.")
    sizes = []
    models = set()
    # A whole number as it is written, so that two keys cannot be one length: "04096"
    # beside "4096" would be two bars under one label.
    not_numbers = sorted(
        context
        for context in by_context
        if not context.isascii() or not context.isdigit() or str(int(context)) != context
    )
    if not_numbers:
        raise Lacking(
            f"{runtime.name} holds sizes under a context length that is not a whole number "
            "written plainly: "
            f"{', '.join(repr(context) for context in not_numbers)}."
        )
    for context in sorted(by_context, key=int):
        loaded = runtime.need("by_context", context, "loaded")
        if not isinstance(loaded, dict) or len(loaded) != 1:
            raise Lacking(f"{runtime.name} does not hold one loaded model at {context}.")
        model = next(iter(loaded))
        models.add(model)
        sizes.append(
            (int(context), runtime.number("by_context", context, "loaded", model, "size_gb"))
        )
    if len(models) != 1:
        raise Lacking(f"{runtime.name} holds sizes of more than one model.")
    sheet, y = opened(
        f"Memory taken by {models.pop()} once loaded, by context length",
        f"The size of the loaded model as Ollama {runtime.need('ollama_version')} reports it, "
        "in gigabytes, with the context length asked for.",
    )
    left, tall = MARGIN + 0.55, 2.8

    def draw(axes: Axes) -> None:
        plain(axes)
        places = range(len(sizes))
        axes.bar(places, [size for _, size in sizes], width=0.34, color=DATA, zorder=3)
        axes.set_xlim(-0.6, len(sizes) - 0.4)
        axes.set_ylim(0, max(size for _, size in sizes) * 1.16)
        axes.set_xticks(list(places))
        axes.set_xticklabels([count(context) for context, _ in sizes])
        axes.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        axes.yaxis.set_major_formatter(lambda value, at: f"{value:g} GB")
        axes.grid(axis="y", color=GRID, lw=0.6)
        axes.axhline(0, color=AXIS, lw=1.0, zorder=2)
        for place, (_, size) in zip(places, sizes, strict=True):
            axes.annotate(
                f"{size:g} GB",
                (place, size),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=SIZES["text"],
                color=INK,
            )
        axes.set_xlabel(
            "context length in tokens", fontsize=SIZES["small"] + 0.6, color=SECONDARY, labelpad=6
        )

    sheet.plot(left, y, WIDTH - MARGIN - left, tall, draw)
    return closed(sheet, y + tall + 0.62, [], [runtime])


def png(fig: Figure) -> bytes:
    """The figure as the bytes of a PNG. The image holds no note of what made it or
    when, so the same figure is the same bytes."""
    held = io.BytesIO()
    with matplotlib.rc_context(STYLE):
        fig.savefig(held, format="png", dpi=DPI, metadata={"Software": None})
    return held.getvalue()


def drawn(figure: str, sources: dict[str, Source], by_section: bool = False) -> Figure:
    """One figure by its name, from the files given for it."""
    if figure == "changes":
        comparisons = {option: source for option, source in sources.items() if option in CHANGES}
        return changes_figure(comparisons, sources.get("thinking_summary"))
    if figure == "coverage":
        return coverage_figure(sources["coverage"], by_section)
    if figure == "agreement":
        return agreement_figure(
            sources.get("rule_verdicts"), sources.get("key_verdicts"), sources.get("judge_verdicts")
        )
    if figure == "facts-shown":
        return facts_shown_figure(sources["failure_causes"])
    return memory_figure(sources["runtime"])


def read(path: Path, with_folder: bool = False) -> tuple[Source, str]:
    """A result file, with the hash of the bytes that were read. A run's summary has the
    same file name in every run folder, so it is named with its folder."""
    if not path.is_file():
        raise Lacking(f"{path} is not there.")
    raw = path.read_bytes()
    try:
        held = json.loads(raw)
    except ValueError:
        raise Lacking(f"{path} is not a JSON file.") from None
    if not isinstance(held, dict):
        raise Lacking(f"{path} does not hold a JSON object.")
    name = f"{path.parent.name}/{path.name}" if with_folder else path.name
    return Source(name, held), hashlib.sha256(raw).hexdigest()


def write(
    out: Path,
    figures: list[str],
    given: dict[str, Path],
    at: str | None,
    by_section: bool = False,
    leave_out_if_lacking: tuple[str, ...] = (),
) -> list[str]:
    """Draw the figures and write each with its record. Returns a line for each figure.

    Every figure is drawn before any file is written, so a file that lacks a field
    leaves nothing behind.
    """
    files = {
        figure: (out / f"{FIGURES[figure][0]}.png", out / f"{FIGURES[figure][0]}.json")
        for figure in figures
    }
    there = [str(path) for pair in files.values() for path in pair if path.exists()]
    if there:
        raise SystemExit(f"Already there, and not written over: {', '.join(there)}.")
    told = []
    made = {}
    for figure in figures:
        paths = {option: given[option] for option in FIGURES[figure][1] if option in given}
        try:
            if not paths:
                options = ", ".join("--" + o.replace("_", "-") for o in FIGURES[figure][1])
                raise Lacking(f"The figure `{figure}` needs a file it was not given: {options}.")
            sources = {}
            hashes = {}
            for option, path in paths.items():
                sources[option], hashes[option] = read(path, option == "thinking_summary")
            image = png(drawn(figure, sources, by_section))
        except Lacking as lacking:
            if figure not in leave_out_if_lacking:
                raise
            told.append(f"{figure}: not drawn. {lacking}")
            continue
        record: dict[str, Any] = {
            "figure": files[figure][0].name,
            "figure_sha256": hashlib.sha256(image).hexdigest(),
            "drawn_from": {
                option: {"file": sources[option].name, "sha256": hashes[option]}
                for option in sources
            },
            "options": {},
            "drawn_at_commit": at,
            "drawn_with": {
                "python": platform.python_version(),
                "matplotlib": matplotlib.__version__,
                "freetype": ft2font.__freetype_version__,
                "numpy": importlib.metadata.version("numpy"),
                "pillow": importlib.metadata.version("pillow"),
            },
            # The same bytes have been seen on one machine only.
            "drawn_on": {"platform": platform.platform(), "machine": platform.machine()},
            "pixels": {"dots_per_inch": DPI, "width": round(WIDTH * DPI)},
        }
        if figure == "coverage":
            record["options"] = {
                "by_section": by_section,
                "target": COVERAGE_TARGET,
                "target_is_for_the_best": TARGET_DEPTH,
            }
            record["read_with"] = [
                (
                    "The target and the number of pages it is set for are the design's. They "
                    "are the only numbers on the figure that are not read from the input file."
                )
            ]
        made[figure] = (image, record)
    out.mkdir(parents=True, exist_ok=True)
    for figure, (image, record) in made.items():
        picture, beside = files[figure]
        # "x" fails on a file that has appeared since the check above.
        with picture.open("xb") as handle:
            handle.write(image)
        with beside.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(record, indent=2) + "\n")
        told.append(f"{figure}: {picture}")
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=data_path, required=True, help="the folder to write into")
    for option, name in CHANGES.items():
        parser.add_argument(
            f"--{option}", type=data_path, help=f"compare_runs.py --out, baseline against: {name}"
        )
    parser.add_argument(
        "--thinking-summary",
        type=data_path,
        help="the summary.json of the run that thinks, which the row for --thinking needs",
    )
    parser.add_argument("--coverage", type=data_path, help="compare_retrievers.py --out")
    parser.add_argument(
        "--by-section", action="store_true", help="add the bounds of search by section"
    )
    parser.add_argument("--rule-verdicts", type=data_path, help="verdict_agreement.py --out")
    parser.add_argument("--key-verdicts", type=data_path, help="key_verdict_agreement.py --out")
    parser.add_argument(
        "--judge-verdicts", type=data_path, help="verdict_agreement.py --judge --out"
    )
    parser.add_argument("--failure-causes", type=data_path, help="failure_causes.py --out")
    parser.add_argument("--runtime", type=data_path, help="the output of measure_runtime.py")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=list(FIGURES),
        help="the figures to draw (default: every one a file was given for)",
    )
    args = parser.parse_args()
    given = {
        option: getattr(args, option)
        for _, options in FIGURES.values()
        for option in options
        if getattr(args, option) is not None
    }
    figures = args.figures or [
        figure for figure, (_, options) in FIGURES.items() if any(o in given for o in options)
    ]
    if not figures:
        raise SystemExit("No input file was given, so there is nothing to draw.")
    if args.by_section and "coverage" not in figures:
        raise SystemExit("--by-section is for the coverage figure, which is not being drawn.")
    at = commit()
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This code is not at a commit with nothing changed, so the figures could not be "
            "drawn again."
        )
    # A figure asked for by name is never left out quietly.
    optional = tuple(figure for figure in OPTIONAL if not args.figures)
    for line in write(args.out, figures, given, at, args.by_section, optional):
        print(line)
    if "memory" not in figures and not args.figures:
        print(
            "memory: not drawn. No file was given for it (--runtime, the output of "
            "measure_runtime.py)."
        )


if __name__ == "__main__":
    main()
