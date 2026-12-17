"""The figures of the write-up, drawn from small made-up result files."""

import copy
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest
from matplotlib.text import Text

from chihozhwagroup.provenance import file_hash

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.fixture(scope="module")
def figures():
    spec = importlib.util.spec_from_file_location("draw_figures", SCRIPTS / "draw_figures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def said(fig) -> str:
    """Every piece of text the figure holds."""
    return "\n".join(text.get_text() for text in fig.findobj(Text))


def png_holds(image: bytes) -> tuple[int, set[str]]:
    """The width of a PNG and what it says of how it was made, read from its bytes: the
    keyword of each text chunk, and the chunk that holds a time."""
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    at, width, says = 8, 0, set()
    while at < len(image):
        length, kind = struct.unpack(">I4s", image[at : at + 8])
        body = image[at + 8 : at + 8 + length]
        if kind == b"IHDR":
            (width,) = struct.unpack(">I", body[:4])
        if kind in (b"tEXt", b"zTXt", b"iTXt"):
            says.add(body.split(b"\0", 1)[0].decode("latin-1"))
        if kind == b"tIME":
            says.add("tIME")
        at += 12 + length
    return width, says


def comparison(difference, low, high, gained, lost, correct_b, **settings) -> dict:
    """A comparison of a changed run with a baseline, on 1,001 questions."""
    return {
        "runs": {"a": "baseline-made-up", "b": "changed-made-up"},
        "run_records": {
            "a": {
                "inputs": {"questions": "hash-of-the-questions", "kb": "hash-of-the-pages"},
                "settings": {"prompt": "baseline", "retriever": "keyword", "split": "development"},
                "commits": ["made-at"],
            },
            "b": {
                "inputs": {"questions": "hash-of-the-questions", "kb": "hash-of-the-pages"},
                "settings": {
                    "prompt": "baseline",
                    "retriever": "keyword",
                    "split": "development",
                    **settings,
                },
            },
        },
        "answer_keys": {"scored_at_commit": "scored-at"},
        "groups_resampled": 640,
        "questions": 1001,
        "correct_a": 0.6,
        "correct_b": correct_b,
        "right_in_a_only": lost,
        "right_in_b_only": gained,
        "difference_b_minus_a": difference,
        "difference_95_interval": [low, high],
    }


COMPARISONS = {
    "strict": comparison(0.021, 0.0055, 0.0345, 33, 12, 0.621, prompt="strict-hand-off"),
    "reranked": comparison(0.0699, 0.05, 0.09, 110, 40, 0.6699, reranker="a-reranker"),
    "hybrid": comparison(-0.0829, -0.1, -0.066, 20, 103, 0.5171, retriever="hybrid"),
    "dense": comparison(-0.4825, -0.5075, -0.4575, 37, 520, 0.1175, retriever="dense"),
}
THINKING = comparison(0.011, -0.004, 0.026, 40, 29, 0.611, thinking=True, max_reply_tokens=2348)
# The summary of the run that thinks, as the run folder holds it.
SUMMARY = {
    "produced_by": copy.deepcopy(THINKING["run_records"]["b"]),
    "all": {
        "questions": 1040,
        "correct": 0.611,
        "stopped_at_the_output_limit": 9,
        "correct_if_stopped_at_the_output_limit_counts": 0.6184,
        "long_replies": {"count": 0, "of": 1031, "over_tokens": 300, "longest_tokens": 127},
    },
}
COVERAGE = {
    "measured_on": {
        "questions": "0123456789abcdef0123456789abcdef",
        "split": "development",
        "answer_keys_left_out_from": None,
        "sample": 0,
        "seed": 1,
        "questions_measured": 2400,
        "depths": [5, 10, 50],
    },
    "measured_with": {"options": {"questions": "data/made-up/retrieval-reworded.jsonl"}},
    "searches": {
        "keyword": {
            "questions": 2400,
            "coverage_at_5": 0.8125,
            "coverage_at_10": 0.9111,
            "coverage_at_50": 0.9733,
        },
        "keyword, by section": {
            "questions": 2400,
            "coverage_at_5": 0.8011,
            "coverage_at_5_from_whole_documents": 0.7822,
            "coverage_at_10": 0.9002,
            "coverage_at_10_from_whole_documents": 0.8899,
            "coverage_at_50": 0.9701,
            "coverage_at_50_from_whole_documents": 0.9644,
        },
    },
}


def against_hand(of, agree, kappa, low, high, by="rows") -> dict:
    """One block of an agreement file."""
    return {
        "rows": of,
        "agreement": {"count": agree, "of": of, "share": round(agree / of, 4)},
        "cohens_kappa": {
            "kappa": kappa,
            "interval_95": [low, high],
            "interval": f"bootstrap over {by}, 200 draws",
        },
    }


def pass_mark(kappa, met) -> dict:
    return {
        "kappa_at_least": 0.75,
        "interval_low_at_least": 0.55,
        "shares_within_points": 4.0,
        "kappa": kappa,
        "met": met,
    }


RULE = {
    "rows": 60,
    "pass_mark": pass_mark(0.8123, True),
    "rule_against_hand_on_the_same_question": against_hand(50, 47, 0.8123, 0.6611, 0.9544),
    "rule_against_hand": against_hand(56, 49, 0.7019, 0.5123, 0.8766),
}
KEY = {
    "rows": 44,
    "rule_against_hand_where_the_key_fits": against_hand(41, 37, 0.7755, 0.5901, 0.9312),
    "rule_against_hand": against_hand(44, 39, 0.7466, 0.5512, 0.9088),
}
for block in ("rule_against_hand_where_the_key_fits", "rule_against_hand"):
    by_key = copy.deepcopy(KEY[block]["cohens_kappa"])
    by_key["interval_95"] = [by_key["interval_95"][0] + 0.02, by_key["interval_95"][1] - 0.02]
    by_key["interval"] = "bootstrap over answer keys, 200 draws"
    KEY[block]["cohens_kappa_resampled_by_answer_key"] = by_key
JUDGE = {
    "rows": 60,
    "judge_made_from": {"models": {"a-judge:1b": "digest"}, "rows_the_judge_rules_on": 38},
    "rule_against_hand_on_the_same_question": RULE["rule_against_hand_on_the_same_question"],
    "judge_pass_mark": pass_mark(0.6034, False),
    "judge_against_hand_on_the_same_question": against_hand(33, 28, 0.6034, 0.3321, 0.8498),
    "judge_against_hand": against_hand(38, 30, 0.4977, 0.2266, 0.7401),
    "on_the_same_question_answers_both_rule_on": {
        "rule_against_hand": against_hand(31, 27, 0.6822, 0.4013, 0.9105),
        "judge_against_hand": against_hand(31, 26, 0.6209, 0.3408, 0.8632),
    },
}
CAUSES = {
    "verdict_rows": 60,
    "split": "development",
    "run": "baseline-made-up",
    "marked_wrong_by_facts_shown": {
        "yes": {"count": 9, "of": 40, "share": 0.225, "interval_95": [0.1232, 0.3755]},
        "no": {"count": 11, "of": 13, "share": 0.8462, "interval_95": [0.5777, 0.957]},
        "none needed": {"count": 2, "of": 7, "share": 0.2857, "interval_95": [0.0822, 0.6411]},
    },
}
for group in CAUSES["marked_wrong_by_facts_shown"].values():
    group["interval"] = "Wilson"
RUNTIME = {
    "ollama_version": "9.8.7",
    "by_context": {
        str(context): {"loaded": {"a-model:2b": {"size_gb": size, "context_length": context}}}
        for context, size in ((16384, 3.5), (4096, 2.25), (8192, 2.75), (32768, 5.0))
    },
}


def sources(figures, held: dict) -> dict:
    return {
        name: figures.Source(f"{name}.json", copy.deepcopy(found)) for name, found in held.items()
    }


def without(held: dict, *path: str) -> dict:
    """A copy with one field taken out."""
    less = copy.deepcopy(held)
    at = less
    for key in path[:-1]:
        at = at[key]
    del at[path[-1]]
    return less


def test_a_share_is_rounded_by_its_decimal_digits(figures):
    # As floats, 100 times 0.5075 is a little under 50.75 and would be shown as 50.7.
    assert figures.percent(0.5075) == "50.8%"
    assert figures.points(-0.5075, sign=True) == "\N{MINUS SIGN}50.8"
    assert figures.points(0.0635, sign=True) == "+6.4"
    assert figures.points(0.0, sign=True) == "0.0"
    assert figures.to_two(0.8752) == "0.88"
    assert figures.count(3400) == "3,400"
    # 30 of 38 is 78.947%. The share a file holds, 0.7895, would be shown as 79.0%.
    assert figures.percent(figures.share_of(30, 38, 0.7895, "a share")) == "78.9%"
    assert figures.percent(0.7895) == "79.0%"


def test_a_share_has_to_be_the_count_over_its_total_to_the_four_places_held(figures):
    # 20 of 97 is 0.206186, held as 0.2062. One unit out in the fourth place is another
    # share, whichever way it is out.
    assert figures.percent(figures.share_of(20, 97, 0.2062, "a share")) == "20.6%"
    for held in (0.2061, 0.2063):
        with pytest.raises(SystemExit, match=f"held as {held}, which is not 20 out of 97"):
            figures.share_of(20, 97, held, "a share")
    # Half a unit of the fourth place is as far as rounding goes.
    assert figures.share_of(1, 8, 0.125, "a share") == figures.share_of(1, 8, 0.1250, "a share")
    with pytest.raises(SystemExit, match="not a count out of a count"):
        figures.share_of(2.5, 8, 0.3125, "a share")


def test_the_changes_are_shown_with_what_their_files_hold(figures):
    fig = figures.changes_figure(sources(figures, COMPARISONS))
    text = said(fig)
    assert "+2.1 points" in text and "(+0.6 to +3.4)" in text
    assert "33 gained, 12 lost" in text
    # 37 gained and 520 lost of 1,001 is 48.25 points and a little: the four places the
    # file holds (0.4825) would round to 48.2.
    assert "\N{MINUS SIGN}48.3 points" in text and "48.2" not in text
    assert "(\N{MINUS SIGN}50.8 to \N{MINUS SIGN}45.8)" in text
    assert "37 gained, 520 lost" in text
    assert "1,001 questions scored in both runs" in text and "60.0% correct" in text
    assert "development questions" in text
    # The interval is named, as the other figures name theirs.
    joined = " ".join(text.split())
    assert "its 95% interval, a percentile bootstrap that resamples the 640 answer keys" in joined
    assert "Each change is one run with that change alone" in joined
    assert "No run combines two changes." in joined
    for name in ("strict hand-off prompt", "reranking over keyword search"):
        assert name in text
    assert "whole-document dense search" in text and "keyword fused with" in text
    assert "thinking" not in text
    assert {t.get_fontname() for t in fig.findobj(Text)} == {"DejaVu Sans"}
    assert fig.get_figwidth() * fig.dpi == 1400


def test_a_change_far_from_the_rest_gets_a_second_panel_and_no_broken_axis(figures):
    fig = figures.changes_figure(sources(figures, COMPARISONS))
    text = " ".join(said(fig).split())
    assert "All four changes on one scale" in text
    # The second panel is the same differences drawn larger: its scale covers less.
    assert "The three smaller differences again, drawn larger on a scale of narrower range" in text
    assert "wider scale" not in text
    assert "(whole-document dense search is off this scale)" in text
    # The page, and a plot for each panel. Each plot has zero in it and one unbroken scale.
    first, second = fig.axes[1:]
    assert first.get_xlim()[0] < -50.75 and first.get_xlim()[1] > 9
    assert second.get_xlim()[0] < -10 and -20 < second.get_xlim()[0] and second.get_xlim()[1] > 9
    assert len(first.patches) == 4 and len(second.patches) == 3
    assert sorted(round(bar.get_width(), 2) for bar in first.patches) == [-48.25, -8.29, 2.1, 6.99]

    near = {name: COMPARISONS[name] for name in ("strict", "reranked", "hybrid")}
    alone = figures.changes_figure(sources(figures, near))
    assert len(alone.axes) == 2 and "narrower range" not in said(alone)


def test_thinking_is_a_row_only_when_its_file_is_given_and_is_named_with_its_limit(figures):
    held = sources(figures, COMPARISONS | {"thinking": THINKING})
    summary = figures.Source("thinking-made-up/summary.json", copy.deepcopy(SUMMARY))
    fig = figures.changes_figure(held, summary)
    text = " ".join(said(fig).split())
    assert "thinking on, output limited to 2,348 tokens" in text
    assert "All five changes on one scale" in text
    assert "(\N{MINUS SIGN}0.4 to +2.6)" in text
    less = without(THINKING, "run_records", "b", "settings", "max_reply_tokens")
    with pytest.raises(SystemExit, match=r"run_records\.b\.settings\.max_reply_tokens"):
        figures.changes_figure(sources(figures, {"thinking": less}), summary)


def test_the_thinking_row_comes_with_the_questions_stopped_at_the_limit(figures):
    held = sources(figures, {"strict": COMPARISONS["strict"], "thinking": THINKING})
    summary = figures.Source("thinking-made-up/summary.json", copy.deepcopy(SUMMARY))
    text = " ".join(said(figures.changes_figure(held, summary)).split())
    assert (
        "Thinking on: 9 of the run's 1,040 questions reached the limit of 2,348 tokens on "
        "output while the model was still writing. As scored, the run is 61.1% correct by "
        "rule. With those of them that the rule scores counted right it is 61.8%, the most a "
        "higher limit could give. None of its 1,031 replies ran past the 300 tokens a run "
        "that does not think may write." in text
    )
    assert "Source: strict.json, thinking.json, thinking-made-up/summary.json" in text
    # A comparison does not hold those two figures, so the row is not drawn without them.
    with pytest.raises(SystemExit, match="The row for thinking on needs --thinking-summary"):
        figures.changes_figure(held)
    with pytest.raises(SystemExit, match="no comparison was given as --thinking"):
        figures.changes_figure(sources(figures, {"strict": COMPARISONS["strict"]}), summary)
    no_note = said(figures.changes_figure(sources(figures, {"strict": COMPARISONS["strict"]})))
    assert "Thinking on" not in no_note and "limit" not in no_note


def thinking_note(figures, **held) -> str:
    """The figure of the run that thinks alone, with its summary changed in some fields."""
    summary = copy.deepcopy(SUMMARY)
    for field, value in held.items():
        if isinstance(value, dict):
            summary["all"][field] |= value
        else:
            summary["all"][field] = value
    fig = figures.changes_figure(
        sources(figures, {"thinking": THINKING}), figures.Source("s.json", summary)
    )
    return " ".join(said(fig).split())


def test_the_thinking_row_says_how_many_replies_ran_past_what_other_runs_may_write(figures):
    # The limit on output rises with thinking, so a reply can be longer than the baseline
    # may write: a second difference from the baseline, said beside the row.
    text = thinking_note(figures, long_replies={"count": 14, "longest_tokens": 611})
    assert (
        "the most a higher limit could give. 14 of its 1,031 replies ran past the 300 tokens "
        "a run that does not think may write, so the higher limit on output changed those "
        "replies as well as letting the model think." in text
    )
    assert "None of its" not in text
    # With none, that is said too, from the same block of the summary.
    assert "None of its 1,031 replies ran past the 300 tokens" in thinking_note(figures)
    for held, message in (
        ({"count": 1032}, "1032 long replies of 1031, which is not a count out of a count"),
        ({"count": -1}, "-1 long replies of 1031"),
        ({"count": 2.5}, "2.5 long replies of 1031"),
        ({"of": 1041}, "0 long replies of 1041.*of its 1040 questions"),
    ):
        with pytest.raises(SystemExit, match=message):
            thinking_note(figures, long_replies=held)
    for field in ("count", "of", "over_tokens"):
        less = figures.Source("s.json", without(SUMMARY, "all", "long_replies", field))
        with pytest.raises(SystemExit, match=rf"s\.json has no `all\.long_replies\.{field}`"):
            figures.changes_figure(sources(figures, {"thinking": THINKING}), less)


def test_a_summary_that_does_not_agree_with_itself_stops(figures):
    with pytest.raises(SystemExit, match="5000 questions stopped.*not a count out of its 1040"):
        thinking_note(figures, stopped_at_the_output_limit=5000)
    with pytest.raises(SystemExit, match="2.5 questions stopped"):
        thinking_note(figures, stopped_at_the_output_limit=2.5)
    # None stopped, and still a higher score with the stopped ones counted right.
    with pytest.raises(SystemExit, match="holds no question stopped at the limit.*not the score"):
        thinking_note(figures, stopped_at_the_output_limit=0)
    none = thinking_note(
        figures, stopped_at_the_output_limit=0, correct_if_stopped_at_the_output_limit_counts=0.611
    )
    assert "Thinking on: 0 of the run's 1,040 questions reached the limit" in none
    with pytest.raises(SystemExit, match="as 1.7, which is not a share between 0 and 1"):
        thinking_note(figures, correct_if_stopped_at_the_output_limit_counts=1.7)


def with_records(option: str, part: str, key: str, first, second) -> dict:
    """A comparison whose two run records hold one setting, input or model each their
    own way. None leaves a record without it."""
    held = copy.deepcopy(THINKING if option == "thinking" else COMPARISONS[option])
    for run, value in (("a", first), ("b", second)):
        record = held["run_records"][run].setdefault(part, {})
        if value is None:
            record.pop(key, None)
        else:
            record[key] = value
    return held


@pytest.mark.parametrize(
    ("part", "key", "first", "second"),
    [
        ("settings", "model", "a-model:8b", "a-model:4b"),
        ("settings", "top_k", 5, 10),
        ("settings", "num_ctx", 8192, 16384),
        ("settings", "seed", 0, 7),
        ("settings", "temperature", 0.0, 0.7),
        ("settings", "split", "development", "held_out"),
        ("settings", "subset", None, "smoke"),
        ("settings", "limit", None, 100),
        ("settings", "reply_schema_sha256", "one-schema", "another"),
        ("inputs", "kb", "hash-of-the-pages", "hash-of-other-pages"),
        ("inputs", "kb_content", "hash-of-the-text", "hash-of-other-text"),
        ("inputs", "wording", "hash-of-a-wording", "hash-of-another"),
        ("inputs", "questions", "hash-of-the-questions", "hash-of-other-questions"),
        ("models", "a-model:8b", "one-digest", "another-digest"),
    ],
)
def test_a_second_run_that_differs_in_more_than_its_change_stops(figures, part, key, first, second):
    # `subset` and `limit` are held as nothing by a run of every question, and a record
    # holds them all the same: the first record is given a stand-in so that both hold it.
    first = "all" if first is None else first
    summary = figures.Source("thinking-made-up/summary.json", copy.deepcopy(SUMMARY))
    for option in ("strict", "reranked", "hybrid", "dense", "thinking"):
        held = with_records(option, part, key, first, second)
        if option == "thinking":
            summary = figures.Source("s.json", SUMMARY | {"produced_by": held["run_records"]["b"]})
        with pytest.raises(
            SystemExit,
            match=rf"{option}\.json was given as --{option}, and its second run is not the "
            rf"first with that change alone \(.*\): the two records also differ in "
            rf"{part}\.{key}\.",
        ):
            figures.changes_figure(
                sources(figures, {option: held}), summary if option == "thinking" else None
            )
        # The same on both sides is no difference, and what one record alone holds is
        # not compared: a record made earlier holds less.
        for a, b in ((first, first), (None, second), (first, None)):
            same = figures.Source(f"{option}.json", with_records(option, part, key, a, b))
            assert figures.differs_beyond(option, same) == []


def test_what_one_record_alone_holds_does_not_stop_a_row(figures):
    # As the files are: the baseline's record was made before the temperature and the
    # limit on a reply were recorded, and the record of a later run holds them.
    later = with_records("strict", "settings", "temperature", None, 0.0)
    later["run_records"]["b"]["settings"] |= {"max_reply_tokens": 300, "thinking": False}
    later["run_records"]["b"]["inputs"]["wording_2"] = "hash-of-a-second-wording"
    text = said(figures.changes_figure(sources(figures, {"strict": later})))
    assert "+2.1 points" in text
    # A part that a record does not hold at all is passed over in the same way.
    for run in ("a", "b"):
        less = copy.deepcopy(later)
        del less["run_records"][run]["inputs"]
        assert figures.differs_beyond("strict", figures.Source("strict.json", less)) == []


def test_what_a_change_is_made_of_may_differ_between_the_two_records(figures):
    summary = figures.Source("s.json", copy.deepcopy(SUMMARY))
    for option, part, key, first, second in (
        ("strict", "settings", "system_prompt_sha256", "the-baseline-text", "the-strict-text"),
        ("reranked", "settings", "rerank_depth", 0, 50),
        ("reranked", "settings", "reranker_tokens", 0, 512),
        ("reranked", "inputs", "reranker", "no-folder", "hash-of-the-folder"),
        ("thinking", "settings", "max_reply_tokens", 300, 2348),
        ("thinking", "settings", "thinking", False, True),
    ):
        held = with_records(option, part, key, first, second)
        if option == "thinking":
            summary = figures.Source("s.json", SUMMARY | {"produced_by": held["run_records"]["b"]})
        assert figures.changes_figure(
            sources(figures, {option: held}), summary if option == "thinking" else None
        )
        # The same difference under a change that is not made of it stops.
        other = "hybrid" if option != "hybrid" else "dense"
        held = with_records(other, part, key, first, second)
        if (part, key) == ("settings", "thinking"):
            continue  # named before it comes to this: a run that thinks is not --hybrid
        with pytest.raises(SystemExit, match=rf"also differ in {part}\.{key}\."):
            figures.changes_figure(sources(figures, {other: held}))
    # A run that searches by meaning has an embedding model the baseline has none of.
    embeds = with_records("dense", "models", "an-embedder", None, "its-digest")
    embeds["run_records"]["a"]["models"] = {"a-model:8b": "one-digest"}
    embeds["run_records"]["b"]["models"]["a-model:8b"] = "one-digest"
    assert figures.changes_figure(sources(figures, {"dense": embeds}))


def test_a_summary_that_is_not_of_the_run_compared_stops(figures):
    held = sources(figures, {"thinking": THINKING})
    other = copy.deepcopy(SUMMARY)
    other["produced_by"]["settings"]["max_reply_tokens"] = 4396
    with pytest.raises(SystemExit, match=r"s\.json is not the summary of the run compared"):
        figures.changes_figure(held, figures.Source("s.json", other))
    other = copy.deepcopy(SUMMARY)
    other["all"]["correct"] = 0.62
    with pytest.raises(SystemExit, match="not of the scores compared.*0.62.*0.611"):
        figures.changes_figure(held, figures.Source("s.json", other))
    other = copy.deepcopy(SUMMARY)
    other["all"]["correct_if_stopped_at_the_output_limit_counts"] = 0.6
    with pytest.raises(SystemExit, match="below the score as it stands"):
        figures.changes_figure(held, figures.Source("s.json", other))
    for path in (
        ("produced_by",),
        ("all", "stopped_at_the_output_limit"),
        ("all", "correct_if_stopped_at_the_output_limit_counts"),
        ("all", "questions"),
        ("all", "correct"),
        ("all", "long_replies"),
    ):
        less = figures.Source("s.json", without(SUMMARY, *path))
        with pytest.raises(SystemExit, match=rf"s\.json has no `{'.'.join(path)}`"):
            figures.changes_figure(held, less)


def test_a_comparison_given_as_another_change_stops(figures):
    held = sources(figures, {"strict": COMPARISONS["dense"]})
    with pytest.raises(SystemExit, match="given as --strict.*does not show that change"):
        figures.changes_figure(held)
    held = sources(figures, {"reranked": COMPARISONS["strict"]})
    with pytest.raises(SystemExit, match="given as --reranked.*it shows strict hand-off prompt"):
        figures.changes_figure(held)
    same = comparison(0.0, -0.01, 0.01, 5, 5, 0.6)
    with pytest.raises(SystemExit, match="given as --dense.*shows no change from the baseline"):
        figures.changes_figure(sources(figures, {"dense": same}))


def test_a_second_run_with_more_than_the_change_it_is_given_as_stops(figures):
    # The strict prompt and a reranker in one run: it is neither change run alone.
    both = comparison(0.021, 0.0055, 0.0345, 33, 12, 0.621, prompt="strict-hand-off", reranker="r")
    for option in ("strict", "reranked"):
        with pytest.raises(
            SystemExit,
            match=rf"given as --{option}.*does not show that change alone.*it shows strict "
            "hand-off prompt and reranking over keyword search",
        ):
            figures.changes_figure(sources(figures, {option: both}))
    thinks = comparison(-0.0829, -0.1, -0.066, 20, 103, 0.5171, retriever="hybrid", thinking=True)
    with pytest.raises(SystemExit, match="given as --hybrid.*and thinking on"):
        figures.changes_figure(sources(figures, {"hybrid": thinks}))
    # A setting the figure has no name for is not passed over as no change.
    for settings, named in (
        ({"prompt": "another"}, "prompt 'another'"),
        ({"retriever": "sparse"}, "retriever 'sparse'"),
        ({"by_section": True}, "search by section"),
    ):
        odd = comparison(0.021, 0.0055, 0.0345, 33, 12, 0.621, **settings)
        with pytest.raises(
            SystemExit, match=f"second run in strict.json shows a setting.*no name for: {named}"
        ):
            figures.changes_figure(sources(figures, {"strict": odd}))


def test_a_first_run_that_is_not_the_baseline_configuration_stops(figures):
    for settings, shown in (
        ({"retriever": "dense"}, "whole-document dense search"),
        ({"prompt": "strict-hand-off"}, "strict hand-off prompt"),
        ({"reranker": "a-reranker"}, "reranking over keyword search"),
        ({"thinking": True}, "thinking on"),
    ):
        other = copy.deepcopy(COMPARISONS["strict"])
        other["run_records"]["a"]["settings"] |= settings
        with pytest.raises(
            SystemExit,
            match=rf"first run of strict\.json is not the baseline configuration.*shows {shown}",
        ):
            figures.changes_figure(sources(figures, {"strict": other}))
    # An older record holds neither thinking nor a reranker, and one that says they are
    # off is the baseline too.
    older = copy.deepcopy(COMPARISONS["strict"])
    older["run_records"]["a"]["settings"] |= {"thinking": False, "reranker": None}
    assert figures.changes_figure(sources(figures, {"strict": older}))


def test_comparisons_scored_at_two_commits_or_with_two_records_of_the_baseline_stop(figures):
    other = copy.deepcopy(COMPARISONS)
    other["hybrid"]["answer_keys"]["scored_at_commit"] = "scored-later"
    with pytest.raises(
        SystemExit,
        match=r"do not hold one commit the scores are from \(`answer_keys\.scored_at_commit`\)"
        r".*strict\.json: 'scored-at'.*hybrid\.json: 'scored-later'",
    ):
        figures.changes_figure(sources(figures, other))
    # The same name, count and share correct, and another question file behind both runs
    # of one comparison.
    other = copy.deepcopy(COMPARISONS)
    for run in ("a", "b"):
        other["dense"]["run_records"][run]["inputs"]["questions"] = "another-hash"
    with pytest.raises(
        SystemExit,
        match=r"do not hold one record of the first run \(`run_records\.a`\)\. "
        r"dense\.json differs from strict\.json in: inputs\.",
    ):
        figures.changes_figure(sources(figures, other))
    other = copy.deepcopy(COMPARISONS)
    other["reranked"]["run_records"]["a"]["commits"] = ["made-at", "and-resumed-at"]
    with pytest.raises(SystemExit, match=r"reranked\.json differs from strict\.json in: commits"):
        figures.changes_figure(sources(figures, other))
    other = copy.deepcopy(COMPARISONS)
    other["reranked"]["groups_resampled"] = 641
    with pytest.raises(SystemExit, match="do not hold one count of answer keys resampled"):
        figures.changes_figure(sources(figures, other))


def test_comparisons_against_two_baselines_stop(figures):
    other = copy.deepcopy(COMPARISONS)
    other["hybrid"]["correct_a"] = 0.61
    with pytest.raises(SystemExit, match="not against one baseline"):
        figures.changes_figure(sources(figures, other))
    other = copy.deepcopy(COMPARISONS)
    other["dense"]["runs"]["a"] = "another-baseline"
    with pytest.raises(SystemExit, match="not against one baseline"):
        figures.changes_figure(sources(figures, other))


@pytest.mark.parametrize(
    "path",
    [
        ("difference_b_minus_a",),
        ("difference_95_interval",),
        ("right_in_a_only",),
        ("right_in_b_only",),
        ("questions",),
        ("correct_a",),
        ("groups_resampled",),
        ("answer_keys", "scored_at_commit"),
        ("run_records", "a"),
        ("run_records", "b", "settings"),
    ],
)
def test_a_comparison_without_a_field_stops_with_its_name(figures, path):
    held = sources(figures, COMPARISONS | {"strict": without(COMPARISONS["strict"], *path)})
    with pytest.raises(SystemExit, match=rf"strict\.json has no `{'.'.join(path)}`"):
        figures.changes_figure(held)


def test_a_field_that_is_empty_or_not_a_number_stops(figures):
    empty = copy.deepcopy(COMPARISONS["strict"]) | {"difference_95_interval": None}
    with pytest.raises(SystemExit, match="has no `difference_95_interval`"):
        figures.changes_figure(sources(figures, {"strict": empty}))
    one_end = copy.deepcopy(COMPARISONS["strict"]) | {"difference_95_interval": [0.01]}
    with pytest.raises(SystemExit, match="not two numbers"):
        figures.changes_figure(sources(figures, {"strict": one_end}))
    words = copy.deepcopy(COMPARISONS["strict"]) | {"right_in_a_only": "12"}
    with pytest.raises(SystemExit, match="not a number"):
        figures.changes_figure(sources(figures, {"strict": words}))
    outside = copy.deepcopy(COMPARISONS["strict"]) | {"difference_95_interval": [0.03, 0.05]}
    with pytest.raises(SystemExit, match="outside its own interval"):
        figures.changes_figure(sources(figures, {"strict": outside}))
    turned = copy.deepcopy(COMPARISONS["strict"]) | {"difference_95_interval": [0.0345, 0.0055]}
    with pytest.raises(SystemExit, match="an interval with its ends the wrong way round"):
        figures.changes_figure(sources(figures, {"strict": turned}))
    over = copy.deepcopy(COMPARISONS["strict"]) | {"correct_a": 1.6}
    with pytest.raises(SystemExit, match="`correct_a` as 1.6, which is not a share"):
        figures.changes_figure(sources(figures, {"strict": over}))
    # A difference that is not the questions gained less those lost, over the questions.
    other = copy.deepcopy(COMPARISONS["strict"]) | {"difference_b_minus_a": 0.03}
    with pytest.raises(SystemExit, match="held as 0.03, which is not 21 out of 1001"):
        figures.changes_figure(sources(figures, {"strict": other}))
    with pytest.raises(SystemExit, match="No comparison was given"):
        figures.changes_figure({})


def test_coverage_is_drawn_for_whole_documents_with_the_target(figures):
    fig = figures.coverage_figure(figures.Source("coverage.json", COVERAGE))
    text = said(fig)
    for value in ("81.2%", "91.1%", "97.3%"):
        assert value in text
    assert "target, best 5" in text
    assert "78.2%" not in text and "by section" not in text
    plot = fig.axes[1]
    line = max(plot.lines, key=lambda drawn: len(drawn.get_xdata()))
    assert list(line.get_xdata()) == [5, 10, 50]
    assert [round(y, 2) for y in line.get_ydata()] == [81.25, 91.11, 97.33]
    assert plot.get_xscale() == "log"
    # The scale does not start at zero, and the figure says where it starts.
    assert plot.get_ylim()[0] == 70 and "starts at 70%" in " ".join(text.split())


def test_the_target_is_marked_at_the_depth_it_is_set_for_and_nowhere_else(figures):
    fig = figures.coverage_figure(figures.Source("coverage.json", COVERAGE))
    plot = fig.axes[1]
    at_target = [
        drawn for drawn in plot.lines if set(drawn.get_ydata()) == {100 * figures.COVERAGE_TARGET}
    ]
    # One short mark about the best 5. The points at 10 and 50 pages are above 90%, and
    # nothing is drawn at 90% under them that they could be read against.
    assert len(at_target) == 1 and not any(drawn.is_dashed() for drawn in plot.lines)
    low, high = at_target[0].get_xdata()
    assert 4 < low < 5 < high < 6
    joined = " ".join(said(fig).split())
    assert "It is set for the best 5 pages" in joined
    assert "marked at that depth alone: there is no target for a deeper search" in joined
    # The label sits above the mark when the point is below the target, and below it
    # when the point is above, where the point's own value moves to the left.
    label = next(t for t in plot.texts if t.get_text() == "target, best 5")
    assert label.get_verticalalignment() == "bottom"
    above = copy.deepcopy(COVERAGE)
    above["searches"]["keyword"]["coverage_at_5"] = 0.9342
    over = figures.coverage_figure(figures.Source("coverage.json", above)).axes[1]
    label = next(t for t in over.texts if t.get_text() == "target, best 5")
    value = next(t for t in over.texts if t.get_text() == "93.4%")
    assert label.get_verticalalignment() == "top" and value.get_horizontalalignment() == "right"
    assert over.get_xlim()[0] < plot.get_xlim()[0]
    deeper = copy.deepcopy(COVERAGE)
    deeper["measured_on"]["depths"] = [10, 50]
    with pytest.raises(SystemExit, match="no coverage for the best 5 pages"):
        figures.coverage_figure(figures.Source("coverage.json", deeper))


def subtitle(figures, held: dict) -> str:
    return " ".join(said(figures.coverage_figure(figures.Source("coverage.json", held))).split())


def test_the_coverage_figure_says_which_questions_it_is_on(figures):
    # Read as their own file words them: the file is named, and the line cannot be read
    # of the questions an answering run asks.
    assert (
        "2,400 development questions that rest on a fact, each as its own file words it "
        "(data/made-up/retrieval-reworded.jsonl) and not through the wording files of an "
        "answering run. No model answers here" in subtitle(figures, COVERAGE)
    )
    # The file is named as the command was given it only where that says nothing of the
    # machine. Of any other path the file's own name is shown, and no folder above it.
    for given, shown in (
        ("data/made-up/retrieval-reworded.jsonl", "data/made-up/retrieval-reworded.jsonl"),
        ("questions/retrieval.jsonl", "questions/retrieval.jsonl"),
        ("/Volumes/A DRIVE/a-folder/work/questions/retrieval.jsonl", "retrieval.jsonl"),
        ("/Users/someone/code/data/questions/retrieval.jsonl", "retrieval.jsonl"),
        ("~/code/data/questions/retrieval.jsonl", "retrieval.jsonl"),
        ("../../someone/questions/retrieval.jsonl", "retrieval.jsonl"),
        ("C:\\Users\\someone\\questions\\retrieval.jsonl", "retrieval.jsonl"),
    ):
        assert figures.file_named(given) == shown
        typed = copy.deepcopy(COVERAGE)
        typed["measured_with"]["options"]["questions"] = given
        line = subtitle(figures, typed)
        assert f"each as its own file words it ({shown}) and not through" in line
        if shown != given:
            for part in ("Volumes", "A DRIVE", "Users", "someone", "~", ".."):
                assert part not in line
    # An older result holds the hash of its question file and not its name.
    older = without(COVERAGE, "measured_with")
    assert "(the question file whose SHA-256 begins 0123456789ab)" in subtitle(figures, older)
    with pytest.raises(SystemExit, match=r"coverage\.json has no `measured_on\.questions`"):
        subtitle(figures, without(older, "measured_on", "questions"))
    # As an answering run asks them, with how many in each wording.
    asked = copy.deepcopy(COVERAGE)
    asked["measured_on"] |= {
        "expected": "answer",
        "wording_files": {"wording": "a-hash"},
        "of_each_wording": {"reworded": 2250, "template": 150},
    }
    said_of = subtitle(figures, asked)
    assert (
        "2,400 development questions to answer that rest on a fact, each in the wording an "
        "answering run asks it in (2,250 reworded, 150 template). No model" in said_of
    )
    assert "own file words it" not in said_of and "retrieval-reworded" not in said_of
    asked["measured_on"]["of_each_wording"]["template"] = 149
    with pytest.raises(SystemExit, match="counts its wordings to another total"):
        subtitle(figures, asked)
    with pytest.raises(SystemExit, match=r"has no `measured_on\.of_each_wording`"):
        subtitle(figures, without(asked, "measured_on", "of_each_wording"))
    held_out = copy.deepcopy(COVERAGE)
    held_out["measured_on"]["split"] = "held_out"
    assert "2,400 held-out questions" in subtitle(figures, held_out)
    with pytest.raises(SystemExit, match=r"has no `measured_on\.split`"):
        subtitle(figures, without(COVERAGE, "measured_on", "split"))


def test_a_sample_or_a_set_with_answer_keys_left_out_is_said_to_be_one(figures):
    whole = subtitle(figures, COVERAGE)
    assert "sample" not in whole and "left out" not in whole
    sampled = copy.deepcopy(COVERAGE)
    sampled["measured_on"] |= {"sample": 2400, "seed": 7}
    assert (
        "answering run. They are a sample drawn at random (seed 7), not every such question. "
        "No model" in subtitle(figures, sampled)
    )
    # A size asked for that is more than there were to draw from left every question in.
    sampled["measured_on"]["sample"] = 5000
    assert "sample" not in subtitle(figures, sampled)
    apart = copy.deepcopy(COVERAGE)
    apart["measured_on"]["answer_keys_left_out_from"] = "hash-of-a-second-question-file"
    assert (
        "Questions whose answer key a second question file holds were left out. No model"
        in subtitle(figures, apart)
    )
    # A file that does not say either way is not taken to be the whole set.
    for said_in in ("sample", "answer_keys_left_out_from"):
        with pytest.raises(
            SystemExit, match=rf"has no `measured_on\.{said_in}`, so it does not say whether"
        ):
            subtitle(figures, without(COVERAGE, "measured_on", said_in))
    with pytest.raises(SystemExit, match=r"has no `measured_on\.seed`"):
        sampled["measured_on"]["sample"] = 600
        subtitle(figures, without(sampled, "measured_on", "seed"))


def test_the_bounds_of_search_by_section_are_drawn_only_when_asked(figures):
    fig = figures.coverage_figure(figures.Source("coverage.json", COVERAGE), by_section=True)
    text = " ".join(said(fig).split())
    assert "78.2% to 80.1% in the best 5" in text
    whole_only = without(COVERAGE, "searches", "keyword, by section")
    assert figures.coverage_figure(figures.Source("coverage.json", whole_only))
    with pytest.raises(SystemExit, match=r"has no `searches\.keyword, by section`"):
        figures.coverage_figure(figures.Source("coverage.json", whole_only), by_section=True)
    # The lower bound is what whole documents alone give, and it cannot be the higher.
    swapped = copy.deepcopy(COVERAGE)
    by_section = swapped["searches"]["keyword, by section"]
    by_section["coverage_at_10"], by_section["coverage_at_10_from_whole_documents"] = 0.8899, 0.9002
    with pytest.raises(
        SystemExit, match="bounds of search by section the wrong way round.*best 10"
    ):
        figures.coverage_figure(figures.Source("coverage.json", swapped), by_section=True)
    assert figures.coverage_figure(figures.Source("coverage.json", swapped))


def test_coverage_without_a_depth_or_the_depth_of_the_target_stops(figures):
    less = without(COVERAGE, "searches", "keyword", "coverage_at_10")
    with pytest.raises(
        SystemExit, match=r"coverage\.json has no `searches\.keyword\.coverage_at_10`"
    ):
        figures.coverage_figure(figures.Source("coverage.json", less))
    other = copy.deepcopy(COVERAGE)
    other["searches"]["keyword"]["questions"] = 2399
    with pytest.raises(SystemExit, match="two counts of the questions"):
        figures.coverage_figure(figures.Source("coverage.json", other))
    # Coverage is a share of the questions, so nothing above 1 or below 0 is drawn.
    for search, field, held in (
        ("keyword", "coverage_at_10", 1.2),
        ("keyword", "coverage_at_5", -0.1),
        ("keyword, by section", "coverage_at_50", 1.2),
        ("keyword, by section", "coverage_at_5_from_whole_documents", -0.2),
    ):
        off = copy.deepcopy(COVERAGE)
        off["searches"][search][field] = held
        with pytest.raises(
            SystemExit,
            match=rf"`searches\.{search}\.{field}` as {held}, which is not a share between 0",
        ):
            figures.coverage_figure(figures.Source("coverage.json", off), by_section=True)


def test_the_table_gives_each_check_as_its_file_holds_it(figures):
    held = sources(figures, {"rule": RULE, "key": KEY, "judge": JUDGE})
    fig = figures.agreement_figure(held["rule"], held["key"], held["judge"])
    text = said(fig)
    lines = text.splitlines()
    # The rule on the rows its pass mark is read on, then on every row.
    for cell in (
        "50",
        "47 (94.0%)",
        "0.81 (0.66 to 0.95)",
        "56",
        "49 (87.5%)",
        "0.70 (0.51 to 0.88)",
    ):
        assert cell in lines
    # The sample marked with the key in view: the interval from resampling answer keys.
    for cell in (
        "41",
        "37 (90.2%)",
        "0.78 (0.61 to 0.91)",
        "44",
        "39 (88.6%)",
        "0.75 (0.57 to 0.89)",
    ):
        assert cell in lines
    assert "0.78 (0.59 to 0.93)" not in lines
    # The judge, and each marker over the answers both of them mark.
    for cell in (
        "33",
        "28 (84.8%)",
        "0.60 (0.33 to 0.85)",
        "38",
        "30 (78.9%)",
        "0.50 (0.23 to 0.74)",
    ):
        assert cell in lines
    for cell in ("27 (87.1%)", "0.68 (0.40 to 0.91)", "26 (83.9%)", "0.62 (0.34 to 0.86)"):
        assert cell in lines
    assert lines.count("31") == 2
    # Those two lines are over rows that ask the same question as written, and say so.
    assert lines.count("same question, both mark") == 2
    assert not [line for line in lines if "also marks" in line or "also scores" in line]
    assert [line for line in lines if line in ("met", "not met", "none recorded")] == [
        "met",
        "none recorded",
        "not met",
    ]
    joined = " ".join(text.split())
    # Each heading says who marked and what they saw. The judge marks against the key,
    # so no heading may be read as the key being kept from it.
    assert (
        "1. Scoring rule against a person's verdicts on 60 replies. The person marked "
        "without the answer key in view." in joined
    )
    assert (
        "2. Scoring rule against a person's verdicts on 44 replies. The person marked with "
        "the answer key in view." in joined
    )
    assert (
        "3. Judge model a-judge:1b against a person's verdicts: it rules on 38 of the 60 "
        "replies. The person marked without the answer key in view; the judge is given the "
        "answer key." in joined
    )
    assert "not shown" not in joined
    assert "Pass mark, checks 1 and 3: kappa at least 0.75" in joined
    assert "interval at least 0.55" in joined and "within 4 points" in joined
    assert "key.json records no pass mark" in joined
    assert "Interval of kappa, checks 1 and 3: bootstrap over rows, 200 draws." in joined
    assert "Interval of kappa, check 2: bootstrap over answer keys, 200 draws." in joined
    assert (
        "The grey third lines set each against the hand over the same-question answers both "
        "of them mark." in joined
    )


def test_three_checks_with_one_pass_mark_are_named_with_commas(figures):
    marked = copy.deepcopy(KEY) | {"pass_mark": pass_mark(0.7755, True)}
    held = sources(figures, {"rule": RULE, "key": marked, "judge": JUDGE})
    fig = figures.agreement_figure(held["rule"], held["key"], held["judge"])
    joined = " ".join(said(fig).split())
    assert "Pass mark, checks 1, 2 and 3: kappa at least 0.75" in joined
    assert "1 and 2 and 3" not in joined and "records no pass mark" not in joined
    assert "Interval of kappa, checks 1 and 3: bootstrap over rows, 200 draws." in joined
    # With the same method for every check, the interval is named for all three.
    by_rows = copy.deepcopy(marked)
    for block in ("rule_against_hand_where_the_key_fits", "rule_against_hand"):
        by_rows[block]["cohens_kappa_resampled_by_answer_key"]["interval"] = (
            "bootstrap over rows, 200 draws"
        )
    fig = figures.agreement_figure(held["rule"], figures.Source("key.json", by_rows), held["judge"])
    assert "Interval of kappa, checks 1, 2 and 3: bootstrap over rows" in " ".join(
        said(fig).split()
    )


def test_a_pass_mark_of_two_clauses_is_named_with_two(figures):
    # The key-verdict file records kappa and the low end of its interval, and gives the
    # points between the shares beside the mark, where they decide nothing.
    two = {
        "kappa_at_least": 0.75,
        "interval_low_at_least": 0.55,
        "kappa": 0.7755,
        "met": True,
        "beside_the_mark": {"points_apart": 3.2, "note": "decides nothing"},
    }
    marked = copy.deepcopy(KEY) | {"pass_mark": two}
    held = sources(figures, {"rule": RULE, "key": marked, "judge": JUDGE})
    fig = figures.agreement_figure(held["rule"], held["key"], held["judge"])
    joined = " ".join(said(fig).split())
    assert (
        "Pass mark, check 2: kappa at least 0.75 and the low end of its interval at least "
        "0.55." in joined
    )
    # The rule's file, with three clauses, keeps its own note.
    assert "within 4 points" in joined and "Pass mark, checks 1 and 3:" in joined
    assert "3.2" not in joined
    only_key = " ".join(said(figures.agreement_figure(key=held["key"])).split())
    assert "within" not in only_key and "met" in only_key
    # A third clause recorded as something other than a number still stops.
    odd = copy.deepcopy(marked)
    odd["pass_mark"]["shares_within_points"] = "five"
    with pytest.raises(SystemExit, match="not a number"):
        figures.agreement_figure(key=figures.Source("key.json", odd))


def test_the_table_is_drawn_from_the_files_given_alone(figures):
    held = sources(figures, {"rule": RULE, "key": KEY, "judge": JUDGE})
    only_rule = said(figures.agreement_figure(rule=held["rule"]))
    assert "0.81 (0.66 to 0.95)" in only_rule and "met" in only_rule.splitlines()
    assert "both mark" not in only_rule and "none recorded" not in only_rule
    assert "checks" not in only_rule and "Pass mark, check 1:" in " ".join(only_rule.split())
    only_key = said(figures.agreement_figure(key=held["key"]))
    assert "none recorded" in only_key and "0.78 (0.61 to 0.91)" in only_key
    with pytest.raises(SystemExit, match="No agreement file was given"):
        figures.agreement_figure()


def test_an_agreement_file_without_a_field_stops_with_its_name(figures):
    held = sources(figures, {"rule": RULE, "key": KEY, "judge": JUDGE})
    for name, path in (
        ("rule", ("rule_against_hand_on_the_same_question", "agreement", "of")),
        ("rule", ("rule_against_hand", "cohens_kappa", "interval_95")),
        ("rule", ("rule_against_hand", "agreement", "count")),
        ("rule", ("pass_mark", "met")),
        ("key", ("rule_against_hand_where_the_key_fits", "cohens_kappa_resampled_by_answer_key")),
        ("judge", ("judge_against_hand_on_the_same_question",)),
        ("judge", ("on_the_same_question_answers_both_rule_on",)),
        ("judge", ("judge_made_from", "rows_the_judge_rules_on")),
    ):
        less = held | {name: figures.Source(f"{name}.json", without(held[name].held, *path))}
        with pytest.raises(SystemExit, match=rf"{name}\.json has no `{'.'.join(path)}`"):
            figures.agreement_figure(less["rule"], less["key"], less["judge"])


def test_files_that_do_not_belong_together_stop_the_table(figures):
    held = sources(figures, {"rule": RULE, "key": KEY, "judge": JUDGE})
    other = copy.deepcopy(JUDGE)
    other["rule_against_hand_on_the_same_question"] = against_hand(50, 46, 0.7811, 0.61, 0.93)
    with pytest.raises(SystemExit, match="not of one set of verdicts"):
        figures.agreement_figure(held["rule"], None, figures.Source("judge.json", other))
    # A pass mark read on another figure than the line it is shown beside.
    moved = copy.deepcopy(RULE)
    moved["pass_mark"]["kappa"] = 0.7019
    with pytest.raises(SystemExit, match="reads its `pass_mark` on another kappa"):
        figures.agreement_figure(rule=figures.Source("rule.json", moved))
    wrong_share = copy.deepcopy(RULE)
    wrong_share["rule_against_hand"]["agreement"]["share"] = 0.9
    with pytest.raises(SystemExit, match="held as 0.9, which is not 49 out of 56"):
        figures.agreement_figure(rule=figures.Source("rule.json", wrong_share))
    unsure = copy.deepcopy(RULE)
    unsure["pass_mark"]["met"] = "yes"
    with pytest.raises(SystemExit, match="not true or false"):
        figures.agreement_figure(rule=figures.Source("rule.json", unsure))


def test_a_kappa_that_does_not_sit_in_its_own_interval_stops(figures):
    turned = copy.deepcopy(RULE)
    turned["rule_against_hand"]["cohens_kappa"]["interval_95"] = [0.8766, 0.5123]
    with pytest.raises(
        SystemExit,
        match=r"rule\.json holds `rule_against_hand\.cohens_kappa\.interval_95` as "
        r"\[0\.8766, 0\.5123\], an interval with its ends the wrong way round",
    ):
        figures.agreement_figure(rule=figures.Source("rule.json", turned))
    outside = copy.deepcopy(RULE)
    outside["rule_against_hand"]["cohens_kappa"]["interval_95"] = [0.7123, 0.8766]
    with pytest.raises(
        SystemExit,
        match=r"rule\.json holds a kappa outside its own interval in "
        r"`rule_against_hand\.cohens_kappa`",
    ):
        figures.agreement_figure(rule=figures.Source("rule.json", outside))
    by_key = copy.deepcopy(KEY)
    by_key["rule_against_hand"]["cohens_kappa_resampled_by_answer_key"]["kappa"] = 0.95
    with pytest.raises(SystemExit, match="kappa outside its own interval"):
        figures.agreement_figure(key=figures.Source("key.json", by_key))


def test_a_check_whose_lines_have_intervals_by_two_methods_stops(figures):
    held = sources(figures, {"rule": RULE, "key": KEY, "judge": JUDGE})
    # The note under the table names one method for each check.
    mixed = copy.deepcopy(RULE)
    mixed["rule_against_hand"]["cohens_kappa"]["interval"] = "another method"
    with pytest.raises(
        SystemExit,
        match=r"rule\.json gives the interval of `rule_against_hand` by another method than "
        "the first line of check 1",
    ):
        figures.agreement_figure(rule=figures.Source("rule.json", mixed))
    # The rule's third line is read from the judge's file, and belongs to check 1.
    mixed = copy.deepcopy(JUDGE)
    both = mixed["on_the_same_question_answers_both_rule_on"]
    both["rule_against_hand"]["cohens_kappa"]["interval"] = "another method"
    with pytest.raises(SystemExit, match=r"judge\.json gives the interval.*line of check 1"):
        figures.agreement_figure(held["rule"], held["key"], figures.Source("judge.json", mixed))
    both["rule_against_hand"]["cohens_kappa"]["interval"] = "bootstrap over rows, 200 draws"
    both["judge_against_hand"]["cohens_kappa"]["interval"] = "another method"
    with pytest.raises(SystemExit, match=r"judge\.json gives the interval.*line of check 3"):
        figures.agreement_figure(held["rule"], held["key"], figures.Source("judge.json", mixed))
    mixed = copy.deepcopy(KEY)
    mixed["rule_against_hand"]["cohens_kappa_resampled_by_answer_key"]["interval"] = "another"
    with pytest.raises(SystemExit, match=r"key\.json gives the interval.*line of check 1"):
        figures.agreement_figure(key=figures.Source("key.json", mixed))


def test_marked_wrong_is_drawn_by_whether_the_facts_were_shown(figures):
    fig = figures.facts_shown_figure(figures.Source("causes.json", CAUSES))
    text = said(fig)
    lines = text.splitlines()
    for cell in ("9 of 40", "22.5%", "(12.3% to 37.6%)", "11 of 13", "84.6%", "(57.8% to 95.7%)"):
        assert cell in lines
    joined = " ".join(text.split())
    assert "60 blind-labelled development questions" in joined
    assert "its Wilson 95% interval" in joined and "baseline-made-up" in joined
    assert "2 of 7 were marked wrong" in joined
    plot = fig.axes[1]
    assert [round(bar.get_width(), 2) for bar in plot.patches] == [22.5, 84.62]
    assert plot.get_xlim() == (0, 100)
    # Without the group that rests on no fact, the two drawn are every row of the sheet.
    two_groups = without(CAUSES, "marked_wrong_by_facts_shown", "none needed")
    two = said(
        figures.facts_shown_figure(figures.Source("c.json", two_groups | {"verdict_rows": 53}))
    )
    assert "Not drawn" not in two and "9 of 40" in two and "53 blind-labelled" in two


def test_groups_that_do_not_come_to_the_rows_of_the_sheet_stop(figures):
    other = copy.deepcopy(CAUSES) | {"verdict_rows": 999}
    with pytest.raises(
        SystemExit,
        match="causes.json holds 999 verdict rows, and the groups of "
        "`marked_wrong_by_facts_shown` come to 60",
    ):
        figures.facts_shown_figure(figures.Source("causes.json", other))
    two_groups = without(CAUSES, "marked_wrong_by_facts_shown", "none needed")
    with pytest.raises(SystemExit, match="holds 60 verdict rows.*come to 53"):
        figures.facts_shown_figure(figures.Source("causes.json", two_groups))
    turned = copy.deepcopy(CAUSES)
    turned["marked_wrong_by_facts_shown"]["no"]["interval_95"] = [0.957, 0.5777]
    with pytest.raises(SystemExit, match="an interval with its ends the wrong way round"):
        figures.facts_shown_figure(figures.Source("causes.json", turned))
    outside = copy.deepcopy(CAUSES)
    outside["marked_wrong_by_facts_shown"]["yes"]["interval_95"] = [0.3, 0.4]
    with pytest.raises(SystemExit, match="a share outside its own interval where the search"):
        figures.facts_shown_figure(figures.Source("causes.json", outside))


def test_counts_without_a_field_stop_with_its_name(figures):
    for path in (
        ("marked_wrong_by_facts_shown",),
        ("marked_wrong_by_facts_shown", "no"),
        ("marked_wrong_by_facts_shown", "yes", "interval_95"),
        ("marked_wrong_by_facts_shown", "yes", "interval"),
        ("verdict_rows",),
    ):
        less = figures.Source("causes.json", without(CAUSES, *path))
        with pytest.raises(SystemExit, match=rf"causes\.json has no `{'.'.join(path)}`"):
            figures.facts_shown_figure(less)
    wrong_share = copy.deepcopy(CAUSES)
    wrong_share["marked_wrong_by_facts_shown"]["yes"]["share"] = 0.3
    with pytest.raises(SystemExit, match="held as 0.3, which is not 9 out of 40"):
        figures.facts_shown_figure(figures.Source("causes.json", wrong_share))
    mixed = copy.deepcopy(CAUSES)
    mixed["marked_wrong_by_facts_shown"]["no"]["interval"] = "another"
    with pytest.raises(SystemExit, match="different methods"):
        figures.facts_shown_figure(figures.Source("causes.json", mixed))


def test_memory_is_drawn_by_context_length_in_rising_order(figures):
    fig = figures.memory_figure(figures.Source("runtime.json", RUNTIME))
    text = said(fig)
    for cell in ("2.25 GB", "2.75 GB", "3.5 GB", "5 GB"):
        assert cell in text.splitlines()
    assert "a-model:2b" in text and "Ollama 9.8.7" in " ".join(text.split())
    plot = fig.axes[1]
    assert [bar.get_height() for bar in plot.patches] == [2.25, 2.75, 3.5, 5.0]
    assert plot.get_ylim()[0] == 0
    with pytest.raises(SystemExit, match="runtime.json has no `by_context`"):
        figures.memory_figure(figures.Source("runtime.json", without(RUNTIME, "by_context")))
    less = without(RUNTIME, "by_context", "8192", "loaded", "a-model:2b", "size_gb")
    with pytest.raises(SystemExit, match=r"has no `by_context\.8192\.loaded\.a-model:2b\.size_gb`"):
        figures.memory_figure(figures.Source("runtime.json", less))
    # A context length that is not a number is said to be one, not left to fail in sorting.
    named = copy.deepcopy(RUNTIME)
    named["by_context"]["default"] = named["by_context"].pop("4096")
    with pytest.raises(
        SystemExit, match=r"runtime\.json holds sizes under a context length.*: 'default'\."
    ):
        figures.memory_figure(figures.Source("runtime.json", named))
    # One length written two ways would be two bars under one label.
    twice = copy.deepcopy(RUNTIME)
    twice["by_context"]["04096"] = copy.deepcopy(twice["by_context"]["4096"])
    with pytest.raises(
        SystemExit, match=r"context length that is not a whole number written plainly: '04096'\."
    ):
        figures.memory_figure(figures.Source("runtime.json", twice))


@pytest.fixture
def given(tmp_path) -> dict[str, Path]:
    """Every input as a file, by the option it is given under."""
    held = COMPARISONS | {
        "thinking": THINKING,
        "coverage": COVERAGE,
        "rule_verdicts": RULE,
        "key_verdicts": KEY,
        "judge_verdicts": JUDGE,
        "failure_causes": CAUSES,
        "runtime": RUNTIME,
    }
    folder = tmp_path / "results"
    folder.mkdir()
    paths = {}
    for name, found in held.items():
        paths[name] = folder / f"{name}-made-up.json"
        paths[name].write_text(json.dumps(found, indent=2), encoding="utf-8")
    # A run's summary is in the run's own folder, under the name every summary has.
    paths["thinking_summary"] = folder / "thinking-made-up" / "summary.json"
    paths["thinking_summary"].parent.mkdir()
    paths["thinking_summary"].write_text(json.dumps(SUMMARY, indent=2), encoding="utf-8")
    return paths


def test_each_figure_is_written_with_a_record_of_what_it_was_drawn_from(figures, given, tmp_path):
    out = tmp_path / "figures"
    told = figures.write(out, list(figures.FIGURES), given, "abc")
    assert len(told) == 5
    assert sorted(path.name for path in out.iterdir()) == sorted(
        f"{name}.{kind}" for name, _ in figures.FIGURES.values() for kind in ("json", "png")
    )
    for figure, (name, options) in figures.FIGURES.items():
        record = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        picture = out / f"{name}.png"
        assert record["figure"] == picture.name
        assert record["figure_sha256"] == hashlib.sha256(picture.read_bytes()).hexdigest()
        assert record["drawn_at_commit"] == "abc"
        assert record["drawn_from"] == {
            option: {
                "file": (
                    "thinking-made-up/summary.json"
                    if option == "thinking_summary"
                    else given[option].name
                ),
                "sha256": file_hash(given[option]),
            }
            for option in options
        }, figure
        assert set(record["drawn_with"]) == {"python", "matplotlib", "freetype", "numpy", "pillow"}
        # The machine is named, since the same bytes are known for one machine only.
        assert set(record["drawn_on"]) == {"platform", "machine"}
        assert all(isinstance(said_of, str) and said_of for said_of in record["drawn_on"].values())
        # 1,400 pixels wide, and nothing in the file says what made it or when.
        assert png_holds(picture.read_bytes()) == (1400, set())
    coverage = json.loads((out / "coverage-by-depth.json").read_text(encoding="utf-8"))
    assert coverage["options"] == {"by_section": False, "target": 0.9, "target_is_for_the_best": 5}
    assert "not read from the input file" in coverage["read_with"][0]


def test_the_same_inputs_give_the_same_bytes(figures, given, tmp_path):
    figures.write(tmp_path / "first", list(figures.FIGURES), given, "abc", by_section=True)
    figures.write(tmp_path / "second", list(figures.FIGURES), given, "abc", by_section=True)
    for first in sorted((tmp_path / "first").iterdir()):
        assert first.read_bytes() == (tmp_path / "second" / first.name).read_bytes(), first.name
    # And a figure drawn twice in one go is the same image both times.
    source = figures.Source("coverage.json", COVERAGE)
    assert figures.png(figures.coverage_figure(source)) == figures.png(
        figures.coverage_figure(source)
    )
    by_section = figures.png(figures.coverage_figure(source, by_section=True))
    assert by_section != figures.png(figures.coverage_figure(source))
    assert png_holds(by_section) == (1400, set())


def test_nothing_is_written_over(figures, given, tmp_path):
    out = tmp_path / "figures"
    figures.write(out, ["coverage"], given, "abc")
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(SystemExit, match="not written over.*coverage-by-depth.png"):
        figures.write(out, ["coverage", "memory"], given, "abc")
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before
    # The record alone is enough to stop it: a figure and its record go together.
    (out / "coverage-by-depth.png").unlink()
    with pytest.raises(SystemExit, match="not written over.*coverage-by-depth.json"):
        figures.write(out, ["coverage"], given, "abc")
    assert not (out / "coverage-by-depth.png").exists()


def test_a_file_that_lacks_a_field_leaves_nothing_written(figures, given, tmp_path):
    given["failure_causes"].write_text(
        json.dumps(without(CAUSES, "marked_wrong_by_facts_shown", "no", "count")), encoding="utf-8"
    )
    out = tmp_path / "figures"
    with pytest.raises(SystemExit, match=r"has no `marked_wrong_by_facts_shown\.no\.count`"):
        figures.write(out, list(figures.FIGURES), given, "abc")
    assert not out.exists()
    given["coverage"].write_text("not json", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not a JSON file"):
        figures.write(out, ["coverage"], given, "abc")
    with pytest.raises(SystemExit, match="is not there"):
        figures.write(out, ["coverage"], given | {"coverage": tmp_path / "none.json"}, "abc")
    assert not out.exists()


def run(figures, monkeypatch, capsys, command: list[str], at: str | None = "abc") -> list[str]:
    monkeypatch.setattr(figures, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", ["draw_figures.py", *command])
    figures.main()
    return capsys.readouterr().out.splitlines()


def stops(figures, monkeypatch, command: list[str], message: str, at: str | None = "abc") -> None:
    monkeypatch.setattr(figures, "commit", lambda: at)
    monkeypatch.setattr(sys, "argv", ["draw_figures.py", *command])
    with pytest.raises(SystemExit, match=message):
        figures.main()


def test_the_command_draws_every_figure_a_file_was_given_for(
    figures, given, tmp_path, monkeypatch, capsys
):
    out = tmp_path / "figures"
    command = ["--out", str(out), "--strict", str(given["strict"]), "--dense", str(given["dense"])]
    command += ["--key-verdicts", str(given["key_verdicts"])]
    printed = run(figures, monkeypatch, capsys, command)
    # The memory figure has no file here, and a line says that it was not drawn and why.
    assert [line.split(":")[0] for line in printed] == ["changes", "agreement", "memory"]
    assert printed[-1].startswith("memory: not drawn. No file was given for it (--runtime")
    assert sorted(path.stem for path in out.glob("*.png")) == [
        "agreement-with-hand-verdicts",
        "changes-against-the-baseline",
    ]
    record = json.loads((out / "changes-against-the-baseline.json").read_text(encoding="utf-8"))
    assert list(record["drawn_from"]) == ["strict", "dense"]
    assert record["drawn_at_commit"] == "abc"


def test_the_command_draws_only_the_figures_named(figures, given, tmp_path, monkeypatch, capsys):
    out = tmp_path / "figures"
    every = [
        part for name, path in given.items() for part in (f"--{name.replace('_', '-')}", str(path))
    ]
    printed = run(
        figures,
        monkeypatch,
        capsys,
        ["--out", str(out), *every, "--figures", "coverage", "--by-section"],
    )
    # Figures named one by one: the memory figure was not asked for, so nothing is said of it.
    assert len(printed) == 1 and [path.name for path in out.glob("*.png")] == [
        "coverage-by-depth.png"
    ]
    record = json.loads((out / "coverage-by-depth.json").read_text(encoding="utf-8"))
    assert record["options"]["by_section"] is True
    stops(figures, monkeypatch, ["--out", str(out), *every], "not written over")
    stops(
        figures,
        monkeypatch,
        ["--out", str(tmp_path / "b"), "--figures", "coverage"],
        "needs a file",
    )
    stops(
        figures,
        monkeypatch,
        ["--out", str(tmp_path / "b"), "--strict", str(given["strict"]), "--by-section"],
        "--by-section is for the coverage figure",
    )
    stops(figures, monkeypatch, ["--out", str(tmp_path / "b")], "nothing to draw")
    assert not (tmp_path / "b").exists()


def test_the_command_takes_the_summary_of_the_run_that_thinks(
    figures, given, tmp_path, monkeypatch, capsys
):
    thinking = ["--strict", str(given["strict"]), "--thinking", str(given["thinking"])]
    stops(
        figures,
        monkeypatch,
        ["--out", str(tmp_path / "a"), *thinking],
        "The row for thinking on needs --thinking-summary",
    )
    stops(
        figures,
        monkeypatch,
        ["--out", str(tmp_path / "a"), *thinking[:2], "--thinking-summary", str(given["strict"])],
        "no comparison was given as --thinking",
    )
    assert not (tmp_path / "a").exists()
    out = tmp_path / "b"
    summary = ["--thinking-summary", str(given["thinking_summary"])]
    run(figures, monkeypatch, capsys, ["--out", str(out), *thinking, *summary])
    record = json.loads((out / "changes-against-the-baseline.json").read_text(encoding="utf-8"))
    assert list(record["drawn_from"]) == ["strict", "thinking", "thinking_summary"]
    assert record["drawn_from"]["thinking_summary"] == {
        "file": "thinking-made-up/summary.json",
        "sha256": file_hash(given["thinking_summary"]),
    }
    # The thinking comparison is no reason to stop a figure it is not part of.
    printed = run(
        figures,
        monkeypatch,
        capsys,
        ["--out", str(tmp_path / "c"), *thinking, "--coverage", str(given["coverage"])]
        + ["--figures", "coverage"],
    )
    assert len(printed) == 1 and printed[0].startswith("coverage:")


def test_the_command_draws_only_from_a_commit_with_nothing_changed(
    figures, given, tmp_path, monkeypatch
):
    command = ["--out", str(tmp_path / "figures"), "--coverage", str(given["coverage"])]
    for at in (None, "abc-changed"):
        stops(figures, monkeypatch, command, "not at a commit with nothing changed", at=at)
    assert not (tmp_path / "figures").exists()


def test_the_memory_figure_is_left_out_with_a_reason_unless_it_was_named(
    figures, given, tmp_path, monkeypatch, capsys
):
    given["runtime"].write_text(json.dumps(without(RUNTIME, "by_context")), encoding="utf-8")
    inputs = ["--coverage", str(given["coverage"]), "--runtime", str(given["runtime"])]
    printed = run(figures, monkeypatch, capsys, ["--out", str(tmp_path / "a"), *inputs])
    assert printed[0].startswith("memory: not drawn.") and "has no `by_context`" in printed[0]
    assert [path.name for path in (tmp_path / "a").glob("*.png")] == ["coverage-by-depth.png"]
    missing = ["--coverage", str(given["coverage"]), "--runtime", str(tmp_path / "none.json")]
    printed = run(figures, monkeypatch, capsys, ["--out", str(tmp_path / "b"), *missing])
    assert printed[0].startswith("memory: not drawn.") and "is not there" in printed[0]
    stops(
        figures,
        monkeypatch,
        ["--out", str(tmp_path / "c"), *inputs, "--figures", "memory"],
        "has no `by_context`",
    )
    # Another figure's file is never passed over in this way.
    given["coverage"].write_text("{}", encoding="utf-8")
    stops(figures, monkeypatch, ["--out", str(tmp_path / "d"), *inputs], r"has no `measured_on`")
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()


@pytest.mark.parametrize(
    ("key", "first", "second"),
    [
        ("python", "3.14.10", "3.14.11"),
        ("ollama", "0.21.0", "0.22.0"),
        ("quantisation", {"a-model:8b": "Q4_K_M"}, {"a-model:8b": "Q8_0"}),
    ],
)
def test_a_second_run_made_in_another_environment_stops(figures, key, first, second):
    held = copy.deepcopy(COMPARISONS["reranked"])
    held["run_records"]["a"]["environments"] = [{key: first, "packages": {"numpy": "2.5.5"}}]
    held["run_records"]["b"]["environments"] = [
        {key: second, "packages": {"numpy": "2.5.5", "onnxruntime": "1.32.0"}}
    ]
    with pytest.raises(SystemExit, match=rf"also differ in environments\.{key}"):
        figures.changes_figure(sources(figures, {"reranked": held}))
    # The same environment, with packages only the reranked run needs, is no difference,
    # and nor is a model's quantisation that only one record holds.
    held["run_records"]["b"]["environments"][0][key] = first
    held["run_records"]["b"]["environments"].append({"quantisation": {"a-reranker": "f32"}})
    assert figures.differs_beyond("reranked", figures.Source("r.json", held)) == []


def test_second_runs_that_differ_where_the_baseline_holds_nothing_stop(figures):
    # As the files are: the baseline's record holds no temperature, limit on a reply or
    # schema, and every second run does.
    later = {"temperature": 0.0, "max_reply_tokens": 300, "reply_schema_sha256": "one-schema"}
    held = {}
    for option, found in COMPARISONS.items():
        held[option] = copy.deepcopy(found)
        held[option]["run_records"]["b"]["settings"] |= later
    text = said(figures.changes_figure(sources(figures, held)))
    assert "held against nothing" not in text
    for key, other in (
        ("temperature", 0.7),
        ("max_reply_tokens", 4096),
        ("reply_schema_sha256", "x"),
    ):
        apart = copy.deepcopy(held)
        apart["hybrid"]["run_records"]["b"]["settings"][key] = other
        with pytest.raises(
            SystemExit, match=rf"differ in a setting the baseline's record does not hold.*{key}"
        ):
            figures.changes_figure(sources(figures, apart))
    # What a change is made of may differ: the strict run's prompt text, the thinking
    # run's limit on output.
    held["strict"]["run_records"]["b"]["settings"]["system_prompt_sha256"] = "strict-text"
    for option, found in held.items():
        if option != "strict":
            found["run_records"]["b"]["settings"]["system_prompt_sha256"] = "baseline-text"
    thinking = copy.deepcopy(THINKING)
    thinking["run_records"]["b"]["settings"] |= later | {"max_reply_tokens": 2348}
    summary = figures.Source("s.json", SUMMARY | {"produced_by": thinking["run_records"]["b"]})
    assert figures.changes_figure(sources(figures, held | {"thinking": thinking}), summary)


def test_a_setting_only_one_run_drawn_holds_is_said_on_the_figure(figures):
    held = copy.deepcopy(COMPARISONS["strict"])
    held["run_records"]["b"]["settings"]["temperature"] = 0.0
    text = said(figures.changes_figure(sources(figures, {"strict": held})))
    assert (
        "Each run named here holds the setting named with it, which the baseline's record "
        "does not hold and no other run drawn holds outside its own change, so that run was "
        "held against nothing in that setting: `temperature` (run: strict hand-off prompt)."
        in " ".join(text.split())
    )


def test_the_note_names_each_run_held_against_nothing_outside_its_own_change(figures):
    # As the real strict and thinking files are: both hold the limit on a reply and the
    # prompt's hash, and each differs from the other in one of them as its own change.
    strict = copy.deepcopy(COMPARISONS["strict"])
    strict["run_records"]["b"]["settings"] |= {
        "max_reply_tokens": 300,
        "system_prompt_sha256": "strict-text",
        "thinking": False,
    }
    thinking = copy.deepcopy(THINKING)
    thinking["run_records"]["b"]["settings"] |= {"system_prompt_sha256": "baseline-text"}
    summary = figures.Source("s.json", SUMMARY | {"produced_by": thinking["run_records"]["b"]})
    text = " ".join(
        said(
            figures.changes_figure(
                sources(figures, {"strict": strict, "thinking": thinking}), summary
            )
        ).split()
    )
    assert (
        "Each run named here holds the setting named with it, which the baseline's record "
        "does not hold and no other run drawn holds outside its own change, so that run was "
        "held against nothing in that setting: `max_reply_tokens` (run: strict hand-off "
        "prompt), `system_prompt_sha256` (run: thinking on) and `thinking` (run: strict "
        "hand-off prompt)." in text
    )


def test_two_comparison_files_of_one_name_stop(figures):
    held = {
        option: figures.Source("compare.json", copy.deepcopy(COMPARISONS[option]))
        for option in ("strict", "hybrid")
    }
    with pytest.raises(
        SystemExit, match=r"Two of the comparisons given are files called compare\.json"
    ):
        figures.changes_figure(held)


@pytest.mark.parametrize("environments", [["other"], {"python": "3.14.10"}, "3.14.10", [None]])
def test_environments_not_held_as_a_list_of_records_stop(figures, environments):
    held = copy.deepcopy(COMPARISONS["hybrid"])
    held["run_records"]["a"]["environments"] = [{"python": "3.14.10", "ollama": "0.21.0"}]
    held["run_records"]["b"]["environments"] = environments
    with pytest.raises(SystemExit, match=r"holds the environments of its second run as"):
        figures.changes_figure(sources(figures, {"hybrid": held}))


@pytest.mark.parametrize(
    "environments", [[], [{"python_version": "3.13", "ollama_version": "0.1"}]]
)
def test_a_second_record_that_leaves_out_the_python_or_ollama_stops(figures, environments):
    held = copy.deepcopy(COMPARISONS["hybrid"])
    held["run_records"]["a"]["environments"] = [{"python": "3.14.10", "ollama": "0.21.0"}]
    held["run_records"]["b"]["environments"] = environments
    with pytest.raises(
        SystemExit, match=r"environments\.ollama \(the second run's record does not give it\)"
    ):
        figures.changes_figure(sources(figures, {"hybrid": held}))
    # Two records made before environments were recorded say nothing either way.
    for run in ("a", "b"):
        held["run_records"][run].pop("environments", None)
    assert figures.differs_beyond("hybrid", figures.Source("h.json", held)) == []


@pytest.mark.parametrize("quantisation", ["Q4_K_M", ["Q4_K_M"], None])
def test_a_quantisation_not_held_as_a_level_for_each_model_stops(figures, quantisation):
    held = copy.deepcopy(COMPARISONS["hybrid"])
    held["run_records"]["a"]["environments"] = [
        {"python": "3.14.10", "ollama": "0.21.0", "quantisation": {"qwen3:8b": "Q4_K_M"}}
    ]
    held["run_records"]["b"]["environments"] = [
        {"python": "3.14.10", "ollama": "0.21.0", "quantisation": quantisation}
    ]
    with pytest.raises(SystemExit, match=r"holds the quantisation of its second run as"):
        figures.changes_figure(sources(figures, {"hybrid": held}))


@pytest.mark.parametrize("quantisation", [{}, {"nomic-embed-text:latest": "F16"}, "absent"])
def test_a_second_record_that_leaves_out_a_models_quantisation_stops(figures, quantisation):
    held = copy.deepcopy(COMPARISONS["hybrid"])
    first = {"python": "3.14.10", "ollama": "0.21.0", "quantisation": {"qwen3:8b": "Q4_K_M"}}
    second = {"python": "3.14.10", "ollama": "0.21.0"}
    if quantisation != "absent":
        second["quantisation"] = quantisation
    held["run_records"]["a"]["environments"] = [first]
    held["run_records"]["b"]["environments"] = [second]
    with pytest.raises(
        SystemExit,
        match=r"environments\.quantisation\.qwen3:8b \(the second run's record does not give it\)",
    ):
        figures.changes_figure(sources(figures, {"hybrid": held}))
    # A model only the second run uses, beside the one both use, is no difference.
    second["quantisation"] = {"qwen3:8b": "Q4_K_M", "nomic-embed-text:latest": "F16"}
    assert figures.differs_beyond("hybrid", figures.Source("h.json", held)) == []
